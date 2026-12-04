# src/core/ontology.py
"""
STRICT ONTOLOGY GATE

The .owl file (ontologies/<domain_id>.owl) is the authority on what may
exist in the knowledge graph: which entity classes there are, which
relations, and — through each relation's rdfs:domain / rdfs:range — which
class may be the head and the tail of which relation. Everything that
reaches Neo4j goes through this module first.

Layering
--------
  .owl   strict, read-only. Its SHA-256 can be pinned ([ontology] sha256) and is
         checked at load time, so a modified file is refused instead of silently
         changing what the graph accepts.
  YAML   lightweight, editable (domains/<id>.yaml). It can only NARROW the
         ontology — enable a subset of classes/relations, restrict a relation's
         domain/range, add examples. A class or relation that exists only in the
         YAML is ignored with a warning; it can never widen what the .owl allows.
  gate   validate_triple(): canonicalises the LLM's class and relation words
         through the ontology's labels/aliases, then checks domain and range
         (closed-world, with subclass closure). Rejections carry a machine-readable
         reason so they can be quarantined and reviewed.

Entity type pins (domains/<domain_id>.pins.yaml, optional): a curated list of entities whose class is fixed. The
gate applies the pinned class to every triple that mentions them, whatever class the model wrote, so the graph's
"first class wins" rule cannot lock in a wrong one. See Ontology._load_pins.

Direction repair ([ontology] repair_direction = true, off by default): a triple rejected only because
its head and tail are the wrong way round is written swapped when the same relation word is valid that
way AND the relation is annotated btp:directionRepairable in the .owl. Causal relations are never repairable.

Modes ([ontology] mode in config.ini, or BTP_ONTOLOGY_MODE — deliberately not
settable from the YAML):
  enforce  rejected triples are not written.
  audit    the gate runs and logs every verdict, but well-formed rejected triples
           are still written, flagged audit_only, so the effect of enforcing can be
           measured before it is switched on. (Default.)
  off      no gate; the ontology file is not even loaded.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Optional

from rdflib import Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, SKOS

from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN

MODES = ("enforce", "audit", "off")
MAX_ENTITY_CHARS = 200


class OntologyError(RuntimeError):
    """The ontology (or its configuration) is missing, invalid or inconsistent."""


class OntologyIntegrityError(OntologyError):
    """The ontology file does not match its pinned SHA-256."""


# ----------------------------------------------------------------------
# Normalisation helpers (shared with graph_indexer / hybrid_retriever)
# ----------------------------------------------------------------------

def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize_token(text) -> str:
    """Case-, accent- and punctuation-insensitive form used to match class and
    relation words: "EST_COMPOSÉ_DE", "est composé de" and "Est composé de."
    all become "est_compose_de"."""
    return re.sub(r"[^a-z0-9]+", "_", _strip_accents(str(text or "").lower())).strip("_")


# Characters trimmed from the ends of an entity name. '-' and '+' are NOT
# trimmed: a leading minus is part of a value ("-10 °C").
_EDGE_PUNCT = " \t\r\n\"'«»“”‘’()[]{}.,;:!?_/\\*"


def clean_entity_name(name) -> str:
    """Display form: whitespace collapsed, surrounding quotes/punctuation trimmed."""
    text = unicodedata.normalize("NFKC", str(name or "")).replace("’", "'")
    return re.sub(r"\s+", " ", text).strip(_EDGE_PUNCT)


def normalize_entity_key(name) -> str:
    """Identity form used to MERGE entities in Neo4j: "Béton armé", "béton  armé"
    and "« Béton armé »" are one node. Accents are kept (they can distinguish words)."""
    return clean_entity_name(name).casefold()


def legacy_relation_token(raw) -> str:
    """Best-effort Cypher-safe relation token for audit-mode writes of relations the
    ontology doesn't know: UPPER_SNAKE_CASE, ASCII, starting with a letter."""
    token = re.sub(r"[^A-Z0-9]+", "_", _strip_accents(str(raw or "")).upper()).strip("_")
    if token and not token[0].isalpha():
        token = "R_" + token
    return token[:60]


def get_mode() -> str:
    mode = str(CONFIG.get("ontology", "mode", fallback="audit") or "audit").strip().lower()
    if mode not in MODES:
        raise OntologyError(f"[ontology] mode must be one of {MODES}, got {mode!r}")
    return mode


# ----------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class ClassInfo:
    name: str
    label: str
    comment: str
    abstract: bool
    parent: Optional[str]
    examples: tuple = ()
    covers: frozenset = frozenset()   # assignable classes this class stands for (itself + assignable descendants)
    hint: str = ""                    # btp:extractionHint: a warning added to the extraction prompt line


@dataclass(frozen=True)
class RelationInfo:
    name: str
    phrase: str
    comment: str
    hint: str = ""                    # btp:extractionHint: a warning added to the extraction prompt line


@dataclass
class TripleVerdict:
    accepted: bool
    reason: str = ""
    detail: str = ""
    head: str = ""
    tail: str = ""
    head_key: str = ""
    tail_key: str = ""
    head_type: Optional[str] = None
    tail_type: Optional[str] = None
    relation: Optional[str] = None
    relation_raw: str = ""
    head_type_raw: str = ""
    tail_type_raw: str = ""
    audit_only: bool = False
    repaired: bool = False        # head/tail were swapped by [ontology] repair_direction
    pinned: bool = False          # a head/tail class was forced by the entity type pins file

    def as_quarantine_doc(self) -> dict:
        return {
            "reason": self.reason,
            "detail": self.detail,
            "head": self.head, "head_type": self.head_type, "head_type_raw": self.head_type_raw,
            "relation_raw": self.relation_raw,
            "tail": self.tail, "tail_type": self.tail_type, "tail_type_raw": self.tail_type_raw,
        }


def _local(uri) -> str:
    return str(uri).rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _hint(g: Graph, subject) -> str:
    """btp:extractionHint — extra guidance for the extraction prompt, matched by local name like the other btp: annotations."""
    lits = [o for p, o in g.predicate_objects(subject) if _local(p) == "extractionHint" and isinstance(o, Literal)]
    fr = [l for l in lits if getattr(l, "language", None) == "fr"]
    return str((fr or lits or [""])[0]).strip()


def _first_sentence(text: str, limit: int = 170) -> str:
    text = (text or "").strip()
    cut = text.split(". ")[0].rstrip(".") + "."
    if len(cut) > limit:
        cut = cut[: limit - 1].rsplit(" ", 1)[0] + "…"
    return cut


# ----------------------------------------------------------------------
# The ontology
# ----------------------------------------------------------------------

class Ontology:
    def __init__(self, path, profile=None, mode: str = "enforce", expected_sha256: Optional[str] = None,
                 repair_direction: bool = False, pins_path=None):
        self.path = Path(path)
        self.mode = mode
        self.profile = profile
        self.repair_direction = repair_direction
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self._verify_pin(expected_sha256)

        g = self._parse(raw)
        self._load_metadata(g)
        self._load_classes(g)
        self._load_disjointness(g)
        self._load_relations(g)
        self._load_repairable(g)
        self._load_excluded_pairs(g)
        self._validate_labels()
        self._apply_profile(profile)
        self._load_pins(pins_path)
        logging.info(
            f"📐 Ontology loaded: {self.iri} v{self.version} "
            f"({len(self.enabled_classes)} classes, {len(self.enabled_relations)} relations, {len(self.pins)} pinned entities, "
            f"mode={mode}, sha256={self.sha256[:12]}…)"
        )

    # ---------------------------------------------------------- loading
    def _verify_pin(self, expected: Optional[str]):
        if expected:
            want = expected.strip().lower().removeprefix("sha256:")
            if want != self.sha256:
                raise OntologyIntegrityError(
                    f"Ontology file {self.path} does not match its pinned SHA-256.\n"
                    f"  pinned : {want}\n  actual : {self.sha256}\n"
                    "The file was modified. Restore it, or — if the change is intentional and reviewed — "
                    "update [ontology] sha256 in config.ini. Graph indexing refuses to run until then."
                )
        else:
            logging.warning(
                f"⚠️ Ontology {self.path.name} is not pinned. To make any modification detectable, set "
                f"[ontology] sha256 = {self.sha256} in config.ini."
            )

    def _parse(self, raw: bytes) -> Graph:
        suffix = self.path.suffix.lower()
        order = ["turtle", "xml"] if suffix in (".ttl", ".turtle") else ["xml", "turtle"]
        last = None
        for fmt in order:
            try:
                g = Graph()
                g.parse(data=raw, format=fmt)
                return g
            except Exception as e:  # noqa: BLE001
                last = e
        raise OntologyError(f"Could not parse ontology {self.path} as RDF/XML or Turtle: {last}")

    def _load_metadata(self, g: Graph):
        onts = [s for s in g.subjects(RDF.type, OWL.Ontology) if isinstance(s, URIRef)]
        self.iri = str(onts[0]) if onts else "(unnamed)"
        versions = list(g.objects(onts[0], OWL.versionInfo)) if onts else []
        self.version = str(versions[0]) if versions else "?"

    def _load_classes(self, g: Graph):
        # sorted: rdflib iteration order varies between runs, and the extraction prompt (hence the LLM cache key) must not
        subjects = sorted((s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)), key=_local)
        parent_of: dict[str, Optional[str]] = {}
        children: dict[str, set] = {}
        for s in subjects:
            parents = [_local(o) for o in g.objects(s, RDFS.subClassOf) if isinstance(o, URIRef)]
            parent_of[_local(s)] = parents[0] if parents else None
            for p in parents:
                children.setdefault(p, set()).add(_local(s))
        abstract = {
            _local(s) for s, p, o in g
            if _local(p) == "isAbstract" and isinstance(o, Literal) and str(o).strip().lower() in ("true", "1")
        }

        def descendants(c: str) -> set:
            out = {c}
            for ch in children.get(c, ()):
                out |= descendants(ch)
            return out

        def pick(s, pred):
            lits = list(g.objects(s, pred))
            fr = [l for l in lits if getattr(l, "language", None) == "fr"]
            return str((fr or lits or [""])[0])

        self._class_labels: dict[str, set] = {}
        classes: dict[str, ClassInfo] = {}
        for s in subjects:
            name = _local(s)
            covers = frozenset(d for d in descendants(name) if d not in abstract)
            classes[name] = ClassInfo(
                name=name,
                label=pick(s, SKOS.prefLabel) or name,
                comment=pick(s, RDFS.comment),
                abstract=name in abstract,
                parent=parent_of.get(name),
                examples=tuple(str(o) for o in g.objects(s, SKOS.example)),
                covers=covers,
                hint=_hint(g, s),
            )
            self._class_labels[name] = {normalize_token(name)} | {
                normalize_token(o) for p in (SKOS.prefLabel, SKOS.altLabel) for o in g.objects(s, p)
            }
        if not any(not c.abstract for c in classes.values()):
            raise OntologyError("The ontology declares no assignable (non-abstract) class.")
        self.classes = classes
        self.assignable = tuple(n for n, c in classes.items() if not c.abstract)

    def _load_disjointness(self, g: Graph):
        """Class pairs that may NOT describe the same entity (owl:disjointWith / owl:AllDisjointClasses).
        The graph indexer's entity-type conflict check reads this: an entity first typed A may later be
        typed B unless A and B are disjoint. Declare what must stay exclusive."""
        pairs = set()
        for a, b in g.subject_objects(OWL.disjointWith):
            if isinstance(a, URIRef) and isinstance(b, URIRef):
                pairs.add(frozenset((_local(a), _local(b))))
        for node in g.subjects(RDF.type, OWL.AllDisjointClasses):
            for lst in g.objects(node, OWL.members):
                members = [_local(m) for m in Collection(g, lst) if isinstance(m, URIRef)]
                pairs |= {frozenset(pr) for pr in combinations(members, 2)}
        self._disjoint = pairs

    def disjoint(self, a: str, b: str) -> bool:
        return a != b and frozenset((a, b)) in self._disjoint

    def _load_repairable(self, g: Graph):
        """Relations annotated btp:directionRepairable true: asymmetric-role relations for which a
        flipped head/tail can be fixed unambiguously (never causal relations)."""
        flagged = {
            _local(s) for s, p, o in g
            if _local(p) == "directionRepairable" and isinstance(o, Literal) and str(o).strip().lower() in ("true", "1")
        }
        self._repairable = frozenset(flagged & set(self.relations))

    def is_repairable(self, relation: str) -> bool:
        return relation in self._repairable

    def _load_excluded_pairs(self, g: Graph):
        """Relations annotated btp:excludesPair "HeadClass>TailClass": domain and range are checked
        independently, so widening one side admits unwanted combinations; this carves the specific
        (head class, tail class) pairs back out. Subclasses are covered."""
        excluded, declared = set(), set()
        for s_, p, o in g:
            if _local(p) != "excludesPair" or not isinstance(o, Literal):
                continue
            rel = _local(s_)
            try:
                h, t = [x.strip() for x in str(o).split(">")]
            except ValueError:
                raise OntologyError(f"btp:excludesPair on {rel} must read 'HeadClass>TailClass', got {str(o)!r}")
            if rel not in self.relations or h not in self.classes or t not in self.classes:
                raise OntologyError(f"btp:excludesPair {str(o)!r} on {rel} names an unknown relation or class")
            declared.add((rel, h, t))
            for hc in self.classes[h].covers:
                for tc in self.classes[t].covers:
                    excluded.add((hc, rel, tc))
        self._excluded = frozenset(excluded)
        self._excluded_declared = tuple(sorted(declared))

    def _expand(self, g: Graph, expr) -> set:
        if isinstance(expr, URIRef):
            info = self.classes.get(_local(expr))
            return set(info.covers) if info else set()
        out: set = set()
        for lst in g.objects(expr, OWL.unionOf):
            for item in Collection(g, lst):
                out |= self._expand(g, item)
        return out

    def _load_relations(self, g: Graph):
        relations: dict[str, RelationInfo] = {}
        domain: dict[str, frozenset] = {}
        rng: dict[str, frozenset] = {}
        self._relation_labels: dict[str, set] = {}
        self._relation_core: dict[str, set] = {}
        for s in sorted(g.subjects(RDF.type, OWL.ObjectProperty), key=_local):
            if not isinstance(s, URIRef):
                continue
            name = _local(s)
            doms = [self._expand(g, o) for o in g.objects(s, RDFS.domain)]
            rngs = [self._expand(g, o) for o in g.objects(s, RDFS.range)]
            if not doms or not rngs or not all(doms) or not all(rngs):
                raise OntologyError(
                    f"Relation {name} has no (resolvable) rdfs:domain or rdfs:range — the gate cannot "
                    "check a relation it has no signature for."
                )
            # several rdfs:domain / rdfs:range statements mean intersection in OWL
            domain[name] = frozenset(set.intersection(*doms))
            rng[name] = frozenset(set.intersection(*rngs))
            prefs = [str(o) for o in g.objects(s, SKOS.prefLabel)]
            fr = [o for o in g.objects(s, SKOS.prefLabel) if getattr(o, "language", None) == "fr"]
            comments = [str(o) for o in g.objects(s, RDFS.comment)]
            relations[name] = RelationInfo(
                name=name,
                phrase=str((fr or prefs or [name.replace("_", " ").lower()])[0]),
                comment=comments[0] if comments else "",
                hint=_hint(g, s),
            )
            self._relation_core[name] = {normalize_token(name)} | {normalize_token(p) for p in prefs}
            self._relation_labels[name] = self._relation_core[name] | {
                normalize_token(o) for o in g.objects(s, SKOS.altLabel)
            }
        if not relations:
            raise OntologyError("The ontology declares no relation (owl:ObjectProperty).")
        self.relations = relations
        self._domain, self._range = domain, rng

    def _sig(self, rel: str) -> set:
        return {(h, t) for h in self._domain[rel] for t in self._range[rel]}

    def _validate_labels(self):
        """The ontology must be internally unambiguous. These are load-time errors, not
        warnings: a gate built on an ambiguous vocabulary would resolve words arbitrarily."""
        seen: dict[str, str] = {}
        for cls, labels in self._class_labels.items():
            for lab in labels:
                if lab in seen and seen[lab] != cls:
                    raise OntologyError(f"Class label/alias {lab!r} is shared by {seen[lab]} and {cls}.")
                seen[lab] = cls

        core_seen: dict[str, str] = {}
        for rel, labels in self._relation_core.items():
            for lab in labels:
                if lab in core_seen and core_seen[lab] != rel:
                    raise OntologyError(f"Relation token/verb phrase {lab!r} is shared by {core_seen[lab]} and {rel}.")
                core_seen[lab] = rel

        index: dict[str, set] = {}
        for rel, labels in self._relation_labels.items():
            for lab in labels:
                index.setdefault(lab, set()).add(rel)
        for lab, rels in index.items():
            for a, b in combinations(sorted(rels), 2):
                if self._sig(a) & self._sig(b):
                    raise OntologyError(
                        f"Relation alias {lab!r} is shared by {a} and {b}, whose head/tail type "
                        "signatures overlap — types could not decide between them."
                    )
        self._relation_index = index
        self._class_index = {lab: cls for cls, labels in self._class_labels.items() for lab in labels}

    # ------------------------------------------------- YAML narrowing
    def _apply_profile(self, profile):
        """The YAML profile may only narrow what the ontology allows."""
        enabled_classes = set(self.assignable)
        enabled_relations = set(self.relations)
        self._extra_examples: dict[str, list] = {}

        yaml_classes = list(getattr(profile, "entity_types", None) or [])
        if yaml_classes:
            chosen = set()
            for et in yaml_classes:
                cls = self._class_index.get(normalize_token(et.name))
                if cls is None or self.classes[cls].abstract:
                    logging.warning(f"⚠️ Domain profile lists entity type {et.name!r}, which the ontology does not "
                                    "define as an assignable class — ignored (a profile cannot widen the ontology).")
                    continue
                chosen.add(cls)
                if getattr(et, "examples", None):
                    self._extra_examples[cls] = list(et.examples)
            if not chosen:
                raise OntologyError("None of the domain profile's entity_types exist in the ontology.")
            enabled_classes = chosen

        domain = {r: set(d) for r, d in self._domain.items()}
        rng = {r: set(d) for r, d in self._range.items()}
        yaml_relations = list(getattr(profile, "relation_types", None) or [])
        if yaml_relations:
            chosen_rel = set()
            for rt in yaml_relations:
                cands = self._relation_index.get(normalize_token(rt.name), set())
                rels = [r for r in cands if normalize_token(rt.name) in self._relation_core[r]]
                if len(rels) != 1:
                    logging.warning(f"⚠️ Domain profile lists relation {rt.name!r}, which the ontology does not "
                                    "define — ignored (a profile cannot widen the ontology).")
                    continue
                rel = rels[0]
                chosen_rel.add(rel)
                for side, yaml_cls, table in (("domain", rt.domain, domain), ("range", rt.range, rng)):
                    if not yaml_cls:
                        continue
                    cls = self._class_index.get(normalize_token(yaml_cls))
                    narrowed = (self.classes[cls].covers & table[rel]) if cls else set()
                    if narrowed:
                        table[rel] = set(narrowed)
                    else:
                        logging.warning(f"⚠️ Profile narrows {rel} {side} to {yaml_cls!r}, which is outside the "
                                        f"ontology's {side} — ignored.")
            if not chosen_rel:
                raise OntologyError("None of the domain profile's relation_types exist in the ontology.")
            enabled_relations = chosen_rel

        self.enabled_classes = frozenset(enabled_classes)
        self.enabled_relations = frozenset(enabled_relations)
        self.domain = {r: frozenset(domain[r] & enabled_classes) for r in self.relations}
        self.range = {r: frozenset(rng[r] & enabled_classes) for r in self.relations}

    # ------------------------------------------------------ entity type pins
    def _load_pins(self, pins_path):
        """Entities whose class is fixed by a curated file (domains/<domain_id>.pins.yaml, or [ontology] pins).

            pins:
              QUALIBAT: Actor
              Travaux en hauteur: Procedure

        Why: the graph keeps the FIRST class an entity receives, and for ambiguous names that first class is
        arbitrary; the model then contradicts it on every later mention and those triples are refused as type
        conflicts. A pin states the class once and the gate applies it to every triple, whatever the model said.
        A pin can only choose among the ontology's own assignable classes (it cannot add a class or a relation);
        a pin naming anything else stops the load, like any other inconsistency in the ontology setup."""
        self.pins: dict = {}
        self.pins_sha256 = None
        path = Path(pins_path) if pins_path else None
        if path is None and self.profile is not None and getattr(self.profile, "domain_id", None):
            path = _project_root() / "domains" / f"{self.profile.domain_id}.pins.yaml"
        if path is None or not path.exists():
            return
        import yaml
        raw = path.read_bytes()
        self.pins_sha256 = hashlib.sha256(raw).hexdigest()
        data = yaml.safe_load(raw.decode("utf-8")) or {}
        entries = data.get("pins") or {}
        if not isinstance(entries, dict):
            raise OntologyError(f"{path}: 'pins' must be a mapping  entity name: class")
        for name, word in entries.items():
            cls = self.resolve_class(word)
            if cls is None or self.classes[cls].abstract or cls not in self.enabled_classes:
                raise OntologyError(f"{path}: entity {name!r} is pinned to {word!r}, which is not an assignable, "
                                    "enabled class of the ontology.")
            key = normalize_entity_key(name)
            if not key:
                raise OntologyError(f"{path}: empty entity name in pins")
            if self.pins.get(key, cls) != cls:
                raise OntologyError(f"{path}: entity {name!r} is pinned to two different classes.")
            self.pins[key] = cls

    # ------------------------------------------------------ resolution
    def resolve_class(self, text) -> Optional[str]:
        return self._class_index.get(normalize_token(text))

    def allowed(self, head_type: str, relation: str, tail_type: str) -> bool:
        return (relation in self.enabled_relations
                and head_type in self.domain.get(relation, ())
                and tail_type in self.range.get(relation, ())
                and (head_type, relation, tail_type) not in self._excluded)

    def candidates_for(self, text) -> list:
        """Enabled relations a word could mean, BEFORE looking at types (diagnostics)."""
        return sorted(r for r in self._relation_index.get(normalize_token(text), ()) if r in self.enabled_relations)

    def relations_accepting(self, head_type: str, tail_type: str) -> list:
        """Enabled relations whose domain/range accept this (head class, tail class) pair (diagnostics)."""
        return sorted(r for r in self.enabled_relations if self.allowed(head_type, r, tail_type))

    def resolve_relation(self, text, head_type: str, tail_type: str) -> tuple[Optional[str], str, str]:
        """(relation, reason, detail). reason is "" on success."""
        cands = self._relation_index.get(normalize_token(text), set())
        if not cands:
            return None, "unknown_relation", f"{text!r} is not a relation of the ontology"
        enabled = [r for r in cands if r in self.enabled_relations]
        if not enabled:
            return None, "relation_disabled", f"{sorted(cands)} disabled by the domain profile"
        fits = sorted(r for r in enabled if self.allowed(head_type, r, tail_type))
        if len(fits) == 1:
            return fits[0], "", ""
        if not fits:
            return None, "type_violation", (
                f"{head_type} -[{'|'.join(sorted(enabled))}]-> {tail_type} is not permitted "
                f"(allowed: " + "; ".join(
                    f"{'|'.join(sorted(self.domain[r]))} -> {'|'.join(sorted(self.range[r]))}" for r in sorted(enabled)
                ) + ")")
        return None, "ambiguous_relation", f"{text!r} fits {fits}"

    # ------------------------------------------------------ the gate
    def validate_triple(self, raw: dict) -> TripleVerdict:
        raw = raw or {}
        head, tail = clean_entity_name(raw.get("head")), clean_entity_name(raw.get("tail"))
        v = TripleVerdict(
            accepted=False, head=head, tail=tail,
            head_key=normalize_entity_key(head), tail_key=normalize_entity_key(tail),
            relation_raw=str(raw.get("relation") or "").strip(),
            head_type_raw=str(raw.get("head_type") or "").strip(),
            tail_type_raw=str(raw.get("tail_type") or "").strip(),
        )

        def bad(reason, detail=""):
            v.reason, v.detail = reason, detail
            return v

        for side, name in (("head", head), ("tail", tail)):
            if not name or not re.search(r"[0-9A-Za-zÀ-ÿ]", name):
                return bad("invalid_entity", f"empty or non-alphanumeric {side}")
            if len(name) > MAX_ENTITY_CHARS:
                return bad("invalid_entity", f"{side} longer than {MAX_ENTITY_CHARS} characters")
        if v.head_key == v.tail_key:
            return bad("self_loop", f"head and tail are the same entity ({head!r})")
        if not v.relation_raw:
            return bad("unknown_relation", "empty relation")

        for side in ("head", "tail"):
            raw_type = getattr(v, f"{side}_type_raw")
            if not raw_type:
                return bad(f"missing_{side}_type", f"no {side}_type given")
            cls = self.resolve_class(raw_type)
            if cls is None:
                return bad(f"unknown_{side}_type", f"{raw_type!r} is not a class of the ontology")
            if self.classes[cls].abstract:
                return bad(f"abstract_{side}_type", f"{cls} is abstract; a concrete subclass must be used")
            if cls not in self.enabled_classes:
                return bad(f"{side}_type_disabled", f"{cls} is disabled by the domain profile")
            setattr(v, f"{side}_type", cls)
            pin = self.pins.get(getattr(v, f"{side}_key"))
            if pin and pin != cls:
                setattr(v, f"{side}_type", pin)
                v.pinned = True

        rel, reason, detail = self.resolve_relation(v.relation_raw, v.head_type, v.tail_type)
        if rel is None and reason == "type_violation" and self.repair_direction:
            # Passive sentences make the model flip head and tail. If the SAME relation word is valid
            # with the two swapped AND that relation is marked directionRepairable, write it swapped.
            swapped, _r, _d = self.resolve_relation(v.relation_raw, v.tail_type, v.head_type)
            if swapped and self.is_repairable(swapped):
                original = f"{v.head_type} -[{v.relation_raw}]-> {v.tail_type}"
                v.head, v.tail = v.tail, v.head
                v.head_key, v.tail_key = v.tail_key, v.head_key
                v.head_type, v.tail_type = v.tail_type, v.head_type
                v.head_type_raw, v.tail_type_raw = v.tail_type_raw, v.head_type_raw
                v.accepted, v.relation, v.repaired = True, swapped, True
                v.detail = f"direction repaired: {original} written as {v.head_type} -[{swapped}]-> {v.tail_type}"
                return v
        if rel is None:
            return bad(reason, detail)
        v.accepted, v.relation = True, rel
        return v

    def validate_triples(self, raws) -> list[TripleVerdict]:
        """Validate a list of raw triples; exact duplicates (same canonical fact, or same rejection) are dropped."""
        out, seen = [], set()
        for raw in raws or []:
            if not isinstance(raw, dict):
                continue
            v = self.validate_triple(raw)
            key = (v.head_key, v.relation or normalize_token(v.relation_raw), v.tail_key, v.reason)
            if key in seen:
                continue
            seen.add(key)
            out.append(v)
        return out

    # ----------------------------------------------- retrieval labels
    def relation_phrase(self, token: str) -> Optional[str]:
        info = self.relations.get(token)
        return info.phrase if info else None

    # --------------------------------------------- extraction prompts
    def _examples(self, cls: str) -> list:
        merged = list(self.classes[cls].examples) + [e for e in self._extra_examples.get(cls, [])
                                                      if e not in self.classes[cls].examples]
        return merged[:4]

    def build_graph_schema(self) -> dict:
        types = " | ".join(n for n in self.assignable if n in self.enabled_classes)
        rels = " | ".join(r for r in self.relations if r in self.enabled_relations)
        return {"triples": [{
            "head": "str (nom court de l'entité de tête)",
            "head_type": f"str (un de : {types})",
            "relation": f"str (un de : {rels})",
            "tail": "str (nom court de l'entité de queue)",
            "tail_type": f"str (un de : {types})",
        }]}

    def build_extraction_system_prompt(self, profile=None) -> str:
        profile = profile or self.profile
        label = getattr(profile, "domain_label", "")
        focus = getattr(profile, "extraction_focus", "")
        lang = getattr(profile, "target_lang", "fr")
        class_lines = []
        for n in self.assignable:
            if n not in self.enabled_classes:
                continue
            c = self.classes[n]
            ex = " ; ".join(self._examples(n))
            class_lines.append(f"- {n} ({c.label}) : {_first_sentence(c.comment)}" + (f" Exemples : {ex}." if ex else "")
                               + (f" ATTENTION : {c.hint}" if c.hint else ""))
        rel_lines = []
        for r, info in self.relations.items():
            if r not in self.enabled_relations or not self.domain[r] or not self.range[r]:
                continue
            order = {n: i for i, n in enumerate(self.assignable)}
            dom = " | ".join(sorted(self.domain[r], key=order.get))
            rg = " | ".join(sorted(self.range[r], key=order.get))
            banned = [f"{h} → {t}" for rel, h, t in self._excluded_declared if rel == r]
            rel_lines.append(f"- {r} (« {info.phrase} ») : {dom} → {rg}. {_first_sentence(info.comment, 120)}"
                             + (f" Combinaisons INTERDITES : {' ; '.join(banned)}." if banned else "")
                             + (f" ATTENTION : {info.hint}" if info.hint else ""))
        return (
            f"Tu es un expert en extraction de connaissances pour le domaine {label}. "
            f"Extrais uniquement des faits EXPLICITEMENT énoncés dans le texte, sous forme de triplets typés "
            f"(tête, relation, queue) conformes à l'ontologie ci-dessous. Concentre-toi sur : {focus}.\n\n"
            "TYPES D'ENTITÉS AUTORISÉS (utilise exactement ces identifiants pour head_type et tail_type) :\n"
            + "\n".join(class_lines)
            + "\n\nRELATIONS AUTORISÉES (utilise exactement ces identifiants pour relation ; "
              "la tête doit avoir un type du côté gauche de la flèche, la queue un type du côté droit) :\n"
            + "\n".join(rel_lines)
            + "\n\nRègles : (1) n'invente aucun fait ; (2) si un fait ne rentre dans aucune relation avec des types "
              "valides, OMETS-LE plutôt que de forcer une relation ; (3) une entité garde le même type partout ; "
              f"(4) noms d'entités courts et précis, en langue « {lang} » ; "
              "(5) retourne UNIQUEMENT un objet JSON {\"triples\": [...]} (liste vide si aucun fait)."
        )

    def build_extraction_user_instructions(self, profile=None) -> str:
        profile = profile or self.profile
        lang = getattr(profile, "target_lang", "fr")
        return (
            "Rappel : head_type, tail_type et relation doivent être des identifiants exacts de l'ontologie "
            f"ci-dessus ; entités en langue « {lang} » ; omets les faits qui ne rentrent pas dans l'ontologie."
        )

    def summary(self) -> dict:
        return {
            "iri": self.iri, "version": self.version, "sha256": self.sha256, "mode": self.mode,
            "repair_direction": self.repair_direction, "pins": len(self.pins), "pins_sha256": self.pins_sha256,
            "classes": sorted(self.enabled_classes), "relations": sorted(self.enabled_relations),
        }


# ----------------------------------------------------------------------
# Cached accessor
# ----------------------------------------------------------------------

_CACHE: dict = {"onto": None, "key": None}


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def ontology_path() -> Path:
    configured = CONFIG.get("ontology", "path", fallback="") or ""
    if configured.strip():
        p = Path(configured.strip())
        return p if p.is_absolute() else _project_root() / p
    return _project_root() / "ontologies" / f"{CURRENT_DOMAIN.domain_id}.owl"


def get_ontology(force_reload: bool = False) -> Optional[Ontology]:
    """The loaded ontology, or None when [ontology] mode = off. Raises OntologyError /
    OntologyIntegrityError if the file is missing, invalid or does not match its pin —
    callers must NOT swallow these: indexing without the gate would defeat its purpose."""
    mode = get_mode()
    if mode == "off":
        return None
    path = ontology_path()
    pin = (CONFIG.get("ontology", "sha256", fallback="") or "").strip() or None
    try:
        repair = bool(CONFIG.getboolean("ontology", "repair_direction", fallback=False))
    except Exception:  # noqa: BLE001
        repair = False
    pins_cfg = (CONFIG.get("ontology", "pins", fallback="") or "").strip()
    pins_path = (Path(pins_cfg) if Path(pins_cfg).is_absolute() else _project_root() / pins_cfg) if pins_cfg else None
    key = (str(path), mode, pin, repair, str(pins_path))
    if not force_reload and _CACHE["onto"] is not None and _CACHE["key"] == key:
        return _CACHE["onto"]
    if not path.exists():
        raise OntologyError(
            f"Ontology file not found: {path}\n"
            "Place it there, set [ontology] path, or set [ontology] mode = off to run without the gate."
        )
    onto = Ontology(path, profile=CURRENT_DOMAIN, mode=mode, expected_sha256=pin, repair_direction=repair,
                   pins_path=pins_path)
    _CACHE["onto"], _CACHE["key"] = onto, key
    return onto


def reset_ontology_cache():
    _CACHE["onto"] = None
    _CACHE["key"] = None
