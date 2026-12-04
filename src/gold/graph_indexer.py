# src/gold/graph_indexer.py
"""
GOLD LAYER: knowledge-graph indexing, behind the strict ontology gate.

Every triple the LLM extracts is validated by src/core/ontology.py BEFORE it
reaches Neo4j: class and relation words are canonicalised through the
ontology's labels/aliases, then domain/range are checked. What happens to a
rejected triple depends on [ontology] mode:

  enforce  quarantined (Mongo: <domain>_graph_quarantine), never written.
  audit    quarantined too, but a well-formed rejected triple is still written
           with audit_only = true (retrieval ignores those edges once mode is
           switched to enforce), so the effect of enforcing can be measured first.
  off      no gate; legacy untyped behaviour.

Graph model
-----------
  (:Entity {key, name, type, domain})   key = normalised name (see
                                        ontology.normalize_entity_key), name = first-seen
                                        display form, type = ontology class.
  (h)-[:REL {source_docs, support, audit_only}]->(t)   ONE edge per (h, REL, t);
                                        source_docs lists the documents that state it.
Previously every document got its own parallel edge (the MERGE keyed on
source_doc), which inflated an entity's out-degree by the number of documents
repeating a fact — and out-degree is what retrieval uses to discard "generic hub"
entities, so well-supported facts were being penalised for being well supported.

Usage:
  python -m src.gold.graph_indexer               # index chunks not yet indexed
  python -m src.gold.graph_indexer --report      # what the gate rejected, and why
  python -m src.gold.graph_indexer --mark-stale  # re-queue chunks indexed under another ontology version
  python -m src.gold.graph_indexer --revalidate  # re-run the gate on the QUARANTINE under the current
                                                 # ontology: no LLM calls, takes seconds

Tuning workflow: audit run -> --report / analyze_quarantine -> WIDEN the .owl -> --revalidate (cheap).
--mark-stale is for when the ontology changed in a way that can invalidate what was already written
(removals, narrowing): it re-queues chunks for a full re-extraction.
"""

import argparse
import logging
import re

from tqdm import tqdm

from src.core.domain_profile import CURRENT_DOMAIN
from src.core.mongo_manager import MONGO_CORE
from src.core.neo4j_client import get_driver
from src.core.ontology import (
    OntologyError,
    TripleVerdict,
    clean_entity_name,
    get_mode,
    get_ontology,
    legacy_relation_token,
    normalize_entity_key,
)
from src.silver.graph_extractor import extract_graph_from_text

_REL_TOKEN = re.compile(r"^[A-Z][A-Z0-9_]*$")
_UNWRITABLE = {"invalid_entity", "self_loop", "invalid_triple"}

# __REL__ is replaced by a relation token that has been checked against _REL_TOKEN
# (Cypher cannot parameterise a relationship type).
_WRITE_QUERY = """
UNWIND $batch AS row
MERGE (h:Entity {key: row.head_key, domain: $domain_id})
  ON CREATE SET h.name = row.head
SET h.type = coalesce(h.type, row.head_type)
MERGE (t:Entity {key: row.tail_key, domain: $domain_id})
  ON CREATE SET t.name = row.tail
SET t.type = coalesce(t.type, row.tail_type)
MERGE (h)-[r:__REL__]->(t)
  ON CREATE SET r.source_docs = [$doc_id], r.audit_only = row.audit_only
  ON MATCH SET r.audit_only = (coalesce(r.audit_only, false) AND row.audit_only),
               r.source_docs = CASE WHEN $doc_id IN r.source_docs THEN r.source_docs
                                    ELSE r.source_docs + $doc_id END
SET r.support = size(r.source_docs)
"""

_TYPES_QUERY = """
UNWIND $keys AS k
MATCH (e:Entity {key: k, domain: $domain_id})
WHERE e.type IS NOT NULL
RETURN e.key AS key, e.type AS type
"""

_LEGACY_QUERY = "MATCH (e:Entity {domain: $domain_id}) WHERE e.key IS NULL RETURN count(e) AS n"


# ----------------------------------------------------------------------
# Pure planning step (no I/O) — what to write, what to quarantine
# ----------------------------------------------------------------------

def _legacy_verdicts(raw_triples) -> list[TripleVerdict]:
    """[ontology] mode = off: no ontology, no types — keep only well-formed triples."""
    out, seen = [], set()
    for raw in raw_triples or []:
        if not isinstance(raw, dict):
            continue
        head, tail = clean_entity_name(raw.get("head")), clean_entity_name(raw.get("tail"))
        rel = legacy_relation_token(raw.get("relation"))
        hk, tk = normalize_entity_key(head), normalize_entity_key(tail)
        ok = bool(head and tail and rel and hk != tk and len(head) <= 200 and len(tail) <= 200)
        if (hk, rel, tk) in seen:
            continue
        seen.add((hk, rel, tk))
        out.append(TripleVerdict(
            accepted=ok, reason="" if ok else "invalid_triple", head=head, tail=tail,
            head_key=hk, tail_key=tk, relation=rel or None, relation_raw=str(raw.get("relation") or ""),
        ))
    return out


def _item(v: TripleVerdict, relation: str, audit_only: bool) -> dict:
    return {
        "head": v.head, "head_key": v.head_key,
        # An audit-only (rejected) triple must not assign a class to its entities.
        "head_type": None if audit_only else v.head_type,
        "relation": relation,
        "tail": v.tail, "tail_key": v.tail_key,
        "tail_type": None if audit_only else v.tail_type,
        "audit_only": audit_only,
    }


def build_write_plan(ontology, raw_triples, mode: str, type_lookup=None):
    """
    Returns (items, quarantine_docs, n_accepted, n_rejected).

    items           dicts for GraphIndexer.index_triples
    quarantine_docs one per rejected triple (only when an ontology is active)
    type_lookup     callable(list_of_keys) -> {key: class} for entities already in the
                    graph; used to reject a triple that would give an entity a second class
                    DISJOINT from one it already has (owl:disjointWith). Classes the ontology
                    does not declare disjoint (Material / Risk for "amiante") may coexist.
    """
    verdicts = ontology.validate_triples(raw_triples) if ontology else _legacy_verdicts(raw_triples)

    if ontology:
        accepted_keys = {k for v in verdicts if v.accepted for k in (v.head_key, v.tail_key)}
        existing = type_lookup(sorted(accepted_keys)) if (type_lookup and accepted_keys) else {}
        assigned = {k: {t} for k, t in existing.items()}      # key -> every class the entity has been given
        for v in verdicts:
            if not v.accepted:
                continue
            conflict = None
            for key, name, typ in ((v.head_key, v.head, v.head_type), (v.tail_key, v.tail, v.tail_type)):
                clash = next((k for k in sorted(assigned.get(key, ())) if ontology.disjoint(k, typ)), None)
                if clash:
                    conflict = (name, clash, typ)
                    break
            if conflict:
                v.accepted, v.relation = False, None
                v.reason = "type_conflict"
                v.detail = f"{conflict[0]!r} is already typed {conflict[1]}, not {conflict[2]}"
            else:  # an entity may hold several classes as long as none is declared disjoint from another
                assigned.setdefault(v.head_key, set()).add(v.head_type)
                assigned.setdefault(v.tail_key, set()).add(v.tail_type)

    items, quarantine, n_ok, n_bad = [], [], 0, 0
    for v in verdicts:
        if v.accepted:
            items.append(_item(v, v.relation, audit_only=False))
            n_ok += 1
            if ontology and v.repaired:
                # accepted, but traced so the precision of the direction repair can be reviewed
                doc = v.as_quarantine_doc()
                doc.update(reason="direction_repaired", detail=v.detail, mode=mode, would_reject=False, written=True)
                quarantine.append(doc)
            continue
        n_bad += 1
        written = False
        if ontology and mode == "audit" and v.reason not in _UNWRITABLE:
            token = legacy_relation_token(v.relation_raw)
            if token and _REL_TOKEN.match(token) and v.head and v.tail:
                items.append(_item(v, token, audit_only=True))
                written = True
        if ontology:
            doc = v.as_quarantine_doc()
            doc.update(mode=mode, would_reject=True, written=written)
            quarantine.append(doc)
    return items, quarantine, n_ok, n_bad


# ----------------------------------------------------------------------
# Neo4j writer
# ----------------------------------------------------------------------

class GraphIndexer:
    """Writes gate-approved items to Neo4j through the shared driver."""

    def __init__(self):
        self.driver = None
        try:
            self.driver = get_driver()
            with self.driver.session() as session:
                session.run("RETURN 1")
                self._ensure_schema(session)
            logging.info("✅ Neo4j connected successfully")
        except Exception as e:
            logging.error(f"❌ Neo4j connection failed: {e}")
            self.driver = None

    @staticmethod
    def _ensure_schema(session):
        # Entities are unique per (key, domain): several domains can share one
        # Neo4j instance without merging on a shared entity name. The TEXT index
        # lets retrieval's `n.key CONTAINS kw` use an index instead of scanning
        # every Entity node.
        session.run(
            "CREATE CONSTRAINT entity_key_domain IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE (e.key, e.domain) IS UNIQUE"
        )
        session.run("CREATE TEXT INDEX entity_key_text IF NOT EXISTS FOR (e:Entity) ON (e.key)")

    def close(self):
        """No-op: the driver is shared with the retriever (see neo4j_client) and
        closed at interpreter exit."""

    def legacy_node_count(self) -> int:
        with self.driver.session() as session:
            record = session.run(_LEGACY_QUERY, domain_id=CURRENT_DOMAIN.domain_id).single()
            return int(record["n"]) if record else 0

    def existing_types(self, keys) -> dict:
        if not keys or not self.driver:
            return {}
        with self.driver.session() as session:
            records = session.run(_TYPES_QUERY, keys=list(keys), domain_id=CURRENT_DOMAIN.domain_id)
            return {r["key"]: r["type"] for r in records}

    def index_triples(self, items, source_doc_id) -> bool:
        """
        Write gate-approved items (see build_write_plan) in ONE transaction, so a
        chunk is either fully written or not at all — a failure on any relation
        makes the caller retry the whole chunk (the MERGEs are idempotent). The old
        code swallowed per-relation failures and still reported success.
        """
        if not self.driver:
            logging.warning("⚠️ Neo4j not connected, skipping graph indexing")
            return False
        if not items:
            return True

        grouped: dict[str, list] = {}
        for it in items:
            rel = it["relation"]
            if not _REL_TOKEN.match(rel or ""):
                logging.warning(f"⚠️ Skipping triple with unsafe relation token {rel!r}")
                continue
            grouped.setdefault(rel, []).append(it)
        if not grouped:
            return True

        domain_id = CURRENT_DOMAIN.domain_id

        def _work(tx):
            for rel_type, batch in grouped.items():
                tx.run(_WRITE_QUERY.replace("__REL__", rel_type),
                       batch=batch, doc_id=source_doc_id, domain_id=domain_id)

        try:
            with self.driver.session() as session:
                run_write = getattr(session, "execute_write", None) or session.write_transaction
                run_write(_work)
            return True
        except Exception as e:
            logging.error(f"❌ Neo4j indexing failed: {e}")
            return False


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------

def process_graph_indexing():
    try:
        ontology = get_ontology()
        mode = get_mode()
    except OntologyError as e:
        print(f"❌ {e}\n   Graph indexing refused: it must not run without a valid, matching ontology.")
        return

    indexer = GraphIndexer()
    if not indexer.driver:
        print("❌ Cannot proceed without Neo4j connection")
        return

    legacy = indexer.legacy_node_count()
    if legacy:
        print(f"❌ {legacy} Entity node(s) of domain '{CURRENT_DOMAIN.domain_id}' predate the typed graph model "
              "(no `key` property). Mixing them with new nodes would duplicate every entity.\n"
              "   Reset the graph first:  python -m src.gold.reset_graph --apply")
        return

    sha = ontology.sha256 if ontology else None
    print("\n--- GOLD LAYER: Starting Graph Indexing (ontology gate, incremental) ---")
    if ontology:
        print(f"   ontology v{ontology.version}  mode={mode}  sha256={sha[:12]}…  "
              f"({len(ontology.enabled_classes)} classes, {len(ontology.enabled_relations)} relations)")
    else:
        print("   [ontology] mode = off — no gate, untyped legacy behaviour")

    query = {"graph_indexed": {"$ne": True}}
    total_to_process = MONGO_CORE.chunks_collection.count_documents(query)
    if total_to_process == 0:
        print("✅ Graph is up to date. No new chunks to index.")
        return
    print(f"🚀 Found {total_to_process} new chunks to index...")

    # Fetch _ids upfront: closes the cursor immediately, avoiding CursorNotFound on long runs.
    chunk_ids = [doc["_id"] for doc in MONGO_CORE.chunks_collection.find(query, {"_id": 1})]

    success_count = error_count = accepted_total = rejected_total = 0

    for chunk_id in tqdm(chunk_ids, total=len(chunk_ids), desc="Indexing to Neo4j"):
        chunk = MONGO_CORE.chunks_collection.find_one({"_id": chunk_id})
        if not chunk:
            continue
        try:
            text = chunk.get("chunk_text", "")
            doc_id = chunk.get("doc_id", "unknown")

            if not text or len(text) < 50:
                MONGO_CORE.chunks_collection.update_one(
                    {"_id": chunk_id},
                    {"$set": {"graph_indexed": True, "graph_skip_reason": "text_too_short"}}
                )
                continue

            triples_data = extract_graph_from_text(text, lang=chunk.get("original_language"))

            # LLM failure — don't mark as indexed, retry next run
            if triples_data and "error" in triples_data:
                logging.warning(f"⚠️ LLM error extracting triples for {doc_id} — will retry")
                error_count += 1
                continue

            items, quarantine, n_ok, n_bad = build_write_plan(
                ontology, (triples_data or {}).get("triples", []), mode, type_lookup=indexer.existing_types
            )

            if not indexer.index_triples(items, doc_id):
                error_count += 1
                logging.warning(f"⚠️ Chunk {doc_id}_{chunk.get('chunk_index')} failed - will retry")
                continue

            if ontology:
                try:
                    MONGO_CORE.save_graph_quarantine(chunk_id, doc_id, sha, ontology.version, quarantine)
                except Exception as e:  # evidence, not data: never block indexing on it
                    logging.warning(f"⚠️ Could not save quarantine records for {doc_id}: {e}")

            MONGO_CORE.chunks_collection.update_one(
                {"_id": chunk_id},
                {"$set": {
                    "graph_indexed": True,
                    "graph_ontology_sha256": sha,
                    "graph_ontology_mode": mode,
                    "graph_triples_accepted": n_ok,
                    "graph_triples_rejected": n_bad,
                }},
            )
            success_count += 1
            accepted_total += n_ok
            rejected_total += n_bad

        except OntologyError as e:
            print(f"\n❌ {e}")
            break
        except Exception as e:
            error_count += 1
            logging.error(f"❌ Error processing chunk {chunk_id}: {e}")
            continue

    print("\n✅ Graph Indexing Complete:")
    print(f"   - Chunks indexed          : {success_count}")
    print(f"   - Chunk errors (retry)    : {error_count}")
    print(f"   - Triples accepted        : {accepted_total}")
    print(f"   - Triples rejected        : {rejected_total}"
          + ("  (see: python -m src.gold.graph_indexer --report)" if rejected_total else ""))


# Reasons an ontology change can turn into an acceptance. (missing_*/abstract_* types, self loops and
# invalid entities are properties of the extracted triple itself — only re-extraction can change them.)
_REVALIDATABLE = (
    "type_violation", "unknown_relation", "relation_disabled",
    "unknown_head_type", "unknown_tail_type", "head_type_disabled", "tail_type_disabled", "type_conflict",
)


def revalidate_quarantine() -> dict:
    """
    Re-run the gate on every quarantined triple under the CURRENT ontology — no LLM calls.

    A quarantine record keeps the raw words the LLM produced (names, class words, relation
    word), which is everything the gate needs. Triples the (widened) ontology now accepts are
    written as normal edges — upgrading any audit_only edge already written for them — and
    leave the quarantine; the rest stay, with their reason refreshed.

    Meant for WIDENING changes (new aliases, relations, wider domains/ranges). The chunks'
    recorded ontology hash is left alone, so do NOT follow this with --mark-stale (that would
    re-queue everything for full re-extraction). Narrowing changes need re-extraction instead.
    """
    try:
        ontology = get_ontology()
        mode = get_mode()
    except OntologyError as e:
        print(f"❌ {e}")
        return {}
    if ontology is None:
        print("[ontology] mode = off: there is no quarantine to revalidate.")
        return {}
    indexer = GraphIndexer()
    if not indexer.driver:
        print("❌ Cannot proceed without Neo4j connection")
        return {}

    col = MONGO_CORE.graph_quarantine_collection
    by_chunk: dict = {}
    for q in col.find({"reason": {"$in": list(_REVALIDATABLE)}}):
        by_chunk.setdefault(q["chunk_id"], []).append(q)

    stats = {"examined": 0, "newly_accepted": 0, "still_rejected": 0, "write_failures": 0}
    now_by_reason: dict = {}
    for chunk_id, docs in tqdm(by_chunk.items(), total=len(by_chunk), desc="Revalidating"):
        raws = [{
            "head": d.get("head"), "head_type": d.get("head_type_raw"), "relation": d.get("relation_raw"),
            "tail": d.get("tail"), "tail_type": d.get("tail_type_raw"),
        } for d in docs]
        # "enforce" plan: we only want the newly ACCEPTED items; still-rejected triples were already
        # written as audit_only edges (if at all) when they were first extracted.
        items, still_bad, _ok, _bad = build_write_plan(ontology, raws, "enforce", type_lookup=indexer.existing_types)
        accepted_keys = {(i["head_key"], i["relation"], i["tail_key"]) for i in items}
        # The plan already knows WHY each remaining triple is blocked (e.g. "'X' is already typed A, not B"):
        # keep that text, analyze_quarantine parses it to show which entities the model confuses.
        why = {(q["head"], q.get("relation_raw"), q["tail"]): (q["reason"], q["detail"]) for q in still_bad}

        if items and not indexer.index_triples(items, docs[0].get("doc_id", "unknown")):
            stats["write_failures"] += len(items)
            continue

        accepted_ids, repaired_docs, refresh = [], [], []
        for d, raw in zip(docs, raws):
            v = ontology.validate_triple(raw)
            if v.accepted and (v.head_key, v.relation, v.tail_key) in accepted_keys:
                if v.repaired:     # keep a trace instead of deleting, as for a repair at extraction time
                    doc = v.as_quarantine_doc()
                    doc.update(reason="direction_repaired", detail=v.detail, would_reject=False, written=True)
                    repaired_docs.append((d["_id"], doc))
                else:
                    accepted_ids.append(d["_id"])
                continue
            if v.accepted:   # valid on its own, blocked by an entity-type conflict in this batch / graph
                reason, detail = why.get((v.head, v.relation_raw, v.tail),
                                         ("type_conflict", "conflicts with the class already assigned to one of its entities"))
            else:
                reason, detail = v.reason, v.detail
            now_by_reason[reason] = now_by_reason.get(reason, 0) + 1
            if (reason, detail) != (d.get("reason"), d.get("detail")):
                refresh.append((d["_id"], reason, detail))

        n_now_ok = len(accepted_ids) + len(repaired_docs)
        if accepted_ids:
            col.delete_many({"_id": {"$in": accepted_ids}})
        for _id, doc in repaired_docs:
            col.update_one({"_id": _id}, {"$set": doc})
        if n_now_ok:
            MONGO_CORE.chunks_collection.update_one(
                {"_id": chunk_id},
                {"$inc": {"graph_triples_accepted": n_now_ok, "graph_triples_rejected": -n_now_ok}},
            )
        for _id, reason, detail in refresh:
            col.update_one({"_id": _id}, {"$set": {"reason": reason, "detail": detail}})
        stats["examined"] += len(docs)
        stats["newly_accepted"] += n_now_ok
        stats["repaired"] = stats.get("repaired", 0) + len(repaired_docs)
        stats["still_rejected"] += len(docs) - n_now_ok

    print(f"\n✅ Revalidated {stats['examined']} quarantined triple(s) under ontology v{ontology.version} "
          f"({ontology.sha256[:12]}…), no LLM calls:")
    print(f"   - Now accepted and written : {stats['newly_accepted']}"
          + (f"  (of which direction-repaired: {stats['repaired']})" if stats.get("repaired") else ""))
    print(f"   - Still rejected           : {stats['still_rejected']}"
          + (f"   {dict(sorted(now_by_reason.items(), key=lambda kv: -kv[1]))}" if now_by_reason else ""))
    if stats["write_failures"]:
        print(f"   - ⚠️ Neo4j write failures   : {stats['write_failures']} triple(s) left in quarantine — rerun")
    return stats


def mark_stale_chunks() -> int:
    """Re-queue chunks that were indexed under a different ontology version (or before
    versions were recorded). NOTE: edges written under the old version stay in Neo4j —
    for a fully clean graph, run src.gold.reset_graph first."""
    ontology = get_ontology()
    sha = ontology.sha256 if ontology else None
    res = MONGO_CORE.chunks_collection.update_many(
        {"graph_indexed": True, "graph_ontology_sha256": {"$ne": sha}},
        {"$set": {"graph_indexed": False}},
    )
    return res.modified_count


def quarantine_report(top: int = 12) -> str:
    s = MONGO_CORE.get_graph_quarantine_summary(top)
    if not s["total"]:
        return "No quarantined triples."
    lines = [f"Quarantined triples: {s['total']}  (written anyway in audit mode: {s['written']})"
             + (f"   |   direction-repaired and written: {s['repaired']}" if s.get("repaired") else ""), "", "By reason:"]
    lines += [f"  {n:>6}  {reason}" for reason, n in s["by_reason"]]
    sections = (
        ("Unknown relation words (candidates for new aliases / relations in the .owl)", s["unknown_relations"]),
        ("Type violations: head_type -[relation]-> tail_type (candidates for widening a domain/range)", s["type_violations"]),
        ("Unknown type words (candidates for new class aliases)", s["unknown_types"]),
        ("Type conflicts (same entity typed two ways)", s["type_conflicts"]),
    )
    for title, rows in sections:
        if rows:
            lines += ["", title + ":"] + [f"  {n:>6}  {label}" for label, n in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index chunks into the knowledge graph through the ontology gate.")
    parser.add_argument("--report", action="store_true", help="summarise what the gate rejected, and why")
    parser.add_argument("--mark-stale", action="store_true",
                        help="re-queue chunks indexed under a different ontology version")
    parser.add_argument("--revalidate", action="store_true",
                        help="re-run the gate on the quarantine under the current ontology (no LLM calls)")
    args = parser.parse_args()
    if args.report:
        print(quarantine_report())
    elif args.revalidate:
        revalidate_quarantine()
    elif args.mark_stale:
        print(f"Re-queued {mark_stale_chunks()} chunk(s). Run the indexer again to process them.")
    else:
        process_graph_indexing()
