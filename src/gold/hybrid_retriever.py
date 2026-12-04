"""
GOLD LAYER: Unified Hybrid Retriever
Combines BM25 (Elasticsearch) + dense vector (Qdrant) + graph (Neo4j).

DEMO LOGGING: retrieve_hybrid() now prints each of the three retrieval
levels (BM25, Qdrant, Neo4j) separately to the terminal, plus the fused
result, via src.core.demo_logger -- see that module's docstring. This is
visual proof-of-operation output, toggleable via [demo] verbose_logging
in config.ini, and has no effect on retrieval logic itself.
"""

import logging
import re

from qdrant_client import QdrantClient
from qdrant_client.http import models as RestModels
from elasticsearch import Elasticsearch

from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.embeddings import EMBEDDING_CORE
from src.core import demo_logger
from src.core.neo4j_client import get_driver
from src.core.ontology import OntologyError, get_mode, get_ontology, normalize_entity_key
from src.core.url_utils import extract_domain as _flat_extract_domain

# ==========================================================
# CONFIGURATION
# ==========================================================

ES_URL             = CONFIG.get("elasticsearch", "url",            fallback="http://localhost:9200")
ES_INDEX           = CONFIG.get("elasticsearch", "index_name",     fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")

QDRANT_URL         = CONFIG.get("qdrant", "url",                   fallback="http://localhost:6333")
QDRANT_COLLECTION  = CONFIG.get("qdrant", "collection_name",       fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")

BM25_WEIGHT        = CONFIG.getfloat("hybrid_retriever", "bm25_weight",   fallback=0.25)
VECTOR_WEIGHT      = CONFIG.getfloat("hybrid_retriever", "vector_weight",  fallback=0.75)

BLOCKED_DOMAINS = CURRENT_DOMAIN.blocked_domains

ES_CLIENT          = Elasticsearch(ES_URL, verify_certs=False, ssl_show_warn=False)
QDRANT_CLIENT      = QdrantClient(url=QDRANT_URL)

# ==========================================================
# ELASTICSEARCH (BM25)
# ==========================================================

def search_elasticsearch(query_text: str, limit: int = 10) -> list[dict]:
    """Full-text BM25 search across text, section_title, topic, and lemma fields."""
    try:
        search_body = {
            "size": limit,
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query_text,
                                "fields": [
                                    "text_fr^2",
                                    "text_de^2",
                                    "text_en^2",
                                    "text_es^2",
                                    "text^1.5",
                                    "section_title^2",
                                    "topic^1.5",
                                    "lemma_text^1.2",
                                    "filename",
                                ],
                                "fuzziness": "AUTO",
                            }
                        }
                    ],
                    "must_not": [
                        *[{"wildcard": {"url":        f"*{d}*"}} for d in BLOCKED_DOMAINS],
                        *[{"wildcard": {"source_url": f"*{d}*"}} for d in BLOCKED_DOMAINS],
                    ],
                }
            },
        }

        response = ES_CLIENT.search(index=ES_INDEX, body=search_body)

        results = []
        for hit in response["hits"]["hits"]:
            src = hit["_source"]
            results.append({
                "text":     src.get("text") or src.get("text_content") or src.get("content", ""),
                "metadata": src,
                "score":    hit["_score"],
                "id":       hit["_id"],
                "source":   "elastic",
            })
        return results

    except Exception as e:
        logging.error(f"❌ Elasticsearch search failed: {e}")
        return []


# ==========================================================
# QDRANT (DENSE VECTOR)
# ==========================================================

def search_qdrant(query_text: str, limit: int = 10) -> list[dict]:
    """Dense-vector similarity search with domain-level filtering."""
    try:
        query_vector = EMBEDDING_CORE.get_embedding(query_text)
        if query_vector is None:
            return []

        must_not: list[RestModels.Condition] = []
        for domain in BLOCKED_DOMAINS:
            must_not.append(
                RestModels.FieldCondition(
                    key="url", match=RestModels.MatchText(text=domain)
                )
            )
            must_not.append(
                RestModels.FieldCondition(
                    key="source_url", match=RestModels.MatchText(text=domain)
                )
            )

        filter_query = RestModels.Filter(must_not=must_not)

        results = QDRANT_CLIENT.search(
            collection_name=QDRANT_COLLECTION,
            query_vector=query_vector,
            query_filter=filter_query,
            limit=limit,
        )

        return [
            {
                "text":     hit.payload.get("text") or hit.payload.get("text_content", ""),
                "metadata": hit.payload,
                "score":    hit.score,
                "id":       str(hit.id),
                "source":   "qdrant",
            }
            for hit in results
        ]

    except Exception as e:
        logging.error(f"❌ Qdrant search failed: {e}")
        return []


# ==========================================================
# NEO4J (GRAPH)
# ==========================================================

import re as _re

# Generic French words that are long enough to survive a naive length
# filter but carry high collision risk against unrelated entity names —
# e.g. "niveau" ("level") matches both "niveau de difficulté" and "mise
# à niveau des véhicules" (vehicle leveling equipment), an entirely
# unrelated BTP topic. Not an exhaustive stopword list (spaCy's French
# stopwords, already loaded elsewhere for lemmatization, would be more
# complete) — targeted at the specific false positives observed in
# practice. Extend as more show up.
_GRAPH_KEYWORD_STOPWORDS = {
    "niveau", "niveaux", "type", "types", "cas", "chaque", "toute",
    "toutes", "tous", "cette", "leurs", "entre", "selon", "ainsi",
    "peut", "doit", "doivent", "lors", "sous", "avoir", "être",
}

# Same class of pattern as rag_qa._build_code_pattern — duplicated
# rather than imported to avoid a circular import (rag_qa.py already
# imports from this module). A domain can override via `code_pattern`
# in its YAML; falls back to the generic BTP-era pattern otherwise.
# Same pattern/rationale as rag_qa._DEFAULT_CODE_PATTERN (EN/CE/... stay
# case-sensitive so French "en 2020" isn't treated as a standard).
_DEFAULT_GRAPH_CODE_PATTERN = (
    r'\b(?:NF\s+)?(?:DTU|ISO|ATEX|Eurocode|(?-i:EN|CE|CIM|HAS|R\.?))\s*[nN]?[°o]?\s*[\d]+(?:[.\-][\dA-Z]+)*\b'
)


def _build_graph_code_pattern() -> _re.Pattern:
    domain_pattern = getattr(CURRENT_DOMAIN, "code_pattern", None)
    if domain_pattern:
        try:
            return _re.compile(domain_pattern, _re.IGNORECASE)
        except _re.error:
            pass
    return _re.compile(_DEFAULT_GRAPH_CODE_PATTERN, _re.IGNORECASE)


_GRAPH_CODE_PATTERN = _build_graph_code_pattern()


def _extract_graph_keywords(query_text: str, max_keywords: int = 5) -> list[str]:
    """
    Replaces the previous "first 5 words over 3 chars, in reading order"
    extraction, which had two compounding problems:

    1. A plain length > 3 filter drops short technical codes entirely —
       "DTU" (3 chars) never became a keyword, even though it's the
       single most useful term in a DTU-related query.
    2. Taking the first N qualifying words in left-to-right order means
       a long, shared topic prefix (e.g. "{subject} {facet}" sub-query
       construction used by course_orchestrator.py / mcq_generator.py)
       can exhaust the keyword budget before the loop ever reaches the
       facet-specific word appended at the end — every facet variant of
       the same subject then extracts the IDENTICAL keyword set and
       queries the graph identically, defeating the point of having
       multiple, differently-angled sub-queries.

    Fix: technical codes are extracted explicitly and always kept
    regardless of length (they're the highest-value graph keywords this
    domain has). Remaining candidates are filtered against a small
    stopword list of generic, high-collision words, then ranked by
    DESCENDING LENGTH rather than reading order — a longer word is
    generally more specific/rarer, and this also means a facet-specific
    term near the end of the query can outrank a generic word from the
    shared prefix instead of never being considered at all.
    """
    codes = [c.strip() for c in _GRAPH_CODE_PATTERN.findall(query_text)]

    candidates = [
        w.strip(".,;:!?()\"'") for w in query_text.split()
    ]
    candidates = [
        w for w in candidates
        if len(w) > 3 and w.lower() not in _GRAPH_KEYWORD_STOPWORDS
    ]
    candidates.sort(key=len, reverse=True)

    keywords: list[str] = []
    for kw in codes + candidates:
        if kw and kw not in keywords:
            keywords.append(kw)
        if len(keywords) >= max_keywords:
            break

    return keywords


# Cypher relationship types are UPPER_SNAKE_CASE by construction, not by
# choice, and read as a raw database dump when shown verbatim to an LLM
# or a person ("A --[PROVOQUE]--> B"). A small manual map covers the
# relation types actually observed in this domain's extracted graph;
# anything not listed falls back to a generic underscore-to-space,
# lowercased conversion, so an unlisted or newly-extracted relation type
# never breaks this, it just reads slightly less naturally than a
# hand-tuned entry would.
_RELATION_LABELS = {
    "CONCERNE": "concerne",
    "PROVOQUE": "provoque",
    "PREVIENT": "prévient",
    "REQUIERT": "requiert",
    "INCLUT": "inclut",
    "EST_CLASSÉ_DANS": "est classé dans",
    "EST_CLASSE_DANS": "est classé dans",
    "EST_COMPOSÉ_DE": "est composé de",
    "EST_COMPOSE_DE": "est composé de",
    "AMÉLIORE": "améliore",
    "ATTEINT": "atteint",
    "A_ATTEINT": "a atteint",
}


def _humanize_relation(rel: str) -> str:
    # The ontology's French verb phrase (skos:prefLabel) is the source of truth.
    # The hand-written map above only serves graphs written before the ontology
    # existed, or [ontology] mode = off.
    try:
        onto = get_ontology()
    except OntologyError:
        onto = None
    phrase = onto.relation_phrase(rel) if onto else None
    return phrase or _RELATION_LABELS.get(rel, rel.replace("_", " ").lower())


def _fact_to_sentence(head: str, rel: str, tail: str) -> str:
    """
    Renders a graph triple as a natural-language sentence rather than the
    raw "HEAD --[REL]--> TAIL" arrow notation. Motivated by a finding
    from the graph-contribution evaluation (chap:validation): even when
    the underlying facts were individually judged highly relevant (the
    DTU classification hierarchy, judged 90% relevant fact-by-fact), a
    blind comparison still preferred the knowledge base WITHOUT the graph
    section, because raw triples read as clutter next to the properly-
    formatted citation blocks around them — same information, worse
    presentation. This, combined with actually integrating these
    sentences as regular citable knowledge blocks (see retrieve_hybrid),
    addresses that presentation gap independently of content quality.
    """
    return f"{head} {_humanize_relation(rel)} {tail}."


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


# Entities are matched on `key` (the normalised, casefolded name — see
# ontology.normalize_entity_key), which the TEXT index created by graph_indexer
# serves; keywords are normalised the same way in Python. out_degree counts
# DISTINCT outgoing edges (the graph keeps one edge per fact), and ignores
# audit-only edges unless $include_audit — otherwise edges that enforce mode
# would reject could still push an entity over the hub cutoff.
_GRAPH_CANDIDATE_CYPHER = """
MATCH (n:Entity {domain: $domain_id})
WHERE ANY(kw IN $keywords WHERE n.key CONTAINS kw)
WITH n, COUNT { MATCH (n)-[r0]->() WHERE $include_audit OR coalesce(r0.audit_only, false) = false } AS out_degree
WHERE out_degree <= $max_out_degree
MATCH (n)-[r]->(neighbor)
WHERE $include_audit OR coalesce(r.audit_only, false) = false
RETURN DISTINCT n.name AS head, type(r) AS rel, neighbor.name AS tail, out_degree, coalesce(r.support, 1) AS support
ORDER BY out_degree ASC, support DESC
LIMIT $pool_size
"""

# Same query with the degree cutoff removed — used only if the cutoff
# leaves a topic with no candidates at all (a topic whose only matching
# entities happen to be generic hubs), so a query never silently gets
# zero graph facts just because everything that matched was above the
# threshold. Still ordered by degree ascending, so even in this fallback
# the least-generic available candidates are preferred first.
_GRAPH_CANDIDATE_CYPHER_UNCAPPED = """
MATCH (n:Entity {domain: $domain_id})
WHERE ANY(kw IN $keywords WHERE n.key CONTAINS kw)
WITH n, COUNT { MATCH (n)-[r0]->() WHERE $include_audit OR coalesce(r0.audit_only, false) = false } AS out_degree
MATCH (n)-[r]->(neighbor)
WHERE $include_audit OR coalesce(r.audit_only, false) = false
RETURN DISTINCT n.name AS head, type(r) AS rel, neighbor.name AS tail, out_degree, coalesce(r.support, 1) AS support
ORDER BY out_degree ASC, support DESC
LIMIT $pool_size
"""


def search_graph(query_text: str, limit: int = 5) -> list[str]:
    """
    Graph-RAG: extract keywords, find candidate entities, rank candidates
    by semantic similarity to the query, and return the top `limit` as
    natural-language sentences.

    Two problems the graph-contribution evaluation (chap:validation)
    surfaced beyond the earlier keyword-extraction fix (_extract_graph_keywords):

    1. Keyword CONTAINS matching had NO relevance ranking at all — a
       match was a match, regardless of whether the matched entity was
       actually about the query's topic. A handful of highly-connected
       "hub" entities ("chantiers", "prévention sur les chantiers"...)
       were found to dominate results across topically unrelated queries
       precisely because they're common enough to match almost any
       query's keywords while contributing almost no topic-specific
       information (judge_relevance_rate of 10% across 100 facts in that
       evaluation, with the false-positive rate — keyword overlap without
       actual relevance — at 90%).
    2. This is addressed two ways: entities with an unusually high out-
       degree are penalized in Cypher ordering and hard-capped by
       [hybrid_retriever] graph_max_out_degree (a high out-degree is, in
       this domain's extraction pattern, a strong signal of a generic
       template entity rather than a specific fact), and the surviving
       candidate pool is re-ranked by cosine similarity between the query
       and each candidate's rendered sentence, using the SAME embedding
       model already used for vector search elsewhere in this pipeline
       (EMBEDDING_CORE) — reusing it here means the graph tier's notion
       of "relevant" is the same one already validated for BM25/vector
       retrieval, rather than a third, untested definition specific to
       this one code path.

    Configurable via [hybrid_retriever] in config.ini:
      graph_pool_multiplier  (default 6)  — candidate pool size = limit * this,
                                             capped at 60, before re-ranking
      graph_max_out_degree   (default 20) — hard cutoff excluding entities
                                             more connected than this
      graph_semantic_rerank  (default true) — set false to skip the
                                             embedding-based re-ranking
                                             (degree-ordering only), if
                                             the extra embedding calls
                                             aren't wanted
    """
    if not query_text or len(query_text.strip()) < 3:
        return []

    keywords = _extract_graph_keywords(query_text)
    if not keywords:
        return []

    pool_multiplier = CONFIG.getint("hybrid_retriever", "graph_pool_multiplier", fallback=6)
    max_out_degree  = CONFIG.getint("hybrid_retriever", "graph_max_out_degree", fallback=20)
    semantic_rerank = CONFIG.getboolean("hybrid_retriever", "graph_semantic_rerank", fallback=True)
    pool_size = min(limit * pool_multiplier, 60)

    # Edges written in audit mode that the gate would have rejected are only
    # visible while the gate is not enforcing.
    try:
        include_audit = get_mode() != "enforce"
    except OntologyError:
        include_audit = True
    keyword_keys = [k for k in (normalize_entity_key(kw) for kw in keywords) if k]
    if not keyword_keys:
        return []

    candidates: list[tuple[str, str, str]] = []
    try:
        # Shared, long-lived driver (neo4j_client): this used to open and tear
        # down a brand-new driver — TCP + auth handshake — on every request.
        driver = get_driver()
        with driver.session() as session:
            params = dict(
                keywords=keyword_keys,
                pool_size=pool_size,
                domain_id=CURRENT_DOMAIN.domain_id,
                include_audit=include_audit,
            )
            records = list(session.run(_GRAPH_CANDIDATE_CYPHER, max_out_degree=max_out_degree, **params))
            if not records:
                records = list(session.run(_GRAPH_CANDIDATE_CYPHER_UNCAPPED, **params))
            for record in records:
                candidates.append((record["head"], record["rel"], record["tail"]))
    except Exception as e:
        logging.warning(f"⚠️ Graph search unavailable: {e}")
        return []

    if not candidates:
        return []

    sentences = [_fact_to_sentence(h, r, t) for h, r, t in candidates]

    if not semantic_rerank:
        return sentences[:limit]

    query_vector = EMBEDDING_CORE.get_embedding(query_text)
    if query_vector is None:
        # Query too short for the embedding model's own minimum, or the
        # embedding call itself failed — degree ordering alone is still
        # a reasonable fallback rather than failing the whole graph tier
        # over a re-ranking step that couldn't run.
        return sentences[:limit]

    candidate_vectors = EMBEDDING_CORE.get_batch_embeddings(sentences)
    scored = [
        (sent, _cosine_similarity(query_vector, vec))
        for sent, vec in zip(sentences, candidate_vectors)
        if vec is not None
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)

    return [sent for sent, _score in scored[:limit]]


# ==========================================================
# HYBRID FUSION
# ==========================================================

def _extract_domain(result: dict) -> str:
    """
    Extract the domain (or top-level slug) from a result's URL/source_url.
    Used to enforce per-domain diversity caps so one hub site can't
    monopolise the entire retrieved set.
    """
    meta = result.get("metadata", {})
    url = (
        meta.get("url")
        or meta.get("source_url")
        or meta.get("link", "")
        or ""
    )
    if url.startswith("http"):
        try:
            from urllib.parse import urlparse
            return urlparse(url).netloc or url[:40]
        except Exception:
            return url[:40]
    parts = url.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else url[:40]


def hybrid_fuse(
    bm25_results: list[dict],
    vector_results: list[dict],
    final_k: int,
    max_per_domain: int = 2,
    rrf_k: int = 60,
) -> list[dict]:
    """
    Merge BM25 and vector results via weighted Reciprocal Rank Fusion (RRF),
    then enforce source diversity.

    BM25_WEIGHT / VECTOR_WEIGHT (from [hybrid_retriever] in config.ini)
    are empirically tuned — see the fusion-strategy validation study,
    which found 0.25/0.75 (vector-favoring) outperforms the naive 0.5/0.5
    default on this corpus across precision, recall, and nDCG.
    """
    merged: dict[str, dict] = {}

    for rank, res in enumerate(bm25_results, start=1):
        chunk_key = res["id"]
        rrf_score = BM25_WEIGHT * (1.0 / (rrf_k + rank))
        merged[chunk_key] = {**res, "hybrid_score": rrf_score}

    for rank, res in enumerate(vector_results, start=1):
        chunk_key = res["id"]
        rrf_score = VECTOR_WEIGHT * (1.0 / (rrf_k + rank))
        if chunk_key in merged:
            merged[chunk_key]["hybrid_score"] += rrf_score
            # Same chunk from both backends: keep the BM25 hit but fill in /
            # override with the Qdrant payload's non-empty fields. Qdrant
            # carries page_number / image_ref / doc_id that older ES documents
            # lack, and the old code kept only the BM25 copy, so the chunks
            # found by BOTH searches (the best matches) lost their page
            # numbers and image refs in citations.
            merged[chunk_key]["metadata"] = {
                **(merged[chunk_key].get("metadata") or {}),
                **{k: v for k, v in (res.get("metadata") or {}).items() if v not in (None, "")},
            }
        else:
            merged[chunk_key] = {**res, "hybrid_score": rrf_score}

    sorted_results = sorted(
        merged.values(), key=lambda x: x["hybrid_score"], reverse=True
    )

    domain_counts: dict[str, int] = {}
    diverse_results: list[dict] = []

    for result in sorted_results:
        domain = _extract_domain(result)
        count  = domain_counts.get(domain, 0)
        if count < max_per_domain:
            diverse_results.append(result)
            domain_counts[domain] = count + 1
        if len(diverse_results) >= final_k:
            break

    if len(diverse_results) < final_k:
        already_included = set(id(r) for r in diverse_results)
        for result in sorted_results:
            if id(result) not in already_included:
                diverse_results.append(result)
            if len(diverse_results) >= final_k:
                break

    return diverse_results[:final_k]


# ==========================================================
# CITATION FORMATTING
# ==========================================================

def format_with_citations(results: list[dict]) -> tuple[str, list[dict]]:
    """
    Format retrieval results as a knowledge base for the LLM.

    Every returned source dict now carries the chunk's own "text", in
    addition to its citation metadata. Callers that assemble their own
    knowledge base from several retrievals (course and MCQ generation) need
    the text to render blocks whose ids match the sources they pass on, and
    the grounding checks need it to verify a declared source against real
    content instead of its title.
    """
    knowledge_parts: list[str] = []
    sources: list[dict] = []

    for i, result in enumerate(results, 1):
        text     = result.get("text", "")
        metadata = result.get("metadata", {})

        source_url = (
            metadata.get("url")
            or metadata.get("source_url")
            or metadata.get("link", "")
        )

        if source_url and not source_url.startswith("http"):
            slug_as_title = source_url.replace("_", " ").strip()
            display_url = "#"
        else:
            slug_as_title = None
            display_url = source_url or "#"

        title = (
            metadata.get("filename")
            or metadata.get("file_name")
            or metadata.get("title")
            or slug_as_title
            or metadata.get("doc_id", "Document sans titre")
        )

        source = {
            "id":            i,
            "title":         title,
            "url":           display_url,
            "section_title": metadata.get("section_title", ""),
            "page_number":   metadata.get("page_number", None),
            "chunk_index":   metadata.get("chunk_index", 0),
            "modality":      metadata.get("modality", "text"),
            "image_ref":     metadata.get("image_ref", ""),
            "text":          text,
        }
        knowledge_parts.append(render_knowledge_block(source))
        sources.append(source)

    return "\n\n".join(knowledge_parts), sources


# ==========================================================
# KNOWLEDGE-BLOCK ASSEMBLY (shared by RAG, course and MCQ)
# ==========================================================
# Course and MCQ generation merge several retrievals into ONE knowledge
# base. The invariant these helpers exist to protect: every
# <knowledge id="N"> block the model reads corresponds to exactly the
# source dict with id N that is handed to the exports / grounding checks,
# and only sources whose block actually fits the prompt budget are listed
# at all -- so the model is never told to cite text it can't see.

def _location_str(src: dict) -> str:
    parts: list[str] = []
    if src.get("page_number"):
        parts.append(f"p.{src['page_number']}")
    section = (src.get("section_title") or "").replace('"', "'")
    if section:
        # Guillemets, not nested double quotes: the value sits inside a
        # location="..." attribute.
        parts.append(f"« {section} »")
    return ", ".join(parts)


def excerpt_text(text: str, limit: int) -> str:
    """Trim `text` to at most `limit` characters, preferring a sentence
    boundary (if that keeps >= 60% of the budget), then a word boundary."""
    text = (text or "").strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    floor = int(limit * 0.6)
    head = text[:limit]
    cut = max(head.rfind(". "), head.rfind("! "), head.rfind("? "), head.rfind("\n"))
    if cut >= floor:
        return head[: cut + 1].rstrip()
    head = text[: limit - 1]
    space = head.rfind(" ")
    if space >= floor:
        head = head[:space]
    return head.rstrip() + "…"


def render_knowledge_block(src: dict, max_chars: int | None = None) -> str:
    """One <knowledge id="N" location="..."> block for a source dict
    (id, text, page_number, section_title). max_chars limits the TEXT only."""
    text = src.get("text") or ""
    if max_chars is not None:
        text = excerpt_text(text, max_chars)
    location = _location_str(src)
    location_attr = f' location="{location}"' if location else ""
    return f'<knowledge id="{src.get("id")}"{location_attr}>\n{text}\n</knowledge>'


def build_knowledge_section(
    sources: list[dict],
    budget_chars: int,
    per_block_chars: int = 600,
    min_excerpt_chars: int = 200,
) -> tuple[str, list[dict]]:
    """
    Render `sources` (ids already assigned) as knowledge blocks, in order,
    until `budget_chars` is used up. Block overhead (tags, location) counts
    against the budget. Returns (text, included_sources); included_sources
    is always a prefix of `sources`, so callers can list exactly those as
    citable.
    """
    blocks: list[str] = []
    included: list[dict] = []
    used = 0
    for src in sources:
        overhead = len(render_knowledge_block(src, max_chars=0))
        separator = 2 if blocks else 0
        room = budget_chars - used - separator - overhead
        if room < min_excerpt_chars:
            break
        block = render_knowledge_block(src, max_chars=min(per_block_chars, room))
        blocks.append(block)
        included.append(src)
        used += separator + len(block)
    return "\n\n".join(blocks), included


def clip_knowledge_blocks(knowledge_base: str, limit: int) -> str:
    """Clip to `limit` characters at the last COMPLETE </knowledge> block, so
    a prompt window never ends in the middle of a tag or leaves a block
    whose id is visible but whose text is cut."""
    if len(knowledge_base) <= limit:
        return knowledge_base
    window = knowledge_base[:limit]
    end = window.rfind("</knowledge>")
    if end == -1:
        return window
    return window[: end + len("</knowledge>")]


def chunk_key(src: dict) -> str:
    """Stable identity of a retrieved chunk across several retrievals."""
    url = src.get("url") or ""
    ident = url if url and url != "#" else (src.get("title") or "")
    return f"{ident}||{src.get('chunk_index', 0)}||{src.get('modality', 'text')}||{src.get('image_ref', '')}"


def _domain_key(src: dict) -> str:
    url = src.get("url") or ""
    if not url or url == "#":
        url = src.get("title") or ""
    return _flat_extract_domain({"url": url})


def interleave_diverse(
    per_query: list[list[dict]], max_per_domain: int = 3, limit: int = 15
) -> list[dict]:
    """
    Merge several ranked result lists round-robin (rank 1 of every facet,
    then rank 2 of every facet, ...) under a per-domain cap, so the first N
    chosen sources cover every facet instead of being dominated by whichever
    facet was queried first. If the cap leaves fewer than 5, the overflow is
    used to pad (a single-site corpus must still produce a knowledge base).
    """
    chosen: list[dict] = []
    overflow: list[dict] = []
    counts: dict[str, int] = {}
    depth = max((len(b) for b in per_query), default=0)
    for rank in range(depth):
        for bucket in per_query:
            if rank >= len(bucket):
                continue
            src = bucket[rank]
            domain = _domain_key(src)
            if counts.get(domain, 0) < max_per_domain:
                chosen.append(src)
                counts[domain] = counts.get(domain, 0) + 1
            else:
                overflow.append(src)
            if len(chosen) >= limit:
                return chosen
    if len(chosen) < 5:
        chosen.extend(overflow[: max(0, limit - len(chosen))])
    return chosen[:limit]


def normalize_source_ids(value, valid_ids=None) -> list[int]:
    """Coerce an LLM-declared sources_used into a de-duplicated list of ints
    ("3", "[SOURCE 3]", 3 all become 3), dropping anything not in valid_ids."""
    if value is None or value == "":
        return []
    if not isinstance(value, (list, tuple, set)):
        value = [value]
    out: list[int] = []
    for item in value:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            number = item
        elif isinstance(item, str) and (m := re.search(r"\d+", item)):
            number = int(m.group())
        else:
            continue
        if valid_ids is not None and number not in valid_ids:
            continue
        if number not in out:
            out.append(number)
    return out


# ==========================================================
# CITATION LINK CONVERSION
# ==========================================================

def add_citation_links(text: str, sources: list[dict], compact: bool = False) -> tuple[str, dict]:
    """
    Replace every [SOURCE X] placeholder with a rich Markdown link.

    Sources with no real, followable URL (graph-derived knowledge blocks
    are given a placeholder url of "#" — see retrieve_hybrid's
    integration of graph facts as additional numbered knowledge blocks)
    are NOT rendered as a dead clickable link: the [SOURCE X] marker is
    dropped from the text entirely, and such a source is excluded from
    source_mapping, so it never surfaces downstream either, since
    rag_qa.py and mcq_generator.py both build their "used sources" /
    references lists from exactly this mapping. A citation with nowhere
    to go is worse than no citation at all.

    Spacing: a dropped marker takes the horizontal whitespace immediately
    before it along with it ("fait [SOURCE 3]." -> "fait."). The previous
    implementation instead ran two global clean-up regexes over the whole
    answer, which also removed the space French typography puts before
    ":", ";", "!" and "?" everywhere, and flattened markdown indentation.
    """
    def _has_real_url(src: dict | None) -> bool:
        if not src:
            return False
        url = src.get("url")
        return bool(url) and url != "#"

    by_id = {s["id"]: s for s in sources}

    if compact:
        return _add_compact_citations(text, by_id, _has_real_url)

    used_ids = re.findall(r'\[\s*SOURCE\s+(\d+)\s*\]', text)
    unique_ids = sorted(set(map(int, used_ids)))

    citable_ids = [sid for sid in unique_ids if _has_real_url(by_id.get(sid))]
    source_mapping = {old: new for new, old in enumerate(citable_ids, 1)}

    def replace_source(match: re.Match) -> str:
        leading_space = match.group(1)
        source_num = int(match.group(2))
        if source_num not in source_mapping:
            # Unknown id, or a real id with no followable URL (e.g. a
            # graph-derived fact) — drop the marker (and the space before
            # it) rather than render a dead link.
            return ""

        src = by_id[source_num]
        label_parts = [src.get("title", "Document")]
        if src.get("page_number"):
            label_parts.append(f"p.{src['page_number']}")
        if src.get("section_title"):
            label_parts.append(src["section_title"][:50])

        label = " — ".join(label_parts)
        return f"{leading_space}[{label}]({src['url']})"

    updated = re.sub(r'([ \t]*)\[\s*SOURCE\s+(\d+)\s*\]', replace_source, text)
    return updated, source_mapping


_SOURCE_MARKER = re.compile(r'([ \t]*)\[\s*SOURCE\s+(\d+)\s*\]')


def _add_compact_citations(text: str, by_id: dict, has_real_url) -> tuple[str, dict]:
    """
    Compact citation style for chat UIs: every [SOURCE X] becomes a short
    numbered link, "[1](url)", instead of a link whose label is the whole
    document title. Numbers follow order of FIRST APPEARANCE in the answer
    and are shared by every chunk of the same page (same url), so several
    chunks of one article read as one reference, not three. The detailed
    labels (title, page, section) live once, in the Sources list
    (see format_sources_block).

    Returns (text, {source_id: ref_number}); several source ids may map to
    the same ref number. Markers with no followable url are dropped, as in
    the long style.
    """
    ref_by_url: dict[str, int] = {}
    mapping: dict[int, int] = {}
    for m in _SOURCE_MARKER.finditer(text):
        sid = int(m.group(2))
        src = by_id.get(sid)
        if sid in mapping or not has_real_url(src):
            continue
        mapping[sid] = ref_by_url.setdefault(src["url"], len(ref_by_url) + 1)

    def repl(m: re.Match) -> str:
        sid = int(m.group(2))
        if sid not in mapping:
            return ""
        return f"{m.group(1)}[[{mapping[sid]}]]({by_id[sid]['url']})"

    updated = _SOURCE_MARKER.sub(repl, text)
    # Two chunks of the same page cited side by side -> a single marker.
    updated = re.sub(r'(\[\[(\d+)\]\]\([^)]*\))(?:[ \t]*\[\[\2\]\]\([^)]*\))+', r'\1', updated)
    return updated, mapping


def display_title(src: dict) -> str:
    """
    Human-readable title for a source. Scraped pages are stored with a
    filename/title that is just the URL flattened into a slug
    ("www_infociments_fr_favoriser-leconomie-circulaire_..."), which is
    unreadable in a chat. For those, rebuild a label from the real URL's
    last path segment + host; otherwise keep the title as is.
    """
    from urllib.parse import urlparse, unquote

    title = (src.get("title") or "").strip()
    url = src.get("url") or ""
    looks_like_slug = bool(
        title
        and " " not in title
        and (title.count("_") >= 2 or title.lower().startswith("www"))
    )
    if (looks_like_slug or not title) and url.startswith("http"):
        parsed = urlparse(url)
        segment = next((p for p in reversed(parsed.path.split("/")) if p), "")
        words = unquote(segment).replace("-", " ").replace("_", " ").strip()
        words = re.sub(r"\.(html?|php|aspx?)$", "", words, flags=re.I).strip()
        host = parsed.netloc.removeprefix("www.")
        if words:
            return f"{words[0].upper()}{words[1:]} — {host}"
        return host or title or "Document"
    return title or "Document"


def format_sources_block(used_sources: list[dict], heading: str = "Sources") -> str:
    """
    Markdown "Sources" list for a chat reply, one numbered line per
    reference, matching the [n] markers placed by
    add_citation_links(..., compact=True). Expects each source dict to
    carry "ref" (set by rag_qa.query_rag). Page number is shown when known.
    """
    if not used_sources:
        return ""
    ordered = sorted(used_sources, key=lambda s: s.get("ref") or 10**6)
    lines = [f"\n\n**{heading} :**\n"]
    for i, src in enumerate(ordered, 1):
        n = src.get("ref") or i
        label = display_title(src)
        if src.get("modality") == "image":
            label = f"🖼️ {label}"
        if src.get("page_number"):
            label += f" (p.{src['page_number']})"
        link = src.get("url")
        if not (link and link != "#"):
            ref = src.get("image_ref") or ""
            link = ref if ref.startswith("http") else ""
        lines.append(f"{n}. [{label}]({link})" if link else f"{n}. {label}")
    return "\n".join(lines) + "\n"


# ==========================================================
# MAIN RETRIEVAL PIPELINE
# ==========================================================

def retrieve_hybrid(
    query: str,
    qdrant_k: int = 5,
    es_k: int = 5,
    graph_k: int = 5,
    return_format: str = "context",
) -> str | tuple:
    """
    Full hybrid retrieval pipeline.

    DEMO LOGGING: each of the three retrieval backends, plus the final
    fused result, is printed separately to the terminal via
    src.core.demo_logger. This is purely additive output for visual
    verification and does not affect retrieval behavior.
    """
    if not query or len(query.strip()) < 2:
        logging.warning("⚠️ Query too short for retrieval")
        return ("", []) if return_format == "structured" else ""

    logging.info(f"🔎 Hybrid retrieval: '{query[:100]}'")

    bm25_results   = search_elasticsearch(query, limit=es_k * 2)
    vector_results = search_qdrant(query,         limit=qdrant_k * 2)
    graph_results  = search_graph(query,           limit=graph_k)

    # ── DEMO: show all three retrieval levels distinctly ──────────────
    demo_logger.retrieval_stage("Elasticsearch — Recherche lexicale (BM25)", "🔤", bm25_results)
    demo_logger.retrieval_stage("Qdrant — Recherche vectorielle (dense)", "🔢", vector_results)
    demo_logger.graph_facts(graph_results)

    total = len(bm25_results) + len(vector_results) + len(graph_results)
    if total == 0:
        logging.warning("⚠️ No results from any backend")
        return ("", []) if return_format == "structured" else ""

    logging.info(
        f"📊 Retrieved: {len(vector_results)} vector, "
        f"{len(bm25_results)} BM25, {len(graph_results)} graph"
    )

    final_k = max(qdrant_k, es_k)
    final_results = hybrid_fuse(bm25_results, vector_results, final_k)

    # ── DEMO: show the fused, post-diversity-cap result actually used ──
    demo_logger.fusion_result(final_results)

    if return_format == "structured":
        knowledge_base, sources = format_with_citations(final_results)

        # Graph facts are integrated as regular, numbered, citable
        # knowledge blocks continuing the SAME id sequence as the fused
        # BM25/vector results — NOT prepended as a separate raw section.
        # The graph-contribution evaluation (chap:validation) found that
        # even individually-relevant graph facts lost a blind comparison
        # when presented as a separate raw dump; giving them the same
        # citation treatment as every other source addresses that
        # presentation gap independently of content quality (search_graph's
        # own relevance ranking above addresses content quality).
        #
        # This also closes an actual grounding gap the previous
        # presentation had: graph facts prepended outside the numbered
        # <knowledge id="X"> scheme had no id at all, so rag_qa.py's
        # citation rules ("une phrase sans [SOURCE X] = un fait inventé")
        # gave the LLM no correct way to cite them — any answer drawing
        # on graph content either went uncited (itself flagged as a
        # violation) or wasn't attributable to a specific source the way
        # every other fact is. As regular numbered blocks, graph facts
        # are now citable and traceable exactly like text/image chunks.
        if graph_results:
            next_id = len(sources) + 1
            graph_blocks = []
            for i, fact in enumerate(graph_results):
                fact_id = next_id + i
                graph_blocks.append(f'<knowledge id="{fact_id}">\n{fact}\n</knowledge>')
                sources.append({
                    "id": fact_id,
                    "title": f"Graphe de connaissances ({CURRENT_DOMAIN.domain_label})",
                    "url": "#",
                    "section_title": "",
                    "page_number": None,
                    "chunk_index": 0,
                    "modality": "graph",
                    "image_ref": "",
                    "text": fact,
                })
            knowledge_base = knowledge_base + "\n\n" + "\n\n".join(graph_blocks)

        return knowledge_base, sources

    else:
        parts: list[str] = []

        if graph_results:
            parts.append("### FAITS DU GRAPHE DE CONNAISSANCES:")
            parts.extend(graph_results)
            parts.append("")

        parts.append("### SOURCE DOCUMENTS:")
        for i, result in enumerate(final_results, 1):
            metadata = result.get("metadata", {})
            section  = metadata.get("section_title", "")
            page_num = metadata.get("page_number", "")
            location = ""
            if page_num:
                location += f" [p.{page_num}]"
            if section:
                location += f" [{section}]"
            parts.append(f"[Document {i}{location}]")
            parts.append(result.get("text", ""))
            parts.append("---")

        return "\n".join(parts)


# ==========================================================
# CONVENIENCE WRAPPERS
# ==========================================================

def retrieve_for_rag(query: str, top_k: int = 5) -> tuple[str, list[dict]]:
    """Retrieve for RAG Q&A with structured citations."""
    return retrieve_hybrid(
        query, qdrant_k=top_k, es_k=top_k, graph_k=5, return_format="structured"
    )


def retrieve_for_course(query: str, top_k: int = 5) -> tuple[str, list[dict]]:
    """Retrieve for course generation with structured citations."""
    return retrieve_hybrid(
        query, qdrant_k=top_k, es_k=top_k, graph_k=5, return_format="structured"
    )


def retrieve_for_mcq(query: str, top_k: int = 5) -> str:
    """Retrieve for MCQ generation (plain context string)."""
    return retrieve_hybrid(
        query, qdrant_k=top_k, es_k=top_k, graph_k=5, return_format="context"
    )