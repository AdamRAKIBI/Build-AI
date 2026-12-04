"""
ULTRA MEMORY OPTIMIZED VERSION
Processes chunks one-by-one instead of batching
Uses ~100-200MB max instead of 10GB+

MIGRATION NOTE (généricisation domaine) :
Les champs Mongo `french_abstract` / `french_topic` sont désormais générés
depuis le domain profile actif (n'importe quelle langue/domaine), mais on
continue à les écrire sous leur ancien nom EN PLUS des nouveaux noms
génériques `summary` / `topic`. Ça évite de casser indexer.py,
lemmatization.py et hybrid_retriever.py qui lisent encore les anciens noms.
Une fois ces trois fichiers migrés pour lire `summary`/`topic`, on pourra
supprimer les clés `french_abstract`/`french_topic` ci-dessous.
"""

import json
import datetime
import re
import tiktoken
from tqdm import tqdm
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.llm_client import LLM_CORE
from src.core.mongo_manager import MONGO_CORE
from src.core.embeddings import EMBEDDING_CORE
import logging
import gc

# Configuration
MIN_TOKENS = 50   # Web pages are often short — don't discard them
MAX_TOKENS = 2000
TOKENIZER_ENCODING = "cl100k_base"
ENCODER = tiktoken.get_encoding(TOKENIZER_ENCODING)

# Schema — generic keys, target language driven by the active domain
# profile instead of being hardcoded to French
ABSTRACT_SCHEMA = {
    "summary": f"str (Résumé concis en {CURRENT_DOMAIN.target_lang})",
    "primary_topic": f"str (Sujet technique principal en {CURRENT_DOMAIN.target_lang})",
}

# Placeholder values written when abstract generation genuinely fails
# (API error, or a response missing required keys — see
# generate_domain_abstract below). Kept as named constants so the
# reset/audit tooling and this module agree on the exact literal values.
PLACEHOLDER_SUMMARY = "Résumé non disponible"
PLACEHOLDER_TOPIC = "Général"

# Explicit status values written to every chunk's `enrichment_status` field.
# This is the piece that was previously missing: before this field existed,
# a chunk carrying the placeholder summary/topic above was indistinguishable
# from a chunk whose content genuinely was thin/generic — both looked like
# ordinary, successfully-processed chunks to any downstream reader (facet
# filters, audits, a re-processing script). There was no way to query for
# "which chunks need re-enrichment" without matching on the placeholder
# strings themselves, which is fragile and easy to forget to update if the
# placeholder text ever changes.
ENRICHMENT_OK = "ok"
ENRICHMENT_FAILED = "failed"

def make_serializable(data):
    """Converts datetime objects to ISO format."""
    if isinstance(data, dict):
        return {k: make_serializable(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [make_serializable(v) for v in data]
    elif isinstance(data, (datetime.date, datetime.datetime)):
        return data.isoformat()
    return data

def count_tokens(text: str) -> int:
    """Count tokens in text"""
    return len(ENCODER.encode(text))

def generate_domain_abstract(text_snippet: str, language: str) -> dict:
    """
    Generate a summary + primary topic in the domain's target language,
    routing the LLM call based on the document's detected language.

    IMPORTANT: LLM_CORE.generate_structured_json() does NOT raise on
    failure — after retries are exhausted it returns {"error": "..."}
    rather than propagating an exception (see llm_client.py). That means
    a bare try/except around the call can never catch an API failure;
    the try block always "succeeds" from Python's point of view, even
    when the LLM call itself failed completely.

    This previously caused chunks to silently get topic=None/summary=None
    (from doing abstract_data.get('summary') on an {"error": ...} dict)
    instead of the intended placeholder fallback — the except block
    looked like a safety net but was actually unreachable dead code for
    this failure mode. Fixed by explicitly checking the result for an
    "error" key or missing/empty expected fields before returning it.
    """
    system_prompt = (
        f"You are a {CURRENT_DOMAIN.domain_label} Data Processor. "
        "Analyze the provided text snippet. "
        f"Output a JSON object with a 'summary' and 'primary_topic' "
        f"in {CURRENT_DOMAIN.target_lang}."
    )
    user_prompt = f"Analyze this text (Lang: {language}):\n{text_snippet[:1000]}..."

    try:
        result = LLM_CORE.generate_structured_json(system_prompt, user_prompt, ABSTRACT_SCHEMA, lang_hint=language)
        gc.collect()

        if (
            not result
            or "error" in result
            or not result.get("summary")
            or not result.get("primary_topic")
        ):
            logging.warning(
                f"⚠️ Abstract generation returned no usable result "
                f"({result.get('error') if isinstance(result, dict) else 'empty/invalid response'}) "
                f"— using placeholder."
            )
            return {
                "summary": PLACEHOLDER_SUMMARY,
                "primary_topic": PLACEHOLDER_TOPIC,
                "enrichment_status": ENRICHMENT_FAILED,
            }

        result["enrichment_status"] = ENRICHMENT_OK
        return result
    except Exception as e:
        # Still kept as a genuine safety net for anything unexpected
        # (e.g. a bug elsewhere raising before generate_structured_json
        # even returns) — no longer the only line of defense.
        logging.warning(f"Abstract generation failed: {e}")
        return {
            "summary": PLACEHOLDER_SUMMARY,
            "primary_topic": PLACEHOLDER_TOPIC,
            "enrichment_status": ENRICHMENT_FAILED,
        }


# ==========================================================
# PAGE / SECTION-HEADING LOOKUPS
# ==========================================================
# ai_scraper.py already captures this structural info (page_map for PDFs,
# section_headings for webpages) and stores it on the raw document, but
# nothing downstream ever used it — chunks were created with no
# page_number/section_title, even though indexer.py, hybrid_retriever.py,
# rag_qa.py, and mcq_generator.py all already read those fields expecting
# them to exist. This section computes them at chunk-creation time.

_PAGE_MARKER_RE = re.compile(r'\[PAGE (\d+)\]')


def _build_page_heading_lookup(page_map: list[dict]) -> dict[int, str]:
    """
    PDF path: ai_scraper.py's read_downloaded_pdf() stores per-page
    {"page": N, "text": ..., "headings": [str, ...]} entries. Builds
    {page_number: heading_text}, where a page with no heading of its own
    inherits the most recent earlier page's heading — a section commonly
    continues across a page break without repeating its title.
    """
    lookup: dict[int, str] = {}
    last_heading = ""
    for entry in sorted(page_map, key=lambda e: e.get("page", 0)):
        page_headings = entry.get("headings") or []
        if page_headings:
            last_heading = page_headings[0]
        lookup[entry.get("page", 0)] = last_heading
    return lookup


def _build_offset_heading_lookup(raw_text: str, section_headings: list[dict]) -> list[tuple[int, str]]:
    """
    Webpage path: ai_scraper.py's get_webpage_text() stores a flat
    {"level": "H1".."H4", "text": ...} list for the whole page (no page
    numbers — a scraped webpage isn't paginated here). Locates each
    heading's first occurrence in raw_text — searching forward from the
    previous match so repeated heading text doesn't collapse onto one
    position — and returns [(char_offset, heading_text), ...] sorted by
    offset, so chunking can look up "which heading precedes this
    character position". Headings not found verbatim (rare — e.g. text
    normalization differences) are skipped rather than guessed at.
    """
    offsets: list[tuple[int, str]] = []
    search_from = 0
    for h in section_headings:
        text = (h.get("text") or "").strip()
        if not text:
            continue
        pos = raw_text.find(text, search_from)
        if pos == -1:
            continue
        offsets.append((pos, text))
        search_from = pos + len(text)
    return offsets


def _build_chunk_doc(doc_id, content_hash, chunk_index, doc, abstract_data, text,
                      page_number=None, section_title="") -> dict:
    """
    Shared chunk payload builder — used by all three insertion points below
    so the dual-write (new + legacy field names) stays consistent in one
    place instead of being duplicated three times.
    """
    summary = abstract_data.get('summary')
    topic = abstract_data.get('primary_topic')
    # Explicit marker distinguishing "enrichment genuinely failed, this is
    # a placeholder" from "enrichment succeeded and the content really is
    # this generic" — see ENRICHMENT_OK / ENRICHMENT_FAILED above. Defaults
    # to ENRICHMENT_OK for any legacy caller that doesn't pass the key, so
    # this stays backward compatible with data written before this field
    # existed (those chunks simply aren't flagged as failed, which matches
    # their previous silent-placeholder behaviour rather than mislabeling
    # them).
    enrichment_status = abstract_data.get('enrichment_status', ENRICHMENT_OK)
    return {
        "doc_id": doc_id,
        "hash": content_hash,
        "chunk_index": chunk_index,
        "source_url": doc.get('source_url'),
        # Display title captured at scrape time. indexer.py prefers
        # filename > title > doc_id for the citation label; without this the
        # label was always the URL-slug doc_id.
        "title": doc.get('title'),
        "original_language": doc.get('language'),
        # New generic field names
        "topic": topic,
        "summary": summary,
        "enrichment_status": enrichment_status,
        # page_number (PDF page the chunk starts on) / section_title
        # (nearest preceding heading) — see the lookup helpers above.
        # None/"" when the source has no page or heading structure
        # (e.g. a webpage with no <h1-4> tags).
        "page_number": page_number,
        "section_title": section_title,
        # Legacy field names — kept for backward compatibility with
        # indexer.py / lemmatization.py / hybrid_retriever.py until they're
        # migrated to read the generic names above. Safe to remove once
        # all readers are updated.
        "french_topic": topic,
        "french_abstract": summary,
        "chunk_text": text,
        "ingested_at": doc.get('ingested_at'),
        "graph_indexed": False,
    }


def process_document_ultra_light(doc):
    """
    ULTRA LIGHT: Process chunks one-by-one, write immediately.
    NO batch embedding - process each chunk individually.
    """
    try:
        doc = make_serializable(doc)
        doc_id = doc.get('document_id')
        content_hash = doc.get('content_hash')

        # 1. INCREMENTAL CHECK
        # Use doc_id as the key — not content_hash — so that if chunks are wiped
        # and bronze re-scrapes, silver will reprocess rather than silently skipping
        # because the hash still matches the old (now deleted) chunks.
        if MONGO_CORE.chunks_collection.find_one({"doc_id": doc_id}):
            return f"⏩ Skipped {doc_id}", 0

        raw_text = doc.get('raw_text', "")
        if not raw_text or len(raw_text) < 100:
            return f"⚠️ Skipped {doc_id} (Empty)", 0

        # 2. QUALITY GATE — reject junk document IDs from bad scrapes
        _bad_ids = {None, "None", "access-not-allowed", "unique_id_1"}
        _bad_id_patterns = ["committee/", "/imgs/", "404", "plan-du-site"]
        if doc_id in _bad_ids or any(p in str(doc_id) for p in _bad_id_patterns):
            logging.warning(f"⏭️  Skipping junk document_id: {doc_id}")
            return f"⏭️  Skipped (junk id: {doc_id})", 0

        # Also skip docs whose raw_text looks like a 404/access error page
        _junk_signals = ["access denied", "403 forbidden", "404 not found",
                         "page not found", "access not allowed"]
        if any(s in raw_text.lower()[:200] for s in _junk_signals):
            logging.warning(f"⏭️  Skipping error page: {doc_id}")
            return f"⏭️  Skipped (error page: {doc_id})", 0

        # 2. Generate Abstract
        abstract_data = generate_domain_abstract(raw_text, doc.get('language', 'en'))

        # 2.5. Structural lookups for page_number / section_title (see
        # helpers above) — page_map is populated for PDFs (with [PAGE N]
        # markers embedded in raw_text by ai_scraper.py), section_headings
        # for webpages (no page markers, just a flat heading list).
        page_map = doc.get('page_map') or []
        section_headings = doc.get('section_headings') or []
        page_heading_lookup = _build_page_heading_lookup(page_map) if page_map else {}
        offset_heading_lookup = _build_offset_heading_lookup(raw_text, section_headings) if section_headings else []

        # 3. Chunk document into paragraphs
        paragraphs = re.split(r'\n\s*\n', raw_text)
        current_chunk = []
        current_tokens = 0
        chunk_index = 0
        chunks_saved = 0

        # Running structural state as we walk paragraphs in order
        current_page = None          # PDF: page number of the last [PAGE N] marker seen
        current_section_title = ""   # heading in effect at the current reading position
        char_offset = 0               # webpage case: approximate position within raw_text
        heading_ptr = 0                # webpage case: index into offset_heading_lookup
        chunk_start_page = None       # page_number captured at this chunk's first paragraph
        chunk_start_section_title = ""

        logging.info(f"🚀 Processing {doc_id} with {len(paragraphs)} paragraphs...")

        for para_idx, paragraph in enumerate(paragraphs):
            # Update structural state BEFORE deciding whether this paragraph
            # starts a new chunk, so a chunk's page/section reflects where
            # its first paragraph actually sits in the document.
            if page_heading_lookup:
                page_matches = _PAGE_MARKER_RE.findall(paragraph)
                if page_matches:
                    current_page = int(page_matches[-1])
                    current_section_title = page_heading_lookup.get(current_page, current_section_title)
                # Strip the marker(s) so they don't leak into stored chunk_text
                paragraph = _PAGE_MARKER_RE.sub('', paragraph).strip()
            elif offset_heading_lookup:
                while heading_ptr < len(offset_heading_lookup) and offset_heading_lookup[heading_ptr][0] <= char_offset:
                    current_section_title = offset_heading_lookup[heading_ptr][1]
                    heading_ptr += 1
                char_offset += len(paragraph) + 2  # approximate '\n\n' separator

            tokens = count_tokens(paragraph)

            # If adding this paragraph exceeds limit, save current chunk
            if current_tokens + tokens > MAX_TOKENS and current_chunk:
                # Process and save this chunk immediately
                text = "\n\n".join(current_chunk)
                if count_tokens(text) >= MIN_TOKENS:
                    # Generate embedding for this ONE chunk
                    vector = EMBEDDING_CORE.get_embedding(text)

                    if vector is not None:
                        chunk_doc = _build_chunk_doc(
                            doc_id, content_hash, chunk_index, doc, abstract_data, text,
                            page_number=chunk_start_page, section_title=chunk_start_section_title,
                        )
                        chunk_doc["vector"] = vector

                        # Save immediately - ONE chunk at a time
                        MONGO_CORE.chunks_collection.insert_one(chunk_doc)
                        chunks_saved += 1
                        chunk_index += 1

                        # CRITICAL: Clear everything from memory
                        del chunk_doc
                        del vector
                        del text
                        gc.collect()

                # Reset for next chunk
                current_chunk = []
                current_tokens = 0

            # This paragraph starts a fresh chunk — capture structural state now
            if not current_chunk:
                chunk_start_page = current_page
                chunk_start_section_title = current_section_title

            # Add paragraph to current chunk
            current_chunk.append(paragraph)
            current_tokens += tokens

            # Periodic cleanup
            if para_idx % 20 == 0:
                gc.collect()

        # Don't forget last chunk
        if current_chunk:
            text = "\n\n".join(current_chunk)
            if count_tokens(text) >= MIN_TOKENS:
                vector = EMBEDDING_CORE.get_embedding(text)

                if vector is not None:
                    chunk_doc = _build_chunk_doc(
                        doc_id, content_hash, chunk_index, doc, abstract_data, text,
                        page_number=chunk_start_page, section_title=chunk_start_section_title,
                    )
                    chunk_doc["vector"] = vector

                    MONGO_CORE.chunks_collection.insert_one(chunk_doc)
                    chunks_saved += 1

                    del chunk_doc
                    del vector
                    del text
                    gc.collect()

        # Safety net: if the entire document was too short to meet MIN_TOKENS
        # at any chunk boundary, save the whole thing as a single chunk.
        # Uses the document's FIRST page/heading, since this whole-doc chunk
        # necessarily starts at the beginning.
        if chunks_saved == 0 and len(raw_text.strip()) >= 50:
            logging.warning(f"⚠️ {doc_id}: no chunks met MIN_TOKENS — saving full doc as single chunk")
            fallback_text = _PAGE_MARKER_RE.sub('', raw_text[:4000]).strip()
            vector = EMBEDDING_CORE.get_embedding(fallback_text)
            if vector is not None:
                first_page = sorted(page_map, key=lambda e: e.get("page", 0))[0].get("page") if page_map else None
                first_section = (
                    page_heading_lookup.get(first_page, "") if page_map
                    else (offset_heading_lookup[0][1] if offset_heading_lookup else "")
                )
                chunk_doc = _build_chunk_doc(
                    doc_id, content_hash, 0, doc, abstract_data, fallback_text,
                    page_number=first_page, section_title=first_section,
                )
                chunk_doc["vector"] = vector
                MONGO_CORE.chunks_collection.insert_one(chunk_doc)
                chunks_saved = 1

        # Final cleanup
        del raw_text
        del paragraphs
        del abstract_data
        gc.collect()

        return f"✅ Processed {doc_id}", chunks_saved

    except Exception as e:
        logging.error(f"❌ Error {doc.get('document_id')}: {e}")
        gc.collect()
        return f"❌ Error {doc.get('document_id')}: {e}", 0

def reprocess_failed_enrichments(batch_size: int = 200):
    """
    Finds chunks whose enrichment previously failed (enrichment_status ==
    ENRICHMENT_FAILED) and retries the abstract-generation call for each,
    updating the chunk's summary/topic/enrichment_status in place.

    This is the piece that closes the loop on the placeholder fallback:
    without it, a chunk that failed enrichment once would carry the
    placeholder forever, since nothing else in the pipeline revisits an
    already-chunked document. Safe to run repeatedly — chunks that succeed
    are flipped to ENRICHMENT_OK and won't be picked up again; chunks that
    fail again simply keep their ENRICHMENT_FAILED status for the next run.

    Does not touch chunk_text, vector, page_number, or section_title —
    only the fields that a failed enrichment call could have produced.
    """
    query = {"enrichment_status": ENRICHMENT_FAILED}
    total = MONGO_CORE.chunks_collection.count_documents(query)

    if total == 0:
        print("✅ No chunks with failed enrichment found.")
        return

    print(f"🔄 Reprocessing {total} chunks with failed enrichment...")

    cursor = MONGO_CORE.chunks_collection.find(query).batch_size(batch_size)
    retried = 0
    fixed = 0

    for chunk in tqdm(cursor, total=total, desc="Re-enriching", unit="chunk"):
        text = chunk.get("chunk_text", "")
        lang = chunk.get("original_language", "en")
        if not text:
            continue

        abstract_data = generate_domain_abstract(text, lang)
        retried += 1

        update_fields = {
            "summary": abstract_data.get("summary"),
            "topic": abstract_data.get("primary_topic"),
            "french_abstract": abstract_data.get("summary"),
            "french_topic": abstract_data.get("primary_topic"),
            "enrichment_status": abstract_data.get("enrichment_status", ENRICHMENT_OK),
        }
        MONGO_CORE.chunks_collection.update_one(
            {"_id": chunk["_id"]}, {"$set": update_fields}
        )

        if update_fields["enrichment_status"] == ENRICHMENT_OK:
            fixed += 1

        gc.collect()

    print(f"✅ Reprocessed {retried} chunks — {fixed} now enriched successfully, "
          f"{retried - fixed} still failed.")


def process_multilingual_data():
    """
    ULTRA MEMORY OPTIMIZED: 
    - No parallel processing
    - No batch embedding
    - Process one chunk at a time
    - Write immediately to MongoDB
    - Aggressive garbage collection
    """
    print("\n" + "="*80)
    print("SILVER LAYER: ULTRA MEMORY OPTIMIZED MODE")
    print(f"Domain: {CURRENT_DOMAIN.domain_label}")
    print("="*80)
    print("⚠️  Memory-safe mode: Processing sequentially")
    print("⚠️  Each chunk processed individually (slower but safe)")
    print("="*80 + "\n")

    # Count documents without loading them
    total_docs = MONGO_CORE.raw_collection.count_documents({})

    if total_docs == 0:
        print("⚠️ No raw documents found.")
        return

    print(f"📊 Found {total_docs} documents to process")
    print(f"💾 Expected memory usage: 100-300 MB (vs 10+ GB in batch mode)\n")

    # Stream cursor - never load all docs into memory
    cursor = MONGO_CORE.raw_collection.find({}).batch_size(1)  # Process 1 at a time

    total_chunks = 0
    processed = 0

    # Manual progress tracking
    for doc in tqdm(cursor, total=total_docs, desc="Processing", unit="doc"):
        result_msg, count = process_document_ultra_light(doc)
        total_chunks += count
        processed += 1

        if "Skipped" not in result_msg:
            tqdm.write(f"  {result_msg} ({count} chunks)")

        # Clear doc from memory
        del doc
        gc.collect()

        # Show memory usage every 5 docs
        if processed % 5 == 0:
            try:
                import psutil
                import os
                process = psutil.Process(os.getpid())
                mem_mb = process.memory_info().rss / 1024 / 1024
                tqdm.write(f"  💾 Memory: {mem_mb:.1f} MB")
            except ImportError:
                pass  # psutil not available

    print(f"\n" + "="*80)
    print(f"✅ SILVER LAYER COMPLETE")
    print(f"="*80)
    print(f"📊 Statistics:")
    print(f"   - Documents processed: {processed}")
    print(f"   - Total chunks created: {total_chunks}")
    print(f"   - Average chunks per doc: {total_chunks/max(processed, 1):.1f}")
    print(f"="*80)

    # Final cleanup
    gc.collect()

if __name__ == "__main__":
    # Optional: Set process priority to low to avoid freezing system
    try:
        import os
        import sys
        if sys.platform == 'win32':
            import psutil
            p = psutil.Process(os.getpid())
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            print("⚙️  Set process priority to LOW (won't freeze your computer)\n")
    except:
        pass

    import sys
    if "--reprocess-failed" in sys.argv:
        reprocess_failed_enrichments()
    else:
        process_multilingual_data()