"""
SILVER LAYER: Image Processor
Turns every image attached to a raw document (PDF-embedded figures,
diagrams, or prominent <img> tags from scraped web pages) into a normal
text chunk, via VLM captioning.

Design choice: "caption-then-embed" rather than a separate multimodal
vector store. The VLM description becomes chunk_text like any other
chunk — same embedding model, same Qdrant/Elasticsearch indexes, same
RAG citation pipeline. This means:
  - no new infrastructure to stand up
  - images become searchable/citable through the exact same code paths
  - the only new concept is a "modality" field (text vs image) so the
    UI can show a thumbnail instead of a text excerpt when citing one

Run after multilingual_processor.py in the silver stage.
"""

import base64
import datetime
import gc
import logging
import mimetypes
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from tqdm import tqdm

from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.embeddings import EMBEDDING_CORE
from src.core.file_manager import compute_sha256
from src.core.llm_client import LLM_CORE
from src.core.mongo_manager import MONGO_CORE
from src.silver.multilingual_processor import _build_page_heading_lookup

MIN_CAPTION_CHARS = 30  # discard near-empty / failed VLM captions


def _iso(value):
    """Text chunks store ingested_at as an ISO string (multilingual_processor
    runs make_serializable on the raw doc). Do the same here so the field has
    a single type across both modalities."""
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return value


def _compute_cache_version() -> str:
    """
    Fingerprint of everything that determines a cached caption's content:
    the domain's VLM system prompt (persona, target language, entity
    hints — anything in domains/<active>.yaml that feeds into
    CURRENT_DOMAIN.build_image_caption_system_prompt()), the vision model
    actually used to generate the caption, and the embedding model used
    to vectorize it.

    The vision model is read the same way LLM_CORE resolves it
    ([mistral] vision_model in config.ini, matching what
    generate_vision_description() actually calls), so swapping models —
    a version bump, or switching to a cheaper/different vision model for
    a new domain — changes the fingerprint too, not just persona/embedding
    changes as before.

    Cache lookups require this fingerprint to match (see
    MONGO_CORE.get_cached_image_caption). So editing the domain YAML's
    persona wording, changing target_lang, swapping the embedding model,
    or swapping the vision model all automatically invalidate every
    previously-cached caption — no one has to remember to bump a manual
    version number, and pre-versioning cache entries (no `version` field
    at all, or entries cached under a since-changed vision model) simply
    fail the match too.
    """
    vision_model = CONFIG.get("mistral", "vision_model", fallback="")
    fingerprint_input = (
        CURRENT_DOMAIN.build_image_caption_system_prompt()
        + "||" + EMBEDDING_CORE.model_name
        + "||" + vision_model
    ).encode("utf-8")
    return compute_sha256(fingerprint_input)[:16]  # short prefix — plenty for a cache-busting fingerprint


# Computed once at import time: CURRENT_DOMAIN, EMBEDDING_CORE, and CONFIG
# are already-initialized singletons by the time this module loads, and
# none of them change within a single process's lifetime (see
# domain_profile.py / embeddings.py / config_loader.py), so there's no
# need to recompute this per image.
_CACHE_VERSION = _compute_cache_version()


def _compute_cache_key(image_entry: dict) -> str | None:
    """
    Identity key used for cross-document caption reuse — the same image
    appearing in multiple documents (a standard reference diagram, a stock
    photo reused across a course, a letterhead) shouldn't cost a fresh VLM
    call + embedding every single time it's encountered.

      - Local files (PDF-extracted images): exact content hash — sha256 of
        the actual bytes. Catches byte-identical images regardless of which
        document/page they came from.
      - Remote URLs: the URL itself with the query string and fragment
        stripped (most cache-busting/tracking params live there). This is
        an identity *proxy*, not a guarantee: two genuinely different
        images served from the same URL over time, or the same image
        mirrored at two different URLs, won't be caught by this. True
        cross-URL dedup would require downloading and hashing bytes for
        every URL image before knowing whether a VLM call is even needed —
        which defeats the point of passing URLs straight to Mistral's
        vision API (see _image_to_model_input) and adds a network
        round-trip per image. Deliberately not doing that here; the URL
        heuristic covers the common case (repeated site assets) cheaply.

    Returns None if there's nothing to key on (missing path/url), in which
    case the caller falls back to always calling the VLM.
    """
    source_type = image_entry.get("source_type")

    if source_type == "file":
        path = image_entry.get("path")
        if not path or not Path(path).exists():
            return None
        with open(path, "rb") as f:
            return f"sha256:{compute_sha256(f.read())}"

    if source_type == "url":
        url = image_entry.get("url")
        if not url:
            return None
        parsed = urlparse(url)
        normalized = urlunparse(parsed._replace(query="", fragment=""))
        return f"url:{normalized}"

    return None


def _image_to_model_input(image_entry: dict) -> str | None:
    """
    Converts an image entry into whatever Mistral's vision API expects:
    a public URL as-is, or a base64 data URI for a local file (PDF-embedded
    images have no public URL).
    """
    source_type = image_entry.get("source_type")

    if source_type == "url":
        return image_entry.get("url")

    if source_type == "file":
        path = image_entry.get("path")
        if not path or not Path(path).exists():
            logging.warning(f"⚠️ Image file missing on disk: {path}")
            return None
        mime, _ = mimetypes.guess_type(path)
        mime = mime or "image/png"
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    return None


def _already_processed(doc_id: str, image_entry: dict) -> bool:
    """Incremental check — mirrors the pattern used in multilingual_processor.py."""
    ref = image_entry.get("url") or image_entry.get("path")
    return MONGO_CORE.chunks_collection.find_one({
        "doc_id": doc_id,
        "modality": "image",
        "image_ref": ref,
    }) is not None


def process_image(doc: dict, image_entry: dict, chunk_index_start: int,
                   page_heading_lookup: dict[int, str] | None = None) -> bool:
    """
    Captions a single image via the VLM, embeds the caption, and saves it
    as a normal chunk (modality="image"). Returns True if a chunk was saved.

    Before calling the VLM, checks a cross-document cache keyed by image
    identity (content hash for local files, normalized URL for remote
    ones) — if this exact image was already captioned anywhere else in
    this domain's corpus, that caption+vector are reused instead of paying
    for another vision-model call and another embedding call. The
    per-document chunk record is still created either way, since a hit or
    a miss here only affects HOW the caption/vector were obtained — every
    document that contains the image still gets its own citable chunk.

    page_heading_lookup (from multilingual_processor._build_page_heading_lookup,
    built once per document by the caller) maps this image's PDF page
    number to the section heading in effect on that page, so image chunks
    get the same section_title treatment as text chunks. None/empty for
    non-PDF sources (e.g. a webpage image), where page-level headings
    don't apply the same way.
    """
    doc_id = doc.get("document_id")
    ref = image_entry.get("url") or image_entry.get("path")

    if _already_processed(doc_id, image_entry):
        return False

    cache_key = _compute_cache_key(image_entry)
    cached = MONGO_CORE.get_cached_image_caption(cache_key, _CACHE_VERSION) if cache_key else None
    if cached and not cached.get("vector"):
        # A cache entry without a vector would insert a chunk with vector=None.
        # Treat it as a miss: the caption and vector are regenerated and the
        # cache entry is overwritten.
        cached = None

    if cached:
        caption = cached["caption"]
        vector = cached.get("vector")
        logging.info(f"♻️  Reusing cached caption for {ref} (doc {doc_id}) — skipped VLM + embedding call")
    else:
        model_input = _image_to_model_input(image_entry)
        if not model_input:
            return False

        caption = LLM_CORE.generate_vision_description(
            model_input,
            system_prompt=CURRENT_DOMAIN.build_image_caption_system_prompt(),
        )

        if not caption or len(caption.strip()) < MIN_CAPTION_CHARS:
            logging.warning(f"⚠️ Empty/short VLM caption for {ref} (doc {doc_id})")
            return False

        vector = EMBEDDING_CORE.get_embedding(caption)
        if vector is None:
            logging.warning(f"⚠️ Embedding failed for image caption ({ref})")
            return False

        if cache_key:
            MONGO_CORE.save_image_caption_cache(
                cache_key, cache_key.split(":", 1)[0], caption, vector, _CACHE_VERSION
            )

    chunk_doc = {
        "doc_id": doc_id,
        "hash": doc.get("content_hash"),
        "chunk_index": chunk_index_start,
        "source_url": doc.get("source_url"),
        "title": doc.get("title"),
        "original_language": CURRENT_DOMAIN.target_lang,
        "modality": "image",
        "image_ref": ref,
        "page_number": image_entry.get("page"),
        "section_title": (page_heading_lookup or {}).get(image_entry.get("page"), ""),
        # Same fields text chunks use, so downstream code (lemmatization,
        # indexer, hybrid_retriever) needs zero special-casing
        "topic": CURRENT_DOMAIN.domain_label,
        "summary": caption[:280],
        "enrichment_status": "ok",
        # Legacy field names, dual-written exactly like
        # multilingual_processor._build_chunk_doc, so any reader that hasn't
        # migrated to topic/summary yet sees image chunks too.
        "french_topic": CURRENT_DOMAIN.domain_label,
        "french_abstract": caption[:280],
        "chunk_text": caption,
        "ingested_at": _iso(doc.get("ingested_at")) or datetime.datetime.utcnow().isoformat(),
        "graph_indexed": False,
        "vector": vector,
    }
    MONGO_CORE.chunks_collection.insert_one(chunk_doc)

    del vector, chunk_doc
    gc.collect()
    return True


def process_document_images(doc: dict) -> tuple[str, int]:
    doc_id = doc.get("document_id")
    images = doc.get("images") or []
    if not images:
        return f"⏩ No images: {doc_id}", 0

    # Built once per document (not per image) — cheap, but no reason to
    # repeat it for every image in the same doc. Empty for non-PDF sources
    # (page_map is only populated on the PDF extraction path).
    page_heading_lookup = _build_page_heading_lookup(doc.get("page_map") or [])

    # Continue chunk_index numbering after whatever chunks already exist for
    # this doc. Recomputed fresh right before each insert (not snapshotted
    # once before the loop) so that re-running this on the same doc_id —
    # e.g. after a re-scrape bumps the doc's version, or a resumed/interrupted
    # run — can't hand out a chunk_index that's already taken. That collision
    # previously caused two distinct images to land on the same chunk_index,
    # which the gold-layer indexer used (in part) to build point IDs, causing
    # one of the two images to silently overwrite the other in Qdrant/ES.
    saved = 0
    for image_entry in images:
        try:
            next_index = MONGO_CORE.chunks_collection.count_documents({"doc_id": doc_id})
            if process_image(doc, image_entry, next_index, page_heading_lookup):
                saved += 1
        except Exception as e:
            logging.error(f"❌ Error processing image {image_entry} for {doc_id}: {e}")

    return f"✅ Processed images: {doc_id}", saved


def process_all_images():
    """
    Scans raw_documents for any that carry an 'images' list and captions
    the ones not yet turned into chunks. Safe to re-run — already-captioned
    images are skipped via the (doc_id, modality, image_ref) check.
    """
    print("\n" + "=" * 80)
    print("SILVER LAYER: IMAGE PROCESSING (VLM CAPTIONING)")
    print(f"Domain: {CURRENT_DOMAIN.domain_label}")
    print("=" * 80 + "\n")

    query = {"images": {"$exists": True, "$not": {"$size": 0}}}
    total_docs = MONGO_CORE.raw_collection.count_documents(query)

    if total_docs == 0:
        print("⚠️ No documents with images found.")
        return

    print(f"📊 Found {total_docs} documents with at least one image\n")

    cursor = MONGO_CORE.raw_collection.find(query).batch_size(1)

    total_images_saved = 0
    processed = 0

    for doc in tqdm(cursor, total=total_docs, desc="Captioning images", unit="doc"):
        msg, count = process_document_images(doc)
        total_images_saved += count
        processed += 1
        if count:
            tqdm.write(f"  {msg} ({count} image chunks)")
        del doc
        gc.collect()

    print("\n" + "=" * 80)
    print("✅ IMAGE PROCESSING COMPLETE")
    print(f"   - Documents scanned : {processed}")
    print(f"   - Image chunks saved: {total_images_saved}")
    print("=" * 80)


if __name__ == "__main__":
    process_all_images()