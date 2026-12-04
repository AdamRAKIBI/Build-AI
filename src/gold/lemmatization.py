import logging
import spacy
from pymongo import UpdateOne
from tqdm import tqdm
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.mongo_manager import MONGO_CORE
from src.core.file_manager import save_json
from src.core.model_router import ModelRouter

# Load Config
LEMMAS_DIR = CONFIG.get_path("paths", "lemmas_dir")

# ==========================================================
# PER-LANGUAGE spaCy MODELS
# ==========================================================
# Previously this module loaded ONE spaCy model globally (CONFIG [spacy]
# model, e.g. fr_core_news_sm) and ran every chunk through it regardless of
# the chunk's actual language — so German/English text was silently
# lemmatized with a French model, producing garbage lemma_text and hurting
# BM25 recall for anything non-French.
#
# Now one model is configured per language bucket (same fr/de/en/es split as
# ModelRouter's LLM routing, plus 'es' which the LLM-routing side folds into
# the French/Spanish provider path rather than keeping as its own bucket —
# see model_router.py). [spacy] model_fr / model_de / model_en / model_es are
# the config keys; model_fr falls back to the old single "model" key so an
# existing config.ini with only `[spacy] model = fr_core_news_sm` keeps
# working unchanged for French chunks. de/en/es have sensible spaCy package
# defaults that you'll need to `python -m spacy download <name>` to use —
# if a model isn't installed, that language's lemmatization is skipped
# (logged once) rather than crashing the whole run or being silently
# processed with the wrong language's model. A chunk whose language falls
# outside this set is bucketed to French by ModelRouter.bucket_language_code
# (not English — see that function's docstring), so it's lemmatized with the
# French model rather than being left unlemmatized; the corpus has no such
# language in it today.
LANGUAGE_MODELS = {
    "fr": CONFIG.get("spacy", "model_fr", fallback=CONFIG.get("spacy", "model", fallback="fr_core_news_sm")),
    "de": CONFIG.get("spacy", "model_de", fallback="de_core_news_sm"),
    "en": CONFIG.get("spacy", "model_en", fallback="en_core_web_sm"),
    "es": CONFIG.get("spacy", "model_es", fallback="es_core_news_sm"),
}

_NLP_CACHE: dict[str, "spacy.Language | None"] = {}


def _get_nlp(language: str | None):
    """Lazily load & cache the spaCy model for a chunk's language bucket.
    Returns None (after logging once per bucket) if that model isn't
    installed, so lemmatization degrades gracefully per-language instead
    of an all-or-nothing global failure."""
    bucket = ModelRouter.bucket_language_code(language)
    if bucket in _NLP_CACHE:
        return _NLP_CACHE[bucket]

    model_name = LANGUAGE_MODELS.get(bucket, LANGUAGE_MODELS["fr"])
    try:
        nlp = spacy.load(model_name)
        logging.info(f"✅ spaCy model loaded for '{bucket}': {model_name}")
    except Exception as e:
        logging.warning(
            f"⚠️ spaCy model '{model_name}' for language '{bucket}' not available "
            f"({e}) — lemmatization will be skipped for '{bucket}' chunks. "
            f"Install it with: python -m spacy download {model_name}"
        )
        nlp = None
    _NLP_CACHE[bucket] = nlp
    return nlp


def lemmatize_text(text: str, language: str | None = None) -> str:
    """
    Clean and lemmatize text for BM25 indexing, using the spaCy model that
    matches `language` (bucketed to fr/de/en via ModelRouter). Falls back
    to a lowercased, unlemmatized copy of the text if no model is
    available for that language, so lemma_text is never silently empty
    for a language you haven't installed a model for — it just won't
    benefit from stemming/stopword removal.
    """
    if not text:
        return ""

    nlp = _get_nlp(language)
    if not nlp:
        return text.lower()

    doc = nlp(text)

    # Keep only useful words (no stop words, no punctuation)
    lemmas = [
        token.lemma_.lower() for token in doc
        if not token.is_punct and not token.is_space and not token.is_stop and token.text.isalpha()
    ]
    return " ".join(lemmas)

def generate_lemmas_from_chunks():
    print(f"\n--- GOLD LAYER: Starting Lemmatization for {CURRENT_DOMAIN.domain_label} (Mongo + Local Save) ---")
    
    # 1. Setup — skip chunks that already have lemma_text
    query = {"lemma_text": {"$exists": False}}
    total_docs = MONGO_CORE.chunks_collection.count_documents(query)
    already_done = MONGO_CORE.chunks_collection.count_documents({"lemma_text": {"$exists": True}})

    if already_done:
        print(f"  ⏩ Skipping {already_done} already-lemmatized chunks")
    if total_docs == 0:
        print("  ✅ All chunks already lemmatized.")
        return

    # Fetch IDs upfront to avoid cursor timeout on slow processing
    chunk_ids = [
        doc["_id"]
        for doc in MONGO_CORE.chunks_collection.find(query, {"_id": 1})
    ]

    batch_updates = []
    BATCH_SIZE = 500

    # 2. Iterate
    for chunk_id in tqdm(chunk_ids, total=total_docs, desc="Lemmatizing"):
        chunk_data = MONGO_CORE.chunks_collection.find_one({"_id": chunk_id})
        if not chunk_data:
            continue
        try:
            # Combine fields for rich context — prefer the generic field
            # names, fall back to the legacy French-named ones for chunks
            # written before the domain-profile migration
            parts = [
                chunk_data.get('topic') or chunk_data.get('french_topic') or "",
                chunk_data.get('summary') or chunk_data.get('french_abstract') or "",
                chunk_data.get('chunk_text') or ""
            ]
            text_to_lemmatize = " ".join(parts)
            
            # Generate Lemma — routed to the model matching this chunk's
            # own language, not a single global one (see LANGUAGE_MODELS above)
            lemma = lemmatize_text(text_to_lemmatize, chunk_data.get('original_language'))
            
            # --- ACTION A: Update MongoDB (For Pipeline Efficiency) ---
            batch_updates.append(
                UpdateOne(
                    {"_id": chunk_data["_id"]}, 
                    {"$set": {"lemma_text": lemma}}
                )
            )
            
            # --- ACTION B: Save to Disk (For User Inspection) ---
            # We use the Mongo ID as the filename to keep it unique
            output_data = {
                "doc_id": chunk_data.get('doc_id'),
                "chunk_id": str(chunk_data["_id"]),
                "lemma": lemma,
                "metadata_summary": f"Lang: {chunk_data.get('original_language')}, Topic: {chunk_data.get('topic') or chunk_data.get('french_topic')}"
            }
            
            # Save to src/data/gold/lemmas/
            save_json(output_data, LEMMAS_DIR / f"{chunk_data['_id']}.json")

            # Execute Mongo Batch if full
            if len(batch_updates) >= BATCH_SIZE:
                MONGO_CORE.chunks_collection.bulk_write(batch_updates)
                batch_updates = []

        except Exception as e:
            print(f"Error processing chunk {chunk_data.get('_id', 'unknown')}: {e}")

    # 3. Flush remaining Mongo updates
    if batch_updates:
        MONGO_CORE.chunks_collection.bulk_write(batch_updates)
        
    print(f"✓ Lemmatization complete.")
    print(f"  - MongoDB updated with 'lemma_text'.")
    print(f"  - Local files saved to: {LEMMAS_DIR}")