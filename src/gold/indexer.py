import uuid
import concurrent.futures
from tqdm import tqdm
from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams, PointStruct
from elasticsearch import Elasticsearch, helpers
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
from src.core.mongo_manager import MONGO_CORE
from src.core.embeddings import EMBEDDING_CORE
from src.core.model_router import ModelRouter
import logging

# Config — fallback names are derived from the active domain so different
# domains don't silently collide in the same Qdrant/Elasticsearch index
QDRANT_URL = CONFIG.get("qdrant", "url", fallback="http://localhost:6333")
COLLECTION = CONFIG.get("qdrant", "collection_name", fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")

# Get vector dimension from embedding model
VECTOR_DIM = EMBEDDING_CORE.get_vector_dimension()

ES_URL = CONFIG.get("elasticsearch", "url", fallback="http://localhost:9200")
ES_INDEX_NAME = CONFIG.get("elasticsearch", "index_name", fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")

# Built-in Elasticsearch analyzers (stemming + stopwords + language-specific
# tokenization, e.g. French elision "l'article" -> "article") for each
# language bucket. Same fr/de/en/es split as ModelRouter.bucket_language_code()
# (note: that function's fallback for anything outside this set is French, not
# English — see its docstring). Only takes effect for indices created AFTER
# this mapping was updated; ensure_collections() below only creates the
# mapping if the index doesn't already exist, so an already-existing
# Elasticsearch index from before Spanish support was added won't retroactively
# get a "text_es" field — it would need to be recreated/reindexed.
_ES_LANGUAGE_ANALYZERS = {"fr": "french", "de": "german", "en": "english", "es": "spanish"}

# Clients
QDRANT_CLIENT = QdrantClient(url=QDRANT_URL)
ES_CLIENT = Elasticsearch(ES_URL, verify_certs=False, ssl_show_warn=False)

def ensure_collections():
    """Ensure Qdrant collection and Elasticsearch index exist"""
    # 1. Check/Create Qdrant Collection
    try:
        QDRANT_CLIENT.get_collection(COLLECTION)
        logging.info(f"✅ Qdrant collection '{COLLECTION}' exists")
    except Exception:
        logging.info(f"🚀 Creating Qdrant collection: {COLLECTION} (Dim: {VECTOR_DIM})")
        QDRANT_CLIENT.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(
                size=VECTOR_DIM, 
                distance=Distance.COSINE
            )
        )

    # 2. Check/Create Elastic Index
    if not ES_CLIENT.indices.exists(index=ES_INDEX_NAME):
        logging.info(f"🚀 Creating Elasticsearch index: {ES_INDEX_NAME}")

        # Custom BM25 similarity from config — these keys existed in
        # config.ini but were never actually applied to the index before.
        bm25_k1 = CONFIG.getfloat("elasticsearch", "bm25_k1", fallback=1.2)
        bm25_b = CONFIG.getfloat("elasticsearch", "bm25_b", fallback=0.75)

        # Per-language "text" fields (french/german/english analyzers) so
        # BM25 actually stems/matches French and German content correctly,
        # instead of every language being tokenized with the English-ish
        # default analyzer. The plain "text" field is kept alongside these
        # with the default analyzer as an unstemmed exact-match fallback
        # (useful for technical codes like "DTU 21" that shouldn't be
        # stemmed) and remains the field the raw chunk text is read back
        # from for display/citation — analyzer choice only affects how a
        # field is tokenized for search, not what's stored in _source, so
        # this doesn't touch the literal text used by rag_qa's grounding
        # check.
        text_field_props = {
            "text": {"type": "text", "similarity": "domain_bm25"},
            "lemma_text": {"type": "text", "similarity": "domain_bm25"},
        }
        for lang, analyzer in _ES_LANGUAGE_ANALYZERS.items():
            text_field_props[f"text_{lang}"] = {
                "type": "text",
                "analyzer": analyzer,
                "similarity": "domain_bm25",
            }

        mapping = {
            "settings": {
                "similarity": {
                    "domain_bm25": {"type": "BM25", "k1": bm25_k1, "b": bm25_b}
                }
            },
            "mappings": {
                "properties": {
                    **text_field_props,
                    "topic": {"type": "text", "similarity": "domain_bm25"},
                    # Populated by multilingual_processor.py (silver) from
                    # ai_scraper.py's page_map/section_headings, and
                    # forwarded here via process_batch() below. Empty
                    # string for docs with no page/heading structure.
                    "section_title": {"type": "text", "similarity": "domain_bm25"},
                    "filename": {"type": "keyword"},
                    "chunk_index": {"type": "integer"},
                    "source_url": {"type": "keyword"},
                    "language": {"type": "keyword"},
                    "modality": {"type": "keyword"},  # "text" or "image"
                    # Forwarded so BM25-only hits carry the same citation
                    # metadata as vector hits (page numbers, image thumbnails).
                    "doc_id": {"type": "keyword"},
                    "page_number": {"type": "integer"},
                    "image_ref": {"type": "keyword"},
                }
            }
        }
        ES_CLIENT.indices.create(index=ES_INDEX_NAME, body=mapping)
    else:
        logging.info(f"✅ Elasticsearch index '{ES_INDEX_NAME}' exists")

def process_batch(docs: list[dict]):
    """
    Process a batch: Uses pre-computed vectors when available, generates missing ones.
    """
    
    vectors = []
    texts_to_embed = []
    indices_to_embed = []

    # A. Smart Embedding Strategy - Use existing vectors when possible
    for i, doc in enumerate(docs):
        existing_vector = doc.get("vector")
        
        if existing_vector and isinstance(existing_vector, list) and len(existing_vector) == VECTOR_DIM:
            vectors.append(existing_vector)
        else:
            vectors.append(None) 
            texts_to_embed.append(doc.get("chunk_text", ""))
            indices_to_embed.append(i)

    # B. Generate missing vectors locally (Batch inference)
    if texts_to_embed:
        logging.info(f"🔄 Generating {len(texts_to_embed)} missing embeddings...")
        new_vectors = EMBEDDING_CORE.get_batch_embeddings(texts_to_embed, show_progress=False)
        
        for idx, vec in zip(indices_to_embed, new_vectors):
            if vec is not None:
                vectors[idx] = vec
            else:
                logging.warning(f"⚠️ Failed to generate embedding for doc at index {idx}")

    # C. Prepare Payloads (only for docs with valid vectors)
    qdrant_points = []
    es_actions = []
    valid_mongo_ids = []  # chunks that actually produced a point (see step D)
    
    for i, doc in enumerate(docs):
        if not vectors[i] or len(vectors[i]) != VECTOR_DIM:
            logging.warning(f"⚠️ Skipping doc {doc.get('doc_id')}_{doc.get('chunk_index')} - invalid vector")
            continue

        # Deterministic ID — keyed on doc_id, NOT content_hash (see earlier
        # fix). For images specifically, chunk_index is a positional count
        # (existing_chunks + i in image_processor.py) and is NOT a stable
        # identity — it can collide across re-runs/re-versioned docs, unlike
        # for text chunks where indices are assigned once per full doc pass.
        # image_ref (the actual image URL/path) is the real stable identity
        # for an image, so use that instead of chunk_index when modality is
        # "image".
        doc_id_key = doc.get("doc_id") or str(doc.get("_id", "unknown"))
        chunk_idx = doc.get("chunk_index", 0)
        modality = doc.get("modality") or "text"
        if modality == "image" and doc.get("image_ref"):
            identity_key = f"{doc_id_key}_{modality}_{doc.get('image_ref')}"
        else:
            identity_key = f"{doc_id_key}_{chunk_idx}_{modality}"
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, identity_key))
        
        # Extract display name: prefer filename, then title, then doc_id
        final_filename = doc.get("filename") or doc.get("title") or doc.get("doc_id", "Unknown Document")

        # Prefer the generic field name; fall back to the legacy French-named
        # one for chunks written before the domain-profile migration
        topic = doc.get("topic") or doc.get("french_topic", "")

        # Qdrant Payload
        qdrant_points.append(PointStruct(
            id=point_id,
            vector=vectors[i],
            payload={
                "text": doc.get("chunk_text", ""),
                "filename": final_filename,
                "chunk_index": chunk_idx,
                "source_url": doc.get("source_url", ""),
                "topic": topic,
                "original_language": doc.get("original_language", ""),
                "doc_id": doc.get("doc_id", ""),
                "modality": modality,
                "image_ref": doc.get("image_ref", ""),
                "page_number": doc.get("page_number"),
                "section_title": doc.get("section_title", ""),
            }
        ))
        
        # Elastic Document — the raw chunk text is duplicated into a
        # language-specific field (text_fr / text_de / text_en) chosen by
        # ModelRouter.bucket_language_code(), so BM25 stems/matches it with
        # the right analyzer. "text" (default analyzer, unstemmed) is kept
        # too as an exact-match fallback and remains the field read back
        # for the actual chunk content shown to the user/LLM.
        chunk_text = doc.get("chunk_text", "")
        lang_bucket = ModelRouter.bucket_language_code(doc.get("original_language"))

        es_source = {
            "text": chunk_text,
            "lemma_text": doc.get("lemma_text", ""),
            "topic": topic,
            "filename": final_filename,
            "chunk_index": chunk_idx,
            "source_url": doc.get("source_url", ""),
            "language": doc.get("original_language", ""),
            "modality": modality,
            "section_title": doc.get("section_title", ""),
            "doc_id": doc.get("doc_id", ""),
            "page_number": doc.get("page_number"),
            "image_ref": doc.get("image_ref", ""),
        }
        es_source[f"text_{lang_bucket}"] = chunk_text

        es_actions.append({
            "_index": ES_INDEX_NAME,
            "_id": point_id,
            "_source": es_source,
        })
        if doc.get("_id") is not None:
            valid_mongo_ids.append(doc["_id"])

    # D. Parallel upload. Each uploader returns True only if everything it
    # was given was accepted, and chunks are flagged qdrant_indexed only once
    # BOTH stores succeeded, and only for chunks that actually produced a
    # point. Previously every doc in the batch -- including ones skipped for
    # an invalid vector -- was flagged as soon as Qdrant alone succeeded, so
    # an Elasticsearch failure was never retried. Upserts are idempotent
    # (deterministic ids), so re-running a whole batch is safe.
    def upload_to_qdrant() -> bool:
        if not qdrant_points:
            return True
        try:
            QDRANT_CLIENT.upsert(collection_name=COLLECTION, points=qdrant_points)
            logging.info(f"✅ Uploaded {len(qdrant_points)} points to Qdrant")
            return True
        except Exception as e:
            logging.error(f"❌ Qdrant upload failed: {e}")
            return False

    def upload_to_elastic() -> bool:
        if not es_actions:
            return True
        try:
            success, failed = helpers.bulk(ES_CLIENT, es_actions, raise_on_error=False)
            logging.info(f"✅ Uploaded {success} docs to Elasticsearch")
            if failed:
                logging.warning(f"⚠️ {len(failed)} Elasticsearch uploads failed")
                return False
            return True
        except Exception as e:
            logging.error(f"❌ Elasticsearch upload failed: {e}")
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        future_qdrant = executor.submit(upload_to_qdrant)
        future_elastic = executor.submit(upload_to_elastic)
        qdrant_ok = future_qdrant.result()
        elastic_ok = future_elastic.result()

    if qdrant_ok and elastic_ok:
        if valid_mongo_ids:
            MONGO_CORE.chunks_collection.update_many(
                {"_id": {"$in": valid_mongo_ids}},
                {"$set": {"qdrant_indexed": True}},
            )
    else:
        logging.warning(
            f"⚠️ Batch NOT marked as indexed (qdrant_ok={qdrant_ok}, "
            f"elastic_ok={elastic_ok}) — it will be retried on the next run"
        )


def process_indexing():
    """
    Main indexing function with improved error handling.
    """
    print("\n--- GOLD LAYER: Starting Vector & Keyword Indexing ---")
    
    ensure_collections()
    
    query = {"qdrant_indexed": {"$ne": True}}
    total_docs = MONGO_CORE.chunks_collection.count_documents(query)
    already_done = MONGO_CORE.chunks_collection.count_documents({"qdrant_indexed": True})

    if already_done:
        print(f"  ⏩ Skipping {already_done} already-indexed chunks")
    if total_docs == 0:
        print("✅ All chunks already indexed.")
        return

    print(f"📊 Found {total_docs} chunks to index")

    chunk_ids = [
        doc["_id"]
        for doc in MONGO_CORE.chunks_collection.find(query, {"_id": 1})
    ]

    BATCH_SIZE = 50
    current_batch = []

    for chunk_id in tqdm(chunk_ids, total=total_docs, desc="Indexing Batches"):
        doc = MONGO_CORE.chunks_collection.find_one({"_id": chunk_id})
        if not doc:
            continue
        current_batch.append(doc)
        
        if len(current_batch) >= BATCH_SIZE:
            try:
                process_batch(current_batch)
            except Exception as e:
                logging.error(f"❌ Batch processing failed: {e}")
            current_batch = []
    
    if current_batch:
        try:
            process_batch(current_batch)
        except Exception as e:
            logging.error(f"❌ Final batch processing failed: {e}")
    
    print("✅ Gold Layer Indexing Complete")
    
    try:
        qdrant_count = QDRANT_CLIENT.count(collection_name=COLLECTION)
        print(f"📊 Qdrant: {qdrant_count.count} vectors indexed")
    except:
        pass
    
    try:
        es_count = ES_CLIENT.count(index=ES_INDEX_NAME)
        print(f"📊 Elasticsearch: {es_count['count']} documents indexed")
    except:
        pass

if __name__ == "__main__":
    process_indexing()