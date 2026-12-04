"""
Pipeline Orchestrator for the Domain-Generalized RAG System
Runs the complete medallion architecture: Bronze → Silver → Gold

The active domain (BTP, medical, ...) is read from [domain] active in
config.ini / domains/<active>.yaml — this script itself has no domain
knowledge, it just runs whatever CURRENT_DOMAIN resolves to.

Usage:
    python run_pipeline.py --full        Run complete pipeline (bronze → silver → gold)
    python run_pipeline.py --bronze      Run only the bronze layer (scraping)
    python run_pipeline.py --silver      Run only the silver layer (text chunking + image captioning)
    python run_pipeline.py --images      Run only image captioning (VLM) — useful to backfill
                                         after enabling the feature, without re-scraping/re-chunking
    python run_pipeline.py --gold        Run all gold layer tasks
    python run_pipeline.py --stats       Show database and index statistics
    python run_pipeline.py --migrate     Backfill section_title / page_number / modality
                                         on existing chunks (run once after upgrade)
    python run_pipeline.py --reindex     Re-run gold indexing only
                                         (useful after schema changes)
"""

import argparse
import logging
import time
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


# ==========================================================
# DOMAIN SAFETY CHECK
# ==========================================================

def _domain_safety_check():
    """
    Warns (does not block) if the configured Qdrant collection / ES index
    names don't look like they belong to the active domain — e.g. you
    switched [domain] active = medical but collection_name is still
    "btp_mcq_multilingual". Cheap heuristic, not a hard guarantee, but
    catches the most common footgun after a domain switch.
    """
    try:
        from src.core.config_loader import CONFIG
        from src.core.domain_profile import CURRENT_DOMAIN

        collection = CONFIG.get("qdrant", "collection_name", fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")
        index_name = CONFIG.get("elasticsearch", "index_name", fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")

        print(f"🌐 Active domain: {CURRENT_DOMAIN.domain_label} ({CURRENT_DOMAIN.domain_id})")

        mismatches = []
        if CURRENT_DOMAIN.domain_id not in collection.lower():
            mismatches.append(f"qdrant.collection_name = '{collection}'")
        if CURRENT_DOMAIN.domain_id not in index_name.lower():
            mismatches.append(f"elasticsearch.index_name = '{index_name}'")

        if mismatches:
            print(
                f"⚠️  Domain mismatch warning: active domain is '{CURRENT_DOMAIN.domain_id}' but "
                f"{' and '.join(mismatches)} don't reference it. If another domain already wrote "
                f"to this collection/index, you may be about to mix data from two domains.\n"
                f"   → rename the config key(s) above, or confirm this is intentional."
            )
    except Exception as e:
        logging.warning(f"Domain safety check skipped: {e}")


# ==========================================================
# LAYER RUNNERS
# ==========================================================

def run_bronze_layer() -> bool:
    """Bronze Layer: Web scraping, PDF extraction, metadata storage."""
    _section_header("🥉 BRONZE LAYER: Data Ingestion")
    try:
        from src.bronze.ai_scraper import scrape_multilingual_sources
        start = time.time()
        scrape_multilingual_sources()
        print(f"✅ Bronze layer completed in {time.time() - start:.2f}s")
        return True
    except Exception as e:
        print(f"❌ Bronze layer failed: {e}")
        logging.error("Bronze layer error", exc_info=True)
        return False


def run_silver_layer() -> bool:
    """
    Silver Layer: text chunking + embeddings + summary/topic extraction
    (step 1, fatal if it fails), then VLM image captioning (step 2,
    non-fatal — a raw doc with no images just gets skipped there).
    """
    _section_header("🥈 SILVER LAYER: Data Processing")

    try:
        print("\n📝 Step 1/2: Text chunking & embeddings")
        from src.silver.multilingual_processor import process_multilingual_data
        start = time.time()
        process_multilingual_data()
        print(f"✅ Text processing completed in {time.time() - start:.2f}s")
    except Exception as e:
        print(f"❌ Silver layer failed: {e}")
        logging.error("Silver layer error", exc_info=True)
        return False  # Fatal — no text chunks means nothing downstream works

    run_image_layer()  # Non-fatal — see function docstring

    return True


def run_image_layer() -> bool:
    """VLM image captioning — turns extracted images into normal text chunks."""
    print("\n🖼️  Step 2/2: Image captioning (VLM)")
    try:
        from src.silver.image_processor import process_all_images
        start = time.time()
        process_all_images()
        print(f"✅ Image captioning completed in {time.time() - start:.2f}s")
        return True
    except Exception as e:
        print(f"⚠️ Image captioning failed (non-fatal): {e}")
        logging.error("Image captioning error", exc_info=True)
        return False


def run_gold_layer() -> bool:
    """
    Gold Layer: Lemmatisation → Vector + keyword indexing → Knowledge graph.
    Lemmatisation and graph-building failures are non-fatal; indexing failure is.
    """
    _section_header("🥇 GOLD LAYER: Indexing & Knowledge Graph")
    success = True

    # Step 1 — Lemmatisation
    try:
        print("\n📚 Step 1/3: Lemmatisation")
        from src.gold.lemmatization import generate_lemmas_from_chunks
        start = time.time()
        generate_lemmas_from_chunks()
        print(f"✅ Lemmatisation completed in {time.time() - start:.2f}s")
    except Exception as e:
        print(f"⚠️ Lemmatisation failed (non-fatal): {e}")
        logging.error("Lemmatisation error", exc_info=True)
        success = False

    # Step 2 — Vector + keyword indexing (fatal if this fails)
    try:
        print("\n🔍 Step 2/3: Vector & Keyword Indexing")
        from src.gold.indexer import process_indexing
        start = time.time()
        process_indexing()
        print(f"✅ Indexing completed in {time.time() - start:.2f}s")
    except Exception as e:
        print(f"❌ Indexing failed: {e}")
        logging.error("Indexing error", exc_info=True)
        return False  # Fatal — stop gold layer

    # Step 3 — Knowledge graph (non-fatal)
    try:
        print("\n🕸️  Step 3/3: Knowledge Graph Building")
        from src.gold.graph_indexer import process_graph_indexing
        start = time.time()
        process_graph_indexing()
        print(f"✅ Graph indexing completed in {time.time() - start:.2f}s")
    except Exception as e:
        print(f"⚠️ Graph indexing failed (non-fatal): {e}")
        logging.error("Graph indexing error", exc_info=True)
        success = False

    return success


def run_reindex() -> bool:
    """Re-run gold indexing only (skips lemmatisation and graph building)."""
    _section_header("🔄 REINDEX: Vector & Keyword Indexing")
    try:
        from src.gold.indexer import process_indexing
        start = time.time()
        process_indexing()
        print(f"✅ Reindex completed in {time.time() - start:.2f}s")
        return True
    except Exception as e:
        print(f"❌ Reindex failed: {e}")
        logging.error("Reindex error", exc_info=True)
        return False


# ==========================================================
# ONE-OFF MIGRATION
# ==========================================================

def run_migration() -> bool:
    """
    Backfills section_title, page_number, and modality on MongoDB chunks
    that were created before these fields existed.

    Safe to run multiple times — uses $exists check so it only touches
    documents that are actually missing the fields.

    After running this, re-run --reindex so Qdrant and Elasticsearch
    pick up the new fields.
    """
    _section_header("🔧 MIGRATION: Backfilling section_title / page_number / modality")

    try:
        from src.core.mongo_manager import MONGO_CORE

        query  = {"section_title": {"$exists": False}}
        count  = MONGO_CORE.chunks_collection.count_documents(query)

        modality_query = {"modality": {"$exists": False}}
        modality_count = MONGO_CORE.chunks_collection.count_documents(modality_query)

        if count == 0 and modality_count == 0:
            print("✅ No chunks to migrate — all chunks already have these fields.")
            return True

        if count:
            print(f"📊 Found {count} chunks missing section_title / page_number.")
            print("   Setting defaults (empty string for section_title, 0 for page_number)…")
            result = MONGO_CORE.chunks_collection.update_many(
                query,
                {"$set": {"section_title": "", "page_number": 0}},
            )
            print(f"✅ section_title/page_number backfilled: {result.modified_count} chunks updated.")

        if modality_count:
            # Every chunk created before image_processor.py existed is a text
            # chunk by definition — safe default.
            print(f"📊 Found {modality_count} chunks missing modality.")
            result = MONGO_CORE.chunks_collection.update_many(
                modality_query,
                {"$set": {"modality": "text"}},
            )
            print(f"✅ modality backfilled: {result.modified_count} chunks updated.")

        print(
            "\n⚠️  Run  --reindex  next to push the new fields into Qdrant and "
            "Elasticsearch so citations work immediately."
        )
        return True

    except Exception as e:
        print(f"❌ Migration failed: {e}")
        logging.error("Migration error", exc_info=True)
        return False


# ==========================================================
# STATISTICS
# ==========================================================

def show_stats():
    """Display a summary of all database and index counts."""
    _section_header("📊 DATABASE STATISTICS")

    from src.core.domain_profile import CURRENT_DOMAIN

    # MongoDB
    try:
        from src.core.mongo_manager import MONGO_CORE
        stats = MONGO_CORE.get_stats()
        print(f"\nMongoDB (domain: {CURRENT_DOMAIN.domain_label}):")
        print(f"  📄 Raw documents       : {stats['raw_documents']}")
        print(f"  📦 Chunks              : {stats['chunks']}")
        print(f"  🕸️  Graph-indexed chunks: {stats['chunks_graph_indexed']}")
        print(f"  📝 Exams generated     : {stats['exams_generated']}")

        # Chunk citation field coverage
        has_section = MONGO_CORE.chunks_collection.count_documents(
            {"section_title": {"$exists": True, "$ne": ""}}
        )
        has_page = MONGO_CORE.chunks_collection.count_documents(
            {"page_number": {"$exists": True, "$gt": 0}}
        )
        total = stats["chunks"]
        if total:
            print(f"\n  📍 Citation field coverage (out of {total} chunks):")
            print(f"     section_title populated : {has_section} ({has_section*100//total}%)")
            print(f"     page_number > 1         : {has_page}    ({has_page*100//total}%)")
            if has_section < total or has_page < total:
                print(
                    "\n  💡 Run  --migrate  then  --reindex  to fill in missing "
                    "citation fields on pre-existing chunks."
                )

        # Image / VLM coverage
        docs_with_images = MONGO_CORE.raw_collection.count_documents(
            {"images": {"$exists": True, "$not": {"$size": 0}}}
        )
        image_chunks = MONGO_CORE.chunks_collection.count_documents({"modality": "image"})
        if docs_with_images or image_chunks:
            print(f"\n  🖼️  Image / VLM coverage:")
            print(f"     Raw docs with images    : {docs_with_images}")
            print(f"     Image chunks captioned  : {image_chunks}")
            if docs_with_images and image_chunks == 0:
                print("     💡 Docs have images but none captioned yet — run  --images")

    except Exception as e:
        print(f"❌ Could not retrieve MongoDB stats: {e}")

    # Qdrant
    try:
        from qdrant_client import QdrantClient
        from src.core.config_loader import CONFIG
        url        = CONFIG.get("qdrant", "url",             fallback="http://localhost:6333")
        collection = CONFIG.get("qdrant", "collection_name", fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")
        count      = QdrantClient(url=url).count(collection_name=collection)
        print(f"\nQdrant ({collection}):")
        print(f"  🔢 Vectors indexed: {count.count}")
    except Exception as e:
        print(f"\n⚠️ Qdrant unavailable: {e}")

    # Elasticsearch
    try:
        from elasticsearch import Elasticsearch
        from src.core.config_loader import CONFIG
        url   = CONFIG.get("elasticsearch", "url",        fallback="http://localhost:9200")
        index = CONFIG.get("elasticsearch", "index_name", fallback=f"{CURRENT_DOMAIN.domain_id}_chunks")
        es    = Elasticsearch(url, verify_certs=False, ssl_show_warn=False)
        count = es.count(index=index)
        print(f"\nElasticsearch ({index}):")
        print(f"  📊 Documents indexed: {count['count']}")
    except Exception as e:
        print(f"\n⚠️ Elasticsearch unavailable: {e}")


# ==========================================================
# FULL PIPELINE
# ==========================================================

def run_full_pipeline():
    """Run Bronze → Silver (text + images) → Gold in sequence."""
    _section_header(
        f"🚀 RAG PIPELINE — FULL EXECUTION\n"
        f"   Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    _domain_safety_check()

    overall_start = time.time()

    if not run_bronze_layer():
        print("\n❌ Pipeline stopped: Bronze layer failed.")
        return

    if not run_silver_layer():
        print("\n❌ Pipeline stopped: Silver layer failed.")
        return

    run_gold_layer()  # Non-fatal partial failures are tolerated

    total = time.time() - overall_start
    print(f"\n{'='*60}")
    print(f"✅ PIPELINE COMPLETED in {total:.1f}s  ({total/60:.1f} min)")
    print(f"{'='*60}")

    show_stats()


# ==========================================================
# HELPERS
# ==========================================================

def _section_header(title: str):
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")


# ==========================================================
# CLI
# ==========================================================

def main():
    parser = argparse.ArgumentParser(
        description="Domain-Generalized RAG Pipeline Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--full",    action="store_true", help="Run complete pipeline")
    parser.add_argument("--bronze",  action="store_true", help="Run bronze layer only (scraping)")
    parser.add_argument("--silver",  action="store_true", help="Run silver layer only (chunking + images)")
    parser.add_argument("--images",  action="store_true", help="Run image captioning (VLM) only — backfill without re-scraping")
    parser.add_argument("--gold",    action="store_true", help="Run all gold layer tasks")
    parser.add_argument("--reindex", action="store_true", help="Re-run vector/keyword indexing only")
    parser.add_argument("--migrate", action="store_true",
                        help="Backfill section_title/page_number/modality on existing chunks")
    parser.add_argument("--stats",   action="store_true", help="Show database statistics")

    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        return

    if args.stats:
        show_stats()
    elif args.migrate:
        ok = run_migration()
        if ok:
            print("\n💡 Tip: run  --reindex  next to propagate the changes to Qdrant & ES.")
    elif args.full:
        run_full_pipeline()
    elif args.bronze:
        _domain_safety_check()
        run_bronze_layer()
    elif args.silver:
        _domain_safety_check()
        run_silver_layer()
    elif args.images:
        _domain_safety_check()
        run_image_layer()
    elif args.gold:
        _domain_safety_check()
        run_gold_layer()
    elif args.reindex:
        run_reindex()


if __name__ == "__main__":
    main()