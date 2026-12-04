"""
One-off migration for the batch-1 fixes. Safe to re-run. DRY RUN by default.

1. Backfills `title` onto chunks written before multilingual_processor.py /
   image_processor.py started copying it from the raw document (indexer.py
   prefers filename > title > doc_id for the citation label, so without this,
   existing chunks keep showing the URL-slug doc_id).

2. With --reindex, clears `qdrant_indexed` on every chunk so the next
   `python -m src.gold.indexer` run re-pushes them. That is what gets the new
   title / page_number / image_ref / doc_id fields into Elasticsearch and
   Qdrant for existing data. No embedding work is repeated: process_batch()
   reuses the vectors already stored in Mongo, and point IDs are
   deterministic, so re-upserting overwrites in place instead of duplicating.
   (Elasticsearch: the new fields are added by dynamic mapping on an existing
   index; only recreate the index if you want the explicit mapping types.)

Usage (from the project root):
    python -m src.core.backfill_chunk_titles                    # dry run
    python -m src.core.backfill_chunk_titles --apply            # titles only
    python -m src.core.backfill_chunk_titles --apply --reindex  # titles + re-index flag
"""

import argparse

from src.core.mongo_manager import MONGO_CORE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="actually write changes (default: dry run)")
    ap.add_argument("--reindex", action="store_true", help="also clear qdrant_indexed on all chunks")
    args = ap.parse_args()

    raw, chunks = MONGO_CORE.raw_collection, MONGO_CORE.chunks_collection
    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"--- backfill_chunk_titles [{mode}] ---")

    doc_ids = chunks.distinct("doc_id", {"$or": [{"title": {"$exists": False}}, {"title": None}]})
    print(f"Documents with at least one title-less chunk: {len(doc_ids)}")

    titled_docs = chunk_updates = no_title = 0
    for doc_id in doc_ids:
        raw_doc = raw.find_one({"document_id": doc_id}, {"title": 1})
        title = (raw_doc or {}).get("title")
        if not title:
            no_title += 1
            continue
        flt = {"doc_id": doc_id, "$or": [{"title": {"$exists": False}}, {"title": None}]}
        if args.apply:
            chunk_updates += chunks.update_many(flt, {"$set": {"title": title}}).modified_count
        else:
            chunk_updates += chunks.count_documents(flt)
        titled_docs += 1

    print(f"  documents with a title in raw_documents: {titled_docs}")
    print(f"  documents with no title to copy (left as-is): {no_title}")
    print(f"  chunks {'updated' if args.apply else 'that would be updated'}: {chunk_updates}")

    if args.reindex:
        total = chunks.count_documents({})
        if args.apply:
            res = chunks.update_many({}, {"$set": {"qdrant_indexed": False}})
            print(f"  flagged {res.modified_count}/{total} chunks for re-indexing — now run: python -m src.gold.indexer")
        else:
            print(f"  would flag {total} chunks for re-indexing")

    if not args.apply:
        print("\nDry run only — re-run with --apply to write changes.")


if __name__ == "__main__":
    main()
