# src/core/mongo_manager.py
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, BulkWriteError
from src.core.config_loader import CONFIG
from src.core.domain_profile import CURRENT_DOMAIN
import datetime
import logging
import time

class MongoManager:
    """Enhanced MongoDB manager with versioning and retry logic"""
    
    def __init__(self):
        # Load config or default to localhost
        uri = CONFIG.get("mongodb", "uri", fallback="mongodb://localhost:27017/")
        db_name = CONFIG.get("mongodb", "db_name", fallback="rag_project")
        
        # Connect with retry
        self.client = self._connect_with_retry(uri)
        self.db = self.client[db_name]
        
        # Collections — domain-prefixed so different domains (btp, medical,
        # ...) never share raw documents / chunks / caches. Previously these
        # were global names ("raw_documents", "chunks", ...), which meant
        # switching [domain] active didn't actually isolate anything at the
        # Mongo level even though Qdrant/ES collection names were already
        # domain-derived — a stray un-indexed chunk from one domain could
        # silently get pushed into another domain's Qdrant/ES store.
        domain_id = CURRENT_DOMAIN.domain_id
        self.raw_collection = self.db[f"{domain_id}_raw_documents"]
        self.chunks_collection = self.db[f"{domain_id}_chunks"]
        self.history_collection = self.db[f"{domain_id}_exam_history"]
        # Cross-document image caption cache — also domain-scoped, since a
        # cached caption is generated with THIS domain's persona/target
        # language (see CURRENT_DOMAIN.build_image_caption_system_prompt()
        # in image_processor.py). The same photo appearing in two different
        # domains' corpora must NOT reuse one domain's caption for the other.
        self.image_caption_cache_collection = self.db[f"{domain_id}_image_caption_cache"]
        # Triples the ontology gate refused (or, in audit mode, would refuse),
        # with the machine-readable reason: kept so a reviewer can see what the
        # LLM wanted to say and decide which aliases / relations the .owl needs.
        self.graph_quarantine_collection = self.db[f"{domain_id}_graph_quarantine"]
        
        # Create indexes for performance
        self._create_indexes()
    
    def _connect_with_retry(self, uri: str, max_retries: int = 3) -> MongoClient:
        """Connect to MongoDB with retry logic"""
        for attempt in range(max_retries):
            try:
                client = MongoClient(uri, serverSelectionTimeoutMS=5000)
                # Test connection
                client.admin.command('ping')
                logging.info("✅ MongoDB connected successfully")
                return client
            except ConnectionFailure as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    logging.warning(f"⚠️ MongoDB connection failed, retrying in {wait_time}s... ({attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    logging.error(f"❌ MongoDB connection failed after {max_retries} attempts")
                    raise e
    
    def _create_indexes(self):
        """Create indexes for better query performance"""
        try:
            # Raw documents indexes
            self.raw_collection.create_index("document_id", unique=True)
            self.raw_collection.create_index("source_url")
            self.raw_collection.create_index("content_hash")
            
            # Chunks indexes
            self.chunks_collection.create_index("hash")
            self.chunks_collection.create_index("doc_id")
            self.chunks_collection.create_index("graph_indexed")

            # Image caption cache — cache_key already encodes its own type
            # prefix (e.g. "sha256:<hash>" or "url:<normalized_url>"), so a
            # single unique index is sufficient.
            self.image_caption_cache_collection.create_index("cache_key", unique=True)

            self.graph_quarantine_collection.create_index("chunk_id")
            self.graph_quarantine_collection.create_index("reason")
            
            logging.info("✅ MongoDB indexes created")
        except Exception as e:
            logging.warning(f"⚠️ Could not create indexes: {e}")

    def save_raw_doc(self, metadata: dict):
        """Upsert raw document with versioning based on document_id"""
        metadata["updated_at"] = datetime.datetime.utcnow()
        
        # Check if document exists
        existing = self.raw_collection.find_one({"document_id": metadata["document_id"]})
        
        if existing:
            # Increment version if content changed
            old_hash = existing.get("content_hash")
            new_hash = metadata.get("content_hash")
            
            if old_hash != new_hash:
                metadata["version"] = existing.get("version", 1) + 1
                metadata["previous_hash"] = old_hash
                logging.info(f"📝 Updating document {metadata['document_id']} (v{metadata['version']})")
            else:
                metadata["version"] = existing.get("version", 1)
        else:
            metadata["version"] = 1
            logging.info(f"✨ Creating new document {metadata['document_id']} (v1)")
        
        self.raw_collection.update_one(
            {"document_id": metadata["document_id"]}, 
            {"$set": metadata}, 
            upsert=True
        )

    def save_chunk(self, chunk_data: dict):
        """Insert a processed text chunk"""
        chunk_data["created_at"] = datetime.datetime.utcnow()
        self.chunks_collection.insert_one(chunk_data)

    def save_chunks_batch(self, chunks: list[dict], max_retries: int = 3):
        """Insert multiple chunks with retry logic"""
        if not chunks:
            return
        
        for attempt in range(max_retries):
            try:
                result = self.chunks_collection.insert_many(chunks, ordered=False)
                logging.info(f"✅ Inserted {len(result.inserted_ids)} chunks")
                return
            except BulkWriteError as e:
                # Some documents might have been inserted despite error
                inserted = e.details.get('nInserted', 0)
                logging.warning(f"⚠️ Bulk insert partially failed: {inserted}/{len(chunks)} inserted")
                
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise e

    def log_exam(self, topic, language, score, full_result):
        """Log the generated exam for analytics"""
        self.history_collection.insert_one({
            "topic": topic,
            "language": language,
            "score_summary": score,
            "full_result": full_result,
            "timestamp": datetime.datetime.utcnow()
        })

    def get_all_chunks(self):
        """Generator to yield chunks for Indexing (Gold Layer)"""
        return self.chunks_collection.find({})
    
    def bulk_update_chunks(self, updates: list, max_retries: int = 3):
        """Perform bulk updates with retry logic"""
        if not updates:
            return
        
        for attempt in range(max_retries):
            try:
                result = self.chunks_collection.bulk_write(updates, ordered=False)
                logging.info(f"✅ Bulk updated {result.modified_count} chunks")
                return result
            except BulkWriteError as e:
                modified = e.details.get('nModified', 0)
                logging.warning(f"⚠️ Bulk update partially failed: {modified} modified")
                
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise e
    
    def get_stats(self) -> dict:
        """Get database statistics"""
        return {
            "raw_documents": self.raw_collection.count_documents({}),
            "chunks": self.chunks_collection.count_documents({}),
            "chunks_graph_indexed": self.chunks_collection.count_documents({"graph_indexed": True}),
            "exams_generated": self.history_collection.count_documents({})
        }

    def get_cached_image_caption(self, cache_key: str, version: str) -> dict | None:
        """
        Returns {'cache_key', 'cache_key_type', 'caption', 'vector', ...} if
        this exact image (by content hash for local files, or by normalized
        URL for remote ones) has already been captioned anywhere in this
        domain's corpus AND the cached entry's `version` matches the one
        passed in — see image_processor._compute_cache_version(). A
        version mismatch (including cache entries with no version field at
        all, e.g. any written before this versioning was added) is treated
        as a miss: the caption is regenerated and the cache entry is
        overwritten with the current version, rather than silently serving
        a caption produced under a domain persona/target-language or
        embedding model that's since changed.
        """
        return self.image_caption_cache_collection.find_one({"cache_key": cache_key, "version": version})

    def save_image_caption_cache(self, cache_key: str, cache_key_type: str, caption: str, vector: list[float], version: str):
        """Upsert a freshly-generated caption+vector into the cache, keyed
        by the image's identity and stamped with the version it was
        generated under (see get_cached_image_caption)."""
        self.image_caption_cache_collection.update_one(
            {"cache_key": cache_key},
            {"$set": {
                "cache_key_type": cache_key_type,
                "caption": caption,
                "vector": vector,
                "version": version,
                "updated_at": datetime.datetime.utcnow(),
            }},
            upsert=True,
        )
    
    def save_graph_quarantine(self, chunk_id, doc_id, ontology_sha256, ontology_version, entries: list[dict]):
        """Replace this chunk's quarantine records. Replacing (not appending) keeps a
        retried chunk from accumulating duplicate evidence."""
        self.graph_quarantine_collection.delete_many({"chunk_id": chunk_id})
        if not entries:
            return
        now = datetime.datetime.utcnow()
        docs = [
            {**e, "chunk_id": chunk_id, "doc_id": doc_id, "ontology_sha256": ontology_sha256,
             "ontology_version": ontology_version, "created_at": now}
            for e in entries
        ]
        self.graph_quarantine_collection.insert_many(docs, ordered=False)

    def get_graph_quarantine_summary(self, top: int = 12) -> dict:
        """Counts for the gate's audit report: why triples were refused, and which
        words / type combinations the LLM keeps producing that the ontology lacks."""
        col = self.graph_quarantine_collection

        def top_groups(match, group_id, label):
            rows = col.aggregate([
                {"$match": match},
                {"$group": {"_id": group_id, "n": {"$sum": 1}}},
                {"$sort": {"n": -1}},
                {"$limit": top},
            ])
            return [(label(r["_id"]), r["n"]) for r in rows]

        # "direction_repaired" records are ACCEPTED triples kept for auditing, not rejections.
        rejected = {"reason": {"$ne": "direction_repaired"}}
        by_reason = [(r["_id"], r["n"]) for r in col.aggregate([
            {"$match": rejected}, {"$group": {"_id": "$reason", "n": {"$sum": 1}}}, {"$sort": {"n": -1}},
        ])]
        return {
            "total": col.count_documents(rejected),
            "written": col.count_documents({"written": True, **rejected}),
            "repaired": col.count_documents({"reason": "direction_repaired"}),
            "by_reason": by_reason,
            "unknown_relations": top_groups({"reason": "unknown_relation"}, "$relation_raw", repr),
            "type_violations": top_groups(
                {"reason": "type_violation"},
                {"h": "$head_type", "r": "$relation_raw", "t": "$tail_type"},
                lambda g: f"{g['h']} -[{g['r']}]-> {g['t']}"),
            "unknown_types": top_groups(
                {"reason": {"$in": ["unknown_head_type", "unknown_tail_type"]}},
                {"$cond": [{"$eq": ["$reason", "unknown_head_type"]}, "$head_type_raw", "$tail_type_raw"]},
                repr),
            "type_conflicts": top_groups({"reason": "type_conflict"}, "$detail", str),
        }

    def clear_graph_quarantine(self) -> int:
        return self.graph_quarantine_collection.delete_many({}).deleted_count

    def close(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            logging.info("🔌 MongoDB connection closed")

# Global singleton instance
MONGO_CORE = MongoManager()