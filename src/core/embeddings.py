import logging
import torch
from sentence_transformers import SentenceTransformer
from src.core.config_loader import CONFIG

class EmbeddingClient:
    """Singleton embedding client with improved error handling"""
    
    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingClient, cls).__new__(cls)
            cls._instance._initialize_model()
        return cls._instance

    def _initialize_model(self):
        """Initialize the embedding model"""
        model_name = CONFIG.get("embeddings", "model_name", fallback="BAAI/bge-m3")
        device = CONFIG.get("embeddings", "device", fallback="cpu")
        
        logging.info(f"🧠 Loading Embedding Model: {model_name} on {device}...")
        try:
            self._model = SentenceTransformer(model_name, device=device)
            self.model_name = model_name  # exposed for cache-versioning (image_processor.py)
            
            # Test the model with a sample embedding
            test_embedding = self._model.encode("test", normalize_embeddings=True)
            self.vector_dim = len(test_embedding)
            
            logging.info(f"✅ Embedding Model Loaded Successfully (Dimension: {self.vector_dim})")
        except Exception as e:
            logging.error(f"❌ Failed to load embedding model: {e}")
            raise e

    def get_embedding(self, text: str) -> list[float] | None:
        """
        Generates a single vector (Dense).
        Returns None if embedding fails or text is invalid.
        """
        # Validate input
        if not text or not isinstance(text, str):
            logging.warning("⚠️ Invalid text input for embedding")
            return None
            
        if len(text.strip()) < 10:
            logging.warning("⚠️ Text too short for meaningful embedding")
            return None
        
        try:
            # BGE-M3 handles raw text well, but for older models we'd add prefixes
            embedding = self._model.encode(text, normalize_embeddings=True)
            
            # Validate output
            if embedding is None or len(embedding) == 0:
                logging.error("⚠️ Embedding generation returned empty result")
                return None
                
            return embedding.tolist()
            
        except Exception as e:
            logging.error(f"⚠️ Embedding failed for text (length {len(text)}): {e}")
            return None

    def get_batch_embeddings(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
        """
        Optimized for processing lists of chunks.
        Filters out invalid texts and returns embeddings in order.
        Invalid texts will have None in their position.
        """
        if not texts:
            return []
        
        # Filter and track valid indices
        valid_texts = []
        valid_indices = []
        
        for i, text in enumerate(texts):
            if text and isinstance(text, str) and len(text.strip()) >= 10:
                valid_texts.append(text)
                valid_indices.append(i)
            else:
                logging.warning(f"⚠️ Skipping invalid text at index {i}")
        
        if not valid_texts:
            logging.warning("⚠️ No valid texts in batch")
            return [None] * len(texts)
        
        try:
            # Generate embeddings for valid texts
            embeddings = self._model.encode(
                valid_texts, 
                normalize_embeddings=True,
                show_progress_bar=show_progress
            )
            
            # Reconstruct full list with None for invalid positions
            result = [None] * len(texts)
            for i, embedding in zip(valid_indices, embeddings):
                result[i] = embedding.tolist()
            
            return result
            
        except Exception as e:
            logging.error(f"⚠️ Batch embedding failed: {e}")
            return [None] * len(texts)
    
    def get_vector_dimension(self) -> int:
        """Returns the dimension of the embedding vectors"""
        return self.vector_dim

# Global singleton instance
EMBEDDING_CORE = EmbeddingClient()