"""
RESEARCH MODULE: Direct multimodal (image/text) embeddings via CLIP.

Provides a second, independent embedding space alongside the existing
text-only BGE-M3 space (see src/core/embeddings.py). Where the production
pipeline captions an image with a VLM and then embeds that caption as
plain text ("caption-then-embed"), this module embeds the image itself
directly into a joint image-text space, so a text query can be compared
against an image without any captioning step in between.

This is intentionally a SEPARATE client, not a replacement for
EMBEDDING_CORE — the two live in different vector spaces (different
dimensionality, different geometry) and are not interchangeable. The
comparison between the two approaches is the point of this research
module (see src/research/).

IMPORTANT — two separate models, not one:
The original OpenAI CLIP ("clip-ViT-B-32") has an ENGLISH-ONLY text
encoder. Since this project's corpus and queries are multilingual
(French in particular), using the original CLIP text tower directly
produces near-meaningless text embeddings for non-English queries —
observed empirically as uniformly low, non-discriminating similarity
scores and the same generic images recurring across unrelated queries.

The fix is NOT to change the image encoder (it only ever sees pixels,
so language never mattered for it) — it's to swap the TEXT encoder for
"sentence-transformers/clip-ViT-B-32-multilingual-v1", a multilingual
DistilBERT model distilled to align with the SAME, UNCHANGED CLIP image
encoder, supporting 50+ languages, and projected to the same 512-dim
output space. Because the image encoder is untouched, any images
already embedded with the original clip-ViT-B-32 image tower remain
valid and do NOT need to be re-embedded — only text queries need to go
through the new text model.
"""

import logging
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image
from sentence_transformers import SentenceTransformer

from src.core.config_loader import CONFIG


class MultimodalEmbeddingClient:
    """Singleton CLIP client — separate image and text encoders, sharing one joint space."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MultimodalEmbeddingClient, cls).__new__(cls)
            cls._instance._initialize_models()
        return cls._instance

    def _initialize_models(self):
        image_model_name = CONFIG.get("multimodal", "clip_image_model_name", fallback="clip-ViT-B-32")
        text_model_name = CONFIG.get(
            "multimodal", "clip_text_model_name",
            fallback="sentence-transformers/clip-ViT-B-32-multilingual-v1",
        )

        logging.info(f"🖼️  Loading CLIP image encoder: {image_model_name} (CPU)...")
        self._image_model = SentenceTransformer(image_model_name, device="cpu")
        self.image_model_name = image_model_name

        logging.info(f"📝 Loading CLIP-aligned multilingual text encoder: {text_model_name} (CPU)...")
        self._text_model = SentenceTransformer(text_model_name, device="cpu")
        self.text_model_name = text_model_name

        image_dim = len(self._image_model.encode(Image.new("RGB", (32, 32)), convert_to_numpy=True))
        text_dim = len(self._text_model.encode("test", convert_to_numpy=True))
        if image_dim != text_dim:
            raise ValueError(
                f"CLIP image encoder ({image_model_name}, dim={image_dim}) and text encoder "
                f"({text_model_name}, dim={text_dim}) are not dimensionally compatible — "
                f"they must share the same output space. Check your [multimodal] config."
            )
        self.vector_dim = image_dim
        logging.info(f"✅ CLIP encoders loaded (shared dimension: {self.vector_dim})")

    def get_text_embedding(self, text: str) -> list[float] | None:
        """Embeds a text query (any of 50+ supported languages) into the joint CLIP space."""
        if not text or not isinstance(text, str) or not text.strip():
            return None
        try:
            vec = self._text_model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
            return vec.tolist()
        except Exception as e:
            logging.error(f"⚠️ CLIP text embedding failed: {e}")
            return None

    def get_image_embedding(self, source_type: str, ref: str) -> list[float] | None:
        """
        Embeds an image directly (no captioning step).

        source_type: "file" (local path, as stored in image chunk entries
            by ai_scraper.py / image_processor.py) or "url" (remote image).
        ref: the local path or the URL itself.
        """
        try:
            if source_type == "file":
                path = Path(ref)
                if not path.exists():
                    logging.warning(f"⚠️ CLIP: image file missing on disk: {ref}")
                    return None
                img = Image.open(path).convert("RGB")
            elif source_type == "url":
                headers = {"User-Agent": "Mozilla/5.0"}
                resp = requests.get(ref, headers=headers, timeout=15)
                resp.raise_for_status()
                img = Image.open(BytesIO(resp.content)).convert("RGB")
            else:
                logging.warning(f"⚠️ CLIP: unknown source_type '{source_type}' for {ref}")
                return None

            vec = self._image_model.encode(img, convert_to_numpy=True, normalize_embeddings=True)
            return vec.tolist()
        except Exception as e:
            logging.warning(f"⚠️ CLIP image embedding failed for {ref}: {e}")
            return None

    def get_vector_dimension(self) -> int:
        return self.vector_dim


# Global singleton — mirrors EMBEDDING_CORE's pattern in embeddings.py
MULTIMODAL_CORE = MultimodalEmbeddingClient()