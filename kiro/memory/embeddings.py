# -*- coding: utf-8 -*-
"""
OmniMemory Embedding Engine.
Uses fastembed for local, fast embeddings without external API calls.
"""

import os
from typing import List, Optional
from loguru import logger

# Lazy loading to avoid slow startup
_model = None
_model_name = os.getenv("OMNIMEMORY_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")


class EmbeddingEngine:
    """Local embedding engine using fastembed."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or _model_name
        self._model = None

    def _get_model(self):
        """Lazy load the embedding model."""
        global _model
        if _model is None:
            try:
                from fastembed import TextEmbedding
                logger.info(f"[OmniMemory] Loading embedding model: {self.model_name}")
                _model = TextEmbedding(model_name=self.model_name)
                logger.info(f"[OmniMemory] Embedding model loaded successfully")
            except Exception as e:
                logger.error(f"[OmniMemory] Failed to load embedding model: {e}")
                raise
        return _model

    def embed(self, text: str) -> Optional[List[float]]:
        """Generate embedding for a single text."""
        if not text or not text.strip():
            return None
        try:
            model = self._get_model()
            # Truncate to avoid issues with very long texts
            truncated = text[:8000]
            embeddings = list(model.embed([truncated]))
            return embeddings[0].tolist()
        except Exception as e:
            logger.error(f"[OmniMemory] Embedding generation failed: {e}")
            return None

    def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []
        try:
            model = self._get_model()
            # Filter and truncate
            valid_texts = []
            valid_indices = []
            for i, text in enumerate(texts):
                if text and text.strip():
                    valid_texts.append(text[:8000])
                    valid_indices.append(i)

            if not valid_texts:
                return [None] * len(texts)

            embeddings = list(model.embed(valid_texts))

            # Map back to original indices
            results = [None] * len(texts)
            for i, emb in enumerate(embeddings):
                results[valid_indices[i]] = emb.tolist()
            return results
        except Exception as e:
            logger.error(f"[OmniMemory] Batch embedding failed: {e}")
            return [None] * len(texts)

    def similarity(self, emb1: List[float], emb2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings."""
        if not emb1 or not emb2:
            return 0.0
        try:
            import numpy as np
            a = np.array(emb1)
            b = np.array(emb2)
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        except Exception as e:
            logger.error(f"[OmniMemory] Similarity calculation failed: {e}")
            return 0.0


# Global singleton
embeddings = EmbeddingEngine()
