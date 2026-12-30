# -*- coding: utf-8 -*-
"""
OmniMemory Vector Engine using Qdrant (compatible with qdrant-client 1.19+).
Dedicated collection for semantic recall of project chats, tool outputs, and decisions.
"""

import os
import uuid
from typing import List, Dict, Any, Optional
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from fastembed import TextEmbedding

QDRANT_HOST = os.getenv("QDRANT_HOST", "127.0.0.1")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "MasterQdrantSecret2026!")
COLLECTION_NAME = "omnimemory_events"

class VectorMemoryEngine:
    def __init__(self):
        self.client = QdrantClient(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
            api_key=QDRANT_API_KEY,
            https=False,
            timeout=10.0
        )
        self.model = None
        self._init_collection()

    def _get_model(self):
        if self.model is None:
            self.model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        return self.model

    def _init_collection(self):
        try:
            collections = self.client.get_collections().collections
            exists = any(c.name == COLLECTION_NAME for c in collections)
            if not exists:
                self.client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=qmodels.VectorParams(
                        size=384,
                        distance=qmodels.Distance.COSINE
                    )
                )
                logger.info(f"[OmniMemory] Created Qdrant collection '{COLLECTION_NAME}'")
            else:
                logger.info(f"[OmniMemory] Qdrant collection '{COLLECTION_NAME}' ready")
        except Exception as e:
            logger.error(f"[OmniMemory] Error initializing Qdrant collection: {e}")

    def upsert_event(self, event_id: str, project_name: str, text: str, payload: Dict[str, Any]):
        try:
            if not text or not text.strip():
                return
            model = self._get_model()
            embeddings = list(model.embed([text[:1000]]))
            vector = embeddings[0].tolist()

            metadata = {
                "project_name": project_name,
                "text": text[:1500],
                **payload
            }

            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{project_name}:{event_id}"))

            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=[
                    qmodels.PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=metadata
                    )
                ]
            )
        except Exception as e:
            logger.error(f"[OmniMemory] Vector upsert failed: {e}")

    def search(self, project_name: str, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        try:
            model = self._get_model()
            embeddings = list(model.embed([query]))
            query_vector = embeddings[0].tolist()

            search_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="project_name",
                        match=qmodels.MatchValue(value=project_name)
                    )
                ]
            )

            # query_points in qdrant-client 1.19+
            res = self.client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                query_filter=search_filter,
                limit=limit
            )

            return [
                {
                    "score": hit.score,
                    "text": hit.payload.get("text", ""),
                    "role": hit.payload.get("role", ""),
                    "tool": hit.payload.get("tool_name", ""),
                    "timestamp": hit.payload.get("timestamp", "")
                }
                for hit in res.points
            ]
        except Exception as e:
            logger.error(f"[OmniMemory] Vector search failed: {e}")
            return []

vector_engine = VectorMemoryEngine()
