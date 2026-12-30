# -*- coding: utf-8 -*-
"""
OmniMemory - Intelligent Persistent Memory System for AI Conversations.

Provides:
- Full conversation capture (user + assistant)
- Per-project isolation
- Semantic search via pgvector
- Token-efficient context injection
- Automatic fact extraction
"""

from kiro.memory.db import OmniMemoryDB, db
from kiro.memory.embeddings import EmbeddingEngine, embeddings
from kiro.memory.retriever import MemoryRetriever, retriever
from kiro.memory.interceptor import MemoryInterceptor, interceptor

__all__ = [
    'OmniMemoryDB', 'db',
    'EmbeddingEngine', 'embeddings',
    'MemoryRetriever', 'retriever',
    'MemoryInterceptor', 'interceptor'
]
