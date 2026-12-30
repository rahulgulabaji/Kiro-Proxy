# -*- coding: utf-8 -*-
"""
OmniMemory Database Client.
Handles all PostgreSQL operations with pgvector for semantic search.
"""

import os
import json
import asyncio
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple
from contextlib import asynccontextmanager
import asyncpg
from loguru import logger

# Configuration
PG_HOST = os.getenv("OMNIMEMORY_PG_HOST", "127.0.0.1")
PG_PORT = int(os.getenv("OMNIMEMORY_PG_PORT", "5432"))
PG_USER = os.getenv("OMNIMEMORY_PG_USER", "kiro_admin")
PG_PASSWORD = os.getenv("OMNIMEMORY_PG_PASSWORD", "MasterDbSecret2026!")
PG_DATABASE = os.getenv("OMNIMEMORY_PG_DATABASE", "omnimemory_db")


def _vec_to_str(vec: Optional[List[float]]) -> Optional[str]:
    """Convert a Python list to pgvector string format."""
    if vec is None:
        return None
    if isinstance(vec, str):
        return vec
    return '[' + ','.join(str(x) for x in vec) + ']'


class OmniMemoryDB:
    """Async PostgreSQL client for OmniMemory."""

    def __init__(self):
        self._pool: Optional[asyncpg.Pool] = None
        self._lock = asyncio.Lock()

    async def get_pool(self) -> asyncpg.Pool:
        """Get or create connection pool."""
        if self._pool is None:
            async with self._lock:
                if self._pool is None:
                    try:
                        self._pool = await asyncpg.create_pool(
                            host=PG_HOST,
                            port=PG_PORT,
                            user=PG_USER,
                            password=PG_PASSWORD,
                            database=PG_DATABASE,
                            min_size=2,
                            max_size=20,
                            command_timeout=30
                        )
                        logger.info(f"[OmniMemory] Connected to PostgreSQL at {PG_HOST}:{PG_PORT}/{PG_DATABASE}")
                    except Exception as e:
                        logger.error(f"[OmniMemory] Failed to connect to PostgreSQL: {e}")
                        raise
        return self._pool

    @asynccontextmanager
    async def connection(self):
        """Context manager for database connections."""
        pool = await self.get_pool()
        async with pool.acquire() as conn:
            yield conn

    # ==================== PROJECT OPERATIONS ====================

    async def ensure_project(self, project_name: str, root_path: Optional[str] = None) -> int:
        """Create or update a project, return project ID."""
        try:
            async with self.connection() as conn:
                result = await conn.fetchrow(
                    """
                    INSERT INTO projects (name, root_path, updated_at)
                    VALUES ($1, $2, CURRENT_TIMESTAMP)
                    ON CONFLICT (name) DO UPDATE
                    SET root_path = COALESCE($2, projects.root_path),
                        updated_at = CURRENT_TIMESTAMP
                    RETURNING id;
                    """,
                    project_name.lower(), root_path
                )
                return result['id'] if result else 0
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to ensure project '{project_name}': {e}")
            return 0

    async def get_all_projects(self) -> List[str]:
        """Get all project names."""
        try:
            async with self.connection() as conn:
                rows = await conn.fetch("SELECT name FROM projects ORDER BY updated_at DESC;")
                return [r['name'] for r in rows]
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get projects: {e}")
            return []

    async def update_project_info(
        self,
        project_name: str,
        description: Optional[str] = None,
        tech_stack: Optional[List[str]] = None,
        conventions: Optional[Dict[str, Any]] = None,
        architecture_notes: Optional[str] = None
    ):
        """Update project metadata."""
        try:
            await self.ensure_project(project_name)
            async with self.connection() as conn:
                await conn.execute(
                    """
                    UPDATE projects SET
                        description = COALESCE($2, description),
                        tech_stack = COALESCE($3, tech_stack),
                        conventions = COALESCE($4, conventions),
                        architecture_notes = COALESCE($5, architecture_notes),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE name = $1;
                    """,
                    project_name.lower(),
                    description,
                    json.dumps(tech_stack) if tech_stack else None,
                    json.dumps(conventions) if conventions else None,
                    architecture_notes
                )
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to update project info: {e}")

    async def get_project_info(self, project_name: str) -> Optional[Dict[str, Any]]:
        """Get project metadata."""
        try:
            async with self.connection() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM projects WHERE name = $1;",
                    project_name.lower()
                )
                if row:
                    return dict(row)
                return None
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get project info: {e}")
            return None

    # ==================== CONVERSATION OPERATIONS ====================

    async def store_conversation(
        self,
        project_name: str,
        conversation_id: str,
        messages: List[Dict[str, Any]],
        token_count: int = 0,
        summary: Optional[str] = None,
        summary_embedding: Optional[List[float]] = None,
        session_id: Optional[str] = None
    ) -> int:
        """Store or update a full conversation."""
        try:
            await self.ensure_project(project_name)
            async with self.connection() as conn:
                # Check if conversation exists
                existing = await conn.fetchrow(
                    "SELECT id, messages FROM conversations WHERE conversation_id = $1;",
                    conversation_id
                )

                if existing:
                    # Update existing conversation
                    result = await conn.fetchrow(
                        """
                        UPDATE conversations SET
                            messages = $2,
                            token_count = $3,
                            summary = COALESCE($4, summary),
                            summary_embedding = COALESCE($5, summary_embedding)
                        WHERE conversation_id = $1
                        RETURNING id;
                        """,
                        conversation_id,
                        json.dumps(messages),
                        token_count,
                        summary,
                        _vec_to_str(summary_embedding)
                    )
                else:
                    # Insert new conversation
                    result = await conn.fetchrow(
                        """
                        INSERT INTO conversations
                        (project_name, session_id, conversation_id, messages, token_count, summary, summary_embedding)
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        RETURNING id;
                        """,
                        project_name.lower(),
                        session_id,
                        conversation_id,
                        json.dumps(messages),
                        token_count,
                        summary,
                        _vec_to_str(summary_embedding)
                    )

                return result['id'] if result else 0
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to store conversation: {e}")
            return 0

    async def get_recent_conversations(
        self,
        project_name: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Get recent conversations for a project."""
        try:
            async with self.connection() as conn:
                rows = await conn.fetch(
                    """
                    SELECT conversation_id, messages, token_count, summary, created_at
                    FROM conversations
                    WHERE project_name = $1
                    ORDER BY created_at DESC
                    LIMIT $2;
                    """,
                    project_name.lower(), limit
                )
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get recent conversations: {e}")
            return []

    # ==================== CHAT EVENT OPERATIONS ====================

    async def record_chat_event(
        self,
        project_name: str,
        role: str,
        content: str,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_input: Optional[Dict[str, Any]] = None,
        tool_output: Optional[str] = None,
        content_embedding: Optional[List[float]] = None,
        tokens_used: int = 0
    ) -> int:
        """Record a single chat event."""
        try:
            await self.ensure_project(project_name)
            async with self.connection() as conn:
                result = await conn.fetchrow(
                    """
                    INSERT INTO chat_events
                    (project_name, session_id, conversation_id, role, content,
                     tool_name, tool_input, tool_output, content_embedding, tokens_used)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    RETURNING id;
                    """,
                    project_name.lower(),
                    session_id,
                    conversation_id,
                    role,
                    content[:50000],  # Limit content size
                    tool_name,
                    json.dumps(tool_input) if tool_input else None,
                    tool_output[:50000] if tool_output else None,
                    _vec_to_str(content_embedding),
                    tokens_used
                )
                return result['id'] if result else 0
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to record chat event: {e}")
            return 0

    async def search_chat_events_semantic(
        self,
        project_name: str,
        query_embedding: List[float],
        limit: int = 10,
        role_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Semantic search over chat events using pgvector."""
        try:
            async with self.connection() as conn:
                if role_filter:
                    rows = await conn.fetch(
                        """
                        SELECT id, role, content, tool_name, created_at,
                               1 - (content_embedding <=> $2) as similarity
                        FROM chat_events
                        WHERE project_name = $1
                          AND role = $4
                          AND content_embedding IS NOT NULL
                        ORDER BY content_embedding <=> $2
                        LIMIT $3;
                        """,
                        project_name.lower(), _vec_to_str(query_embedding), limit, role_filter
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT id, role, content, tool_name, created_at,
                               1 - (content_embedding <=> $2) as similarity
                        FROM chat_events
                        WHERE project_name = $1 AND content_embedding IS NOT NULL
                        ORDER BY content_embedding <=> $2
                        LIMIT $3;
                        """,
                        project_name.lower(), _vec_to_str(query_embedding), limit
                    )
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"[OmniMemory] Semantic search failed: {e}")
            return []

    async def get_recent_chat_events(
        self,
        project_name: str,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Get recent chat events for a project."""
        try:
            async with self.connection() as conn:
                rows = await conn.fetch(
                    """
                    SELECT id, role, content, tool_name, created_at
                    FROM chat_events
                    WHERE project_name = $1
                    ORDER BY created_at DESC
                    LIMIT $2;
                    """,
                    project_name.lower(), limit
                )
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get recent events: {e}")
            return []

    # ==================== CHECKPOINT OPERATIONS ====================

    async def save_checkpoint(
        self,
        project_name: str,
        current_status: str,
        where_we_left_off: str,
        last_file_touched: Optional[str] = None,
        next_tasks: Optional[str] = None,
        decisions_made: Optional[List[Dict[str, Any]]] = None,
        session_id: Optional[str] = None
    ) -> int:
        """Save a project checkpoint."""
        try:
            await self.ensure_project(project_name)
            async with self.connection() as conn:
                result = await conn.fetchrow(
                    """
                    INSERT INTO checkpoints
                    (project_name, session_id, current_status, where_we_left_off,
                     last_file_touched, next_tasks, decisions_made)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    RETURNING id;
                    """,
                    project_name.lower(),
                    session_id,
                    current_status,
                    where_we_left_off,
                    last_file_touched,
                    next_tasks,
                    json.dumps(decisions_made) if decisions_made else '[]'
                )
                return result['id'] if result else 0
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to save checkpoint: {e}")
            return 0

    async def get_latest_checkpoint(self, project_name: str) -> Optional[Dict[str, Any]]:
        """Get the most recent checkpoint for a project."""
        try:
            async with self.connection() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM checkpoints
                    WHERE project_name = $1
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    project_name.lower()
                )
                if row:
                    return dict(row)
                return None
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get checkpoint: {e}")
            return None

    # ==================== FACTS OPERATIONS ====================

    async def store_fact(
        self,
        project_name: str,
        category: str,
        content: str,
        content_embedding: Optional[List[float]] = None,
        importance: int = 5,
        source_conversation_id: Optional[str] = None
    ) -> int:
        """Store a project fact (decision, convention, architecture note, etc)."""
        try:
            await self.ensure_project(project_name)
            async with self.connection() as conn:
                # Check for duplicate
                existing = await conn.fetchrow(
                    """
                    SELECT id FROM facts
                    WHERE project_name = $1 AND category = $2 AND content = $3;
                    """,
                    project_name.lower(), category, content
                )
                if existing:
                    return existing['id']

                result = await conn.fetchrow(
                    """
                    INSERT INTO facts
                    (project_name, category, content, content_embedding, importance, source_conversation_id)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    RETURNING id;
                    """,
                    project_name.lower(), category, content, _vec_to_str(content_embedding), importance, source_conversation_id
                )
                return result['id'] if result else 0
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to store fact: {e}")
            return 0

    async def get_facts_by_category(
        self,
        project_name: str,
        category: Optional[str] = None,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Get facts for a project, optionally filtered by category."""
        try:
            async with self.connection() as conn:
                if category:
                    rows = await conn.fetch(
                        """
                        SELECT id, category, content, importance, created_at
                        FROM facts
                        WHERE project_name = $1 AND category = $2
                        ORDER BY importance DESC, created_at DESC
                        LIMIT $3;
                        """,
                        project_name.lower(), category, limit
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT id, category, content, importance, created_at
                        FROM facts
                        WHERE project_name = $1
                        ORDER BY importance DESC, created_at DESC
                        LIMIT $2;
                        """,
                        project_name.lower(), limit
                    )
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get facts: {e}")
            return []

    async def search_facts_semantic(
        self,
        project_name: str,
        query_embedding: List[float],
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Semantic search over facts."""
        try:
            async with self.connection() as conn:
                rows = await conn.fetch(
                    """
                    SELECT id, category, content, importance, created_at,
                           1 - (content_embedding <=> $2) as similarity
                    FROM facts
                    WHERE project_name = $1 AND content_embedding IS NOT NULL
                    ORDER BY content_embedding <=> $2
                    LIMIT $3;
                    """,
                    project_name.lower(), _vec_to_str(query_embedding), limit
                )
                return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to search facts: {e}")
            return []

    async def close(self):
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None
            logger.info("[OmniMemory] Database connection pool closed")


# Global singleton
db = OmniMemoryDB()
