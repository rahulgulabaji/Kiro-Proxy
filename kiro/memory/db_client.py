# -*- coding: utf-8 -*-
"""
OmniMemory State Storage & PostgreSQL Client.
Handles isolated projects, checkpoints, sessions, and step-by-step logs.
"""

import os
import json
import asyncpg
from datetime import datetime
from typing import Optional, Dict, Any, List
from loguru import logger

PG_HOST = os.getenv("PG_HOST", "127.0.0.1")
PG_PORT = int(os.getenv("PG_PORT", "5432"))
PG_USER = os.getenv("PG_USER", "kiro_admin")
PG_PASSWORD = os.getenv("PG_PASSWORD", "MasterDbSecret2026!")
PG_DATABASE = os.getenv("PG_DATABASE", "omnimemory_db")

class OmniMemoryDB:
    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None

    async def get_pool(self) -> asyncpg.Pool:
        if self.pool is None:
            self.pool = await asyncpg.create_pool(
                host=PG_HOST,
                port=PG_PORT,
                user=PG_USER,
                password=PG_PASSWORD,
                database=PG_DATABASE,
                min_size=2,
                max_size=10
            )
        return self.pool

    async def ensure_project(self, project_name: str, root_path: Optional[str] = None):
        try:
            pool = await self.get_pool()
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO projects (name, root_path, updated_at)
                    VALUES ($1, $2, CURRENT_TIMESTAMP)
                    ON CONFLICT (name) DO UPDATE 
                    SET root_path = COALESCE($2, projects.root_path),
                        updated_at = CURRENT_TIMESTAMP;
                    """,
                    project_name, root_path
                )
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to ensure project '{project_name}': {e}")

    async def save_checkpoint(
        self,
        project_name: str,
        current_status: str,
        where_we_left_off: str,
        last_file_touched: Optional[str] = None,
        next_tasks: Optional[str] = None,
        session_id: Optional[str] = None
    ):
        try:
            await self.ensure_project(project_name)
            pool = await self.get_pool()
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO checkpoints (project_name, session_id, current_status, where_we_left_off, last_file_touched, next_tasks)
                    VALUES ($1, $2, $3, $4, $5, $6);
                    """,
                    project_name, session_id, current_status, where_we_left_off, last_file_touched, next_tasks
                )
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to save checkpoint: {e}")

    async def get_latest_checkpoint(self, project_name: str) -> Optional[Dict[str, Any]]:
        try:
            pool = await self.get_pool()
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT project_name, current_status, where_we_left_off, last_file_touched, next_tasks, created_at
                    FROM checkpoints
                    WHERE project_name = $1
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    project_name
                )
                if row:
                    return dict(row)
                return None
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get latest checkpoint: {e}")
            return None

    async def record_chat_event(
        self,
        project_name: str,
        role: str,
        content: str,
        session_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_input: Optional[Dict[str, Any]] = None,
        tool_output: Optional[str] = None
    ) -> Optional[int]:
        try:
            await self.ensure_project(project_name)
            pool = await self.get_pool()
            input_json = json.dumps(tool_input) if tool_input else None
            async with pool.acquire() as conn:
                event_id = await conn.fetchval(
                    """
                    INSERT INTO chat_events (project_name, session_id, role, content, tool_name, tool_input, tool_output)
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7)
                    RETURNING id;
                    """,
                    project_name, session_id, role, content, tool_name, input_json, tool_output
                )
                return event_id
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to record chat event: {e}")
            return None

db_client = OmniMemoryDB()
