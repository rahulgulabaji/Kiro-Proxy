# -*- coding: utf-8 -*-
"""
OmniMemory Interceptor.
Hooks into the proxy request/response flow to:
1. Detect which project a request belongs to (user-specified)
2. Inject relevant context into requests
3. Capture full conversations (user + assistant) for storage
4. Extract and store important facts asynchronously

PROJECT DETECTION:
- User explicitly names a project: "project: myapp", "for myapp", "connect to myapp"
- If project exists → use it
- If project doesn't exist → CREATE it, then use it
- No project named → default-workspace
"""

import re
import asyncio
import hashlib
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from loguru import logger


class MemoryInterceptor:
    """Main interceptor for memory operations."""

    def __init__(self):
        self._db = None
        self._embeddings = None
        self._retriever = None
        self._known_projects: set = set()
        self._last_project_refresh = 0
        self._project_cache_ttl = 60

    @property
    def db(self):
        if self._db is None:
            from kiro.memory.db import db
            self._db = db
        return self._db

    @property
    def embeddings(self):
        if self._embeddings is None:
            from kiro.memory.embeddings import embeddings
            self._embeddings = embeddings
        return self._embeddings

    @property
    def retriever(self):
        if self._retriever is None:
            from kiro.memory.retriever import retriever
            self._retriever = retriever
        return self._retriever

    async def _refresh_known_projects(self):
        """Refresh the cache of known project names from DB."""
        import time
        now = time.time()
        if now - self._last_project_refresh < self._project_cache_ttl:
            return
        try:
            projects = await self.db.get_all_projects()
            self._known_projects = set(p.lower() for p in projects)
            self._last_project_refresh = now
            logger.debug(f"[OmniMemory] Refreshed projects cache: {len(self._known_projects)} projects")
        except Exception as e:
            logger.debug(f"[OmniMemory] Failed to refresh projects: {e}")

    async def detect_project(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Detect which project this conversation belongs to.

        User explicitly names a project via patterns like:
        - "project: myapp"
        - "for the myapp project"
        - "connect to myapp"
        - "switch to myapp"
        - "use myapp project"
        - "working on myapp"

        If project exists in DB → use it
        If project doesn't exist → CREATE it in DB, then use it
        If no project named → default-workspace
        """
        await self._refresh_known_projects()
        logger.info(f"[OmniMemory] Known projects: {self._known_projects}")

        # Build text from USER messages only (ignore system prompt noise)
        user_text = ""
        for msg in messages[-6:]:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    user_text += content + "\n"
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and "text" in part:
                            user_text += part["text"] + "\n"

        logger.info(f"[OmniMemory] User text for detection: {user_text[:200] if user_text else 'EMPTY'}")

        # Patterns to extract user-specified project name
        explicit_patterns = [
            r'project[:\s]+([a-zA-Z0-9_-]+)',
            r'for\s+(?:the\s+)?([a-zA-Z0-9_-]+)\s+project',
            r'connect\s+(?:to\s+)?([a-zA-Z0-9_-]+)',
            r'switch\s+(?:to\s+)?([a-zA-Z0-9_-]+)',
            r'continue\s+(?:with\s+)?(?:the\s+)?([a-zA-Z0-9_-]+)',
            r'resume\s+(?:the\s+)?([a-zA-Z0-9_-]+)',
            r'use\s+(?:the\s+)?([a-zA-Z0-9_-]+)\s+(?:project|context|memory)',
            r'working\s+on\s+([a-zA-Z0-9_-]+)',
            r'(?:in|on)\s+(?:the\s+)?([a-zA-Z0-9_-]+)\s+project',
            r'remember\s+(?:this\s+)?(?:for|as)\s+([a-zA-Z0-9_-]+)',
            r'save\s+(?:to|for)\s+([a-zA-Z0-9_-]+)',
            r'back\s+to\s+([a-zA-Z0-9_-]+)',
            r'load\s+([a-zA-Z0-9_-]+)',
        ]

        # Common words to ignore (not project names)
        ignore_words = {
            "the", "a", "an", "this", "my", "our", "new", "old",
            "project", "context", "memory", "default", "workspace",
            "current", "next", "last", "first", "that", "what",
            "with", "from", "into", "onto", "about", "over", "under",
            "work", "working", "task", "tasks", "file", "files", "code",
            "here", "there", "where", "when", "how", "why", "who",
            "some", "any", "all", "none", "other", "another",
            "brain", "data", "model", "app", "api", "web", "test",
        }

        # First pass: ONLY match existing projects (no auto-create)
        for pattern in explicit_patterns:
            matches = re.findall(pattern, user_text, re.IGNORECASE)
            for match in matches:
                candidate = match.lower().strip()
                if candidate in ignore_words:
                    continue
                if len(candidate) < 3 or len(candidate) > 50:
                    continue
                # ONLY use if project already exists
                if candidate in self._known_projects:
                    logger.info(f"[OmniMemory] Using existing project: {candidate}")
                    return candidate

        # Check for explicit CREATE patterns only
        create_patterns = [
            r'(?:create|new|start)\s+project\s+([a-zA-Z0-9_-]+)',
            r'project\s*:\s*([a-zA-Z0-9_-]+)',  # "project: myapp" is explicit
        ]
        for pattern in create_patterns:
            matches = re.findall(pattern, user_text, re.IGNORECASE)
            for match in matches:
                candidate = match.lower().strip()
                if candidate in ignore_words:
                    continue
                if len(candidate) < 3 or len(candidate) > 50:
                    continue
                if candidate not in self._known_projects:
                    logger.info(f"[OmniMemory] Creating new project: {candidate}")
                    try:
                        await self.db.ensure_project(candidate)
                        self._known_projects.add(candidate)
                        logger.info(f"[OmniMemory] New project '{candidate}' registered in DB")
                    except Exception as e:
                        logger.warning(f"[OmniMemory] Failed to create project '{candidate}': {e}")
                        continue
                return candidate

        # No project specified - use default
        return "default-workspace"

    async def get_context_to_inject(
        self,
        project_name: str,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> Optional[str]:
        """Get relevant context to inject into the request."""
        try:
            last_user_text = ""
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        last_user_text = content
                    elif isinstance(content, list):
                        parts = []
                        for part in content:
                            if isinstance(part, dict) and "text" in part:
                                parts.append(part["text"])
                        last_user_text = " ".join(parts)
                    break

            if not last_user_text:
                return None

            context = await self.retriever.get_context_for_request(
                project_name=project_name,
                user_message=last_user_text,
                system_prompt=system_prompt
            )
            return context
        except Exception as e:
            logger.warning(f"[OmniMemory] Context injection failed: {e}")
            return None

    def enqueue_user_message(
        self,
        project_name: str,
        content: str,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None
    ):
        """Enqueue user message for async storage."""
        asyncio.create_task(
            self._store_message(
                project_name=project_name,
                role="user",
                content=content,
                conversation_id=conversation_id,
                session_id=session_id
            )
        )

    def enqueue_assistant_message(
        self,
        project_name: str,
        content: str,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None
    ):
        """Enqueue assistant message for async storage."""
        asyncio.create_task(
            self._store_message(
                project_name=project_name,
                role="assistant",
                content=content,
                conversation_id=conversation_id,
                session_id=session_id,
                tool_calls=tool_calls
            )
        )

    async def _store_message(
        self,
        project_name: str,
        role: str,
        content: str,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None
    ):
        """Store a message with embedding."""
        try:
            if not content or not content.strip():
                return
            embedding = self.embeddings.embed(content)
            event_id = await self.db.record_chat_event(
                project_name=project_name,
                role=role,
                content=content,
                conversation_id=conversation_id,
                session_id=session_id,
                content_embedding=embedding
            )
            if event_id:
                logger.info(f"[OmniMemory] Stored {role} message #{event_id} for project '{project_name}'")
                if role == "assistant" and len(content) > 100:
                    asyncio.create_task(
                        self._extract_and_store_facts(
                            project_name=project_name,
                            content=content,
                            conversation_id=conversation_id
                        )
                    )
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to store message: {e}")

    async def _extract_and_store_facts(
        self,
        project_name: str,
        content: str,
        conversation_id: Optional[str] = None
    ):
        """Extract important facts from assistant responses."""
        try:
            fact_patterns = [
                (r"(?:we(?:'ll| will)|I(?:'ll| will)|let's|going to)\s+(?:use|implement|create|build|add)\s+([^.!?\n]{10,100})", "decision"),
                (r"(?:decided|chosen|selected|picked)\s+(?:to\s+)?([^.!?\n]{10,100})", "decision"),
                (r"(?:created|modified|updated|added|edited)\s+(?:the\s+)?(?:file\s+)?[`'\"]?([^`'\":\s]+\.[a-z]+)[`'\"]?", "file_change"),
                (r"(?:important|note|remember|keep in mind)[:\s]+([^.!?\n]{10,150})", "note"),
            ]
            facts_found = []
            for pattern, category in fact_patterns:
                matches = re.findall(pattern, content, re.IGNORECASE)
                for match in matches[:3]:
                    if isinstance(match, str) and len(match.strip()) > 10:
                        facts_found.append((category, match.strip()))

            seen = set()
            for category, fact_content in facts_found:
                fact_key = f"{category}:{fact_content[:50]}"
                if fact_key in seen:
                    continue
                seen.add(fact_key)
                embedding = self.embeddings.embed(fact_content)
                await self.db.store_fact(
                    project_name=project_name,
                    category=category,
                    content=fact_content,
                    content_embedding=embedding,
                    importance=5,
                    source_conversation_id=conversation_id
                )
            if facts_found:
                logger.debug(f"[OmniMemory] Extracted {len(facts_found)} facts for project '{project_name}'")
        except Exception as e:
            logger.debug(f"[OmniMemory] Fact extraction failed: {e}")

    def generate_conversation_id(self, messages: List[Dict[str, Any]]) -> str:
        """Generate a unique conversation ID."""
        first_user = ""
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    first_user = content[:100]
                break
        timestamp = datetime.utcnow().strftime("%Y%m%d%H%M")
        hash_input = f"{first_user}{timestamp}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:16]


interceptor = MemoryInterceptor()
