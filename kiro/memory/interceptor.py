# -*- coding: utf-8 -*-
"""
OmniMemory Interceptor v4 - Jev-Powered.
Uses TypeSafe AI's Jev model for intelligent intent routing.

ROUTING LOGIC (via Jev):
- casual_chat: No DB storage, route directly to model
- resume_project: Inject context, store messages
- create_project: Create project in DB, then store
- task_work: Store under current/default project
- recall_memory: Deep search, inject context
"""

import re
import asyncio
import hashlib
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
from dataclasses import dataclass
from loguru import logger


@dataclass
class RoutingDecision:
    """Structured routing decision."""
    intent: str
    project_name: Optional[str]
    should_store: bool
    should_inject_context: bool
    is_safe: bool
    confidence: float


class MemoryInterceptor:
    """Main interceptor for memory operations with Jev routing."""

    def __init__(self):
        self._db = None
        self._embeddings = None
        self._retriever = None
        self._jev_router = None
        self._known_projects: set = set()
        self._last_project_refresh = 0
        self._project_cache_ttl = 60
        self._current_decision: Optional[RoutingDecision] = None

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

    @property
    def jev_router(self):
        if self._jev_router is None:
            try:
                from kiro.memory.jev_router import jev_router
                self._jev_router = jev_router
            except ImportError:
                logger.debug("[OmniMemory] Jev router not available, using heuristics")
        return self._jev_router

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
            # Update Jev router with known projects
            if self.jev_router:
                self.jev_router.set_known_projects(self._known_projects)
            logger.debug(f"[OmniMemory] Refreshed projects cache: {len(self._known_projects)} projects")
        except Exception as e:
            logger.debug(f"[OmniMemory] Failed to refresh projects: {e}")

    def _extract_user_text(self, messages: List[Dict[str, Any]], limit: int = 1) -> str:
        """Extract text from the LAST user message only (first line)."""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    # Take first line only - skip AI thinking text
                    first_line = content.split("\n")[0].strip()
                    return first_line if first_line else content[:200]
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text = part.get("text", "")
                            return text.split("\n")[0].strip()
        return ""

    async def route_request(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> RoutingDecision:
        """
        Route the request using Jev or fallback heuristics.
        Returns structured decision about how to handle this request.
        """
        await self._refresh_known_projects()

        user_text = self._extract_user_text(messages)
        logger.info(f"[OmniMemory] User text for routing: {user_text[:200] if user_text else 'EMPTY'}")

        if not user_text:
            return RoutingDecision(
                intent="task_work",
                project_name="default-workspace",
                should_store=True,
                should_inject_context=True,
                is_safe=True,
                confidence=0.5
            )

        # Try Jev router first
        if self.jev_router:
            try:
                decision = await self.jev_router.route(user_text)
                self._current_decision = self._convert_jev_decision(decision)
                return self._current_decision
            except Exception as e:
                logger.warning(f"[OmniMemory] Jev routing failed: {e}")

        # Fallback to heuristic routing
        decision = await self._route_heuristic(user_text)
        self._current_decision = decision
        return decision

    def _convert_jev_decision(self, jev_decision) -> RoutingDecision:
        """Convert Jev router decision to our format."""
        # Determine if we should inject context
        should_inject = jev_decision.intent in ["resume_project", "recall_memory", "task_work"]

        # Handle project creation
        project = jev_decision.project_name
        if jev_decision.intent == "create_project" and project:
            # Will be created in detect_project
            pass
        elif jev_decision.intent == "casual_chat":
            project = None  # Don't assign project for casual chat
        elif not project and jev_decision.should_store:
            project = "default-workspace"

        return RoutingDecision(
            intent=jev_decision.intent,
            project_name=project,
            should_store=jev_decision.should_store,
            should_inject_context=should_inject,
            is_safe=jev_decision.is_safe,
            confidence=jev_decision.confidence
        )

    async def _route_heuristic(self, user_text: str) -> RoutingDecision:
        """Fallback heuristic routing when Jev unavailable."""
        lower = user_text.lower().strip()

        # Casual chat detection
        casual_starters = ["hi", "hello", "hey", "how are you", "what's up", "thanks", "thank you", "bye", "ok", "okay"]
        if any(lower.startswith(p) or lower == p for p in casual_starters) and len(lower) < 50:
            logger.info("[OmniMemory] Heuristic: casual_chat detected")
            return RoutingDecision(
                intent="casual_chat",
                project_name=None,
                should_store=False,
                should_inject_context=False,
                is_safe=True,
                confidence=0.8
            )

        # Project resume patterns
        resume_patterns = [
            r'continue\s+(?:with\s+)?(?:the\s+)?([a-zA-Z0-9_-]+)',
            r'resume\s+(?:the\s+)?([a-zA-Z0-9_-]+)',
            r'back\s+to\s+([a-zA-Z0-9_-]+)',
            r'switch\s+to\s+([a-zA-Z0-9_-]+)',
            r'working\s+on\s+([a-zA-Z0-9_-]+)',
            r'load\s+([a-zA-Z0-9_-]+)',
        ]

        ignore_words = {
            "the", "a", "an", "this", "my", "our", "new", "old", "project",
            "context", "memory", "with", "from", "work", "working", "that",
            "where", "what", "how", "task", "here", "there", "brain", "data"
        }

        for pattern in resume_patterns:
            match = re.search(pattern, lower)
            if match:
                candidate = match.group(1).lower()
                if candidate not in ignore_words and candidate in self._known_projects:
                    logger.info(f"[OmniMemory] Heuristic: resume_project '{candidate}'")
                    return RoutingDecision(
                        intent="resume_project",
                        project_name=candidate,
                        should_store=True,
                        should_inject_context=True,
                        is_safe=True,
                        confidence=0.9
                    )

        # Create project patterns (explicit only)
        create_patterns = [
            r'(?:create|new|start)\s+project\s+([a-zA-Z0-9_-]+)',
            r'project\s*:\s*([a-zA-Z0-9_-]+)',
        ]
        for pattern in create_patterns:
            match = re.search(pattern, lower)
            if match:
                candidate = match.group(1).lower()
                if candidate not in ignore_words and len(candidate) >= 3:
                    logger.info(f"[OmniMemory] Heuristic: create_project '{candidate}'")
                    return RoutingDecision(
                        intent="create_project",
                        project_name=candidate,
                        should_store=True,
                        should_inject_context=False,
                        is_safe=True,
                        confidence=0.85
                    )

        # Default: task work with default project
        logger.info("[OmniMemory] Heuristic: task_work (default)")
        return RoutingDecision(
            intent="task_work",
            project_name="default-workspace",
            should_store=True,
            should_inject_context=True,
            is_safe=True,
            confidence=0.6
        )

    async def detect_project(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Detect project using routing decision.
        Creates project if needed for create_project intent.
        """
        # Get or compute routing decision
        if self._current_decision is None:
            await self.route_request(messages, system_prompt)

        decision = self._current_decision
        logger.info(f"[OmniMemory] Routing decision: intent={decision.intent}, project={decision.project_name}, store={decision.should_store}")

        # Handle based on intent
        if decision.intent == "casual_chat":
            logger.info("[OmniMemory] Casual chat - no project assigned")
            return None  # Signal to skip storage

        if decision.intent == "create_project" and decision.project_name:
            if decision.project_name not in self._known_projects:
                try:
                    await self.db.ensure_project(decision.project_name)
                    self._known_projects.add(decision.project_name)
                    logger.info(f"[OmniMemory] Created new project: {decision.project_name}")
                except Exception as e:
                    logger.warning(f"[OmniMemory] Failed to create project: {e}")
                    return "default-workspace"

        project = decision.project_name or "default-workspace"
        logger.info(f"[OmniMemory] Detected project: {project}")
        return project

    async def get_context_to_inject(
        self,
        project_name: str,
        messages: List[Dict[str, Any]],
        system_prompt: Optional[str] = None
    ) -> Optional[str]:
        """Get relevant context to inject, respecting routing decision."""
        # Check if we should inject context
        if self._current_decision and not self._current_decision.should_inject_context:
            logger.debug("[OmniMemory] Skipping context injection per routing decision")
            return None

        if not project_name or project_name == "None":
            return None

        try:
            user_text = self._extract_user_text(messages, limit=1)
            if not user_text:
                return None

            context = await self.retriever.get_context_for_request(
                project_name=project_name,
                user_message=user_text,
                system_prompt=system_prompt
            )
            return context
        except Exception as e:
            logger.warning(f"[OmniMemory] Context injection failed: {e}")
            return None

    def should_store_messages(self) -> bool:
        """Check if current request should have messages stored."""
        if self._current_decision:
            return self._current_decision.should_store
        return True  # Default to storing

    def enqueue_user_message(
        self,
        project_name: str,
        content: str,
        conversation_id: Optional[str] = None,
        session_id: Optional[str] = None
    ):
        """Enqueue user message for async storage."""
        if not self.should_store_messages():
            logger.debug("[OmniMemory] Skipping user message storage per routing decision")
            return

        if not project_name:
            return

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
        if not self.should_store_messages():
            logger.debug("[OmniMemory] Skipping assistant message storage per routing decision")
            return

        if not project_name:
            return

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

    def reset_decision(self):
        """Reset routing decision for next request."""
        self._current_decision = None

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
