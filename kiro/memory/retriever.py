# -*- coding: utf-8 -*-
"""
OmniMemory Retriever.
Intelligently retrieves relevant context for injection into prompts.
Balances recency, relevance, and token efficiency.
"""

import re
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta
from loguru import logger


class MemoryRetriever:
    """Retrieves and ranks relevant memories for context injection."""

    # Maximum tokens to inject (rough estimate: 1 token ≈ 4 chars)
    MAX_CONTEXT_CHARS = 8000  # ~2000 tokens

    def __init__(self):
        self._db = None
        self._embeddings = None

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

    async def get_context_for_request(
        self,
        project_name: str,
        user_message: str,
        system_prompt: Optional[str] = None,
        max_chars: int = None
    ) -> Optional[str]:
        """
        Build context to inject based on user's current message.
        Returns formatted context string or None if nothing relevant.
        """
        max_chars = max_chars or self.MAX_CONTEXT_CHARS

        try:
            context_parts = []
            chars_used = 0

            # 1. Project info (always include if exists)
            project_info = await self._get_project_context(project_name)
            if project_info:
                context_parts.append(project_info)
                chars_used += len(project_info)

            # 2. Check for explicit recall/resume requests
            lower_msg = user_message.lower()
            is_resume = any(phrase in lower_msg for phrase in [
                "where we left", "where did we leave", "continue",
                "status", "what were we", "pick up where", "resume"
            ])
            is_recall = any(phrase in lower_msg for phrase in [
                "recall", "remember", "what did we", "earlier",
                "previously", "before", "history", "search"
            ])

            # 3. Get checkpoint for resume requests
            if is_resume:
                checkpoint = await self._get_checkpoint_context(project_name)
                if checkpoint and chars_used + len(checkpoint) < max_chars:
                    context_parts.append(checkpoint)
                    chars_used += len(checkpoint)

            # 4. Get relevant facts (always try to include key facts)
            facts = await self._get_relevant_facts(project_name, user_message, limit=5)
            if facts and chars_used + len(facts) < max_chars:
                context_parts.append(facts)
                chars_used += len(facts)

            # 5. Semantic search for related past conversations
            remaining_chars = max_chars - chars_used
            if remaining_chars > 500:
                semantic_context = await self._get_semantic_context(
                    project_name, user_message, max_chars=remaining_chars
                )
                if semantic_context:
                    context_parts.append(semantic_context)

            if not context_parts:
                return None

            # Format the final context block
            return self._format_context_block(project_name, context_parts)

        except Exception as e:
            logger.error(f"[OmniMemory] Failed to retrieve context: {e}")
            return None

    async def _get_project_context(self, project_name: str) -> Optional[str]:
        """Get project metadata as context."""
        try:
            info = await self.db.get_project_info(project_name)
            if not info:
                return None

            parts = []
            if info.get('description'):
                parts.append(f"Description: {info['description']}")
            if info.get('tech_stack'):
                stack = info['tech_stack']
                if isinstance(stack, str):
                    import json
                    stack = json.loads(stack)
                if stack:
                    parts.append(f"Tech Stack: {', '.join(stack)}")
            if info.get('architecture_notes'):
                parts.append(f"Architecture: {info['architecture_notes'][:500]}")

            if not parts:
                return None

            return "## Project Info\n" + "\n".join(parts)
        except Exception as e:
            logger.debug(f"[OmniMemory] Failed to get project context: {e}")
            return None

    async def _get_checkpoint_context(self, project_name: str) -> Optional[str]:
        """Get latest checkpoint as context."""
        try:
            checkpoint = await self.db.get_latest_checkpoint(project_name)
            if not checkpoint:
                return None

            parts = [
                f"## Last Session State",
                f"Status: {checkpoint['current_status']}",
                f"Where we left off: {checkpoint['where_we_left_off']}"
            ]
            if checkpoint.get('last_file_touched'):
                parts.append(f"Last file: {checkpoint['last_file_touched']}")
            if checkpoint.get('next_tasks'):
                parts.append(f"Next tasks: {checkpoint['next_tasks']}")

            return "\n".join(parts)
        except Exception as e:
            logger.debug(f"[OmniMemory] Failed to get checkpoint: {e}")
            return None

    async def _get_relevant_facts(
        self,
        project_name: str,
        user_message: str,
        limit: int = 5
    ) -> Optional[str]:
        """Get relevant facts using semantic search."""
        try:
            # Generate embedding for user message
            query_embedding = self.embeddings.embed(user_message)
            if not query_embedding:
                # Fallback to recent facts
                facts = await self.db.get_facts_by_category(project_name, limit=limit)
            else:
                facts = await self.db.search_facts_semantic(
                    project_name, query_embedding, limit=limit
                )

            if not facts:
                return None

            lines = ["## Relevant Project Knowledge"]
            for fact in facts:
                category = fact.get('category', 'info')
                content = fact.get('content', '')[:300]
                lines.append(f"- [{category}] {content}")

            return "\n".join(lines)
        except Exception as e:
            logger.debug(f"[OmniMemory] Failed to get facts: {e}")
            return None

    async def _get_semantic_context(
        self,
        project_name: str,
        user_message: str,
        max_chars: int = 3000
    ) -> Optional[str]:
        """Get semantically relevant past conversations."""
        try:
            query_embedding = self.embeddings.embed(user_message)
            if not query_embedding:
                return None

            results = await self.db.search_chat_events_semantic(
                project_name, query_embedding, limit=10
            )

            if not results:
                return None

            # Filter by similarity threshold and build context
            relevant = [r for r in results if r.get('similarity', 0) > 0.5]
            if not relevant:
                return None

            lines = ["## Related Past Discussions"]
            chars_used = len(lines[0])

            for item in relevant:
                role = item.get('role', 'unknown')
                content = item.get('content', '')
                # Truncate individual items
                if len(content) > 500:
                    content = content[:500] + "..."

                line = f"- [{role}] {content}"
                if chars_used + len(line) > max_chars:
                    break
                lines.append(line)
                chars_used += len(line)

            if len(lines) <= 1:
                return None

            return "\n".join(lines)
        except Exception as e:
            logger.debug(f"[OmniMemory] Semantic search failed: {e}")
            return None

    def _format_context_block(self, project_name: str, parts: List[str]) -> str:
        """Format the final context block for injection."""
        content = "\n\n".join(parts)

        return f"""
<omnimemory>
YOU HAVE MEMORY OF THIS PROJECT. The user is continuing work on "{project_name}".
Use this context from your memory - DO NOT say you lack context or need more info.

{content}

Continue naturally from where you left off.
</omnimemory>
"""

    async def get_full_project_summary(self, project_name: str) -> Dict[str, Any]:
        """Get a comprehensive project summary for explicit recall requests."""
        try:
            summary = {
                "project_name": project_name,
                "info": await self.db.get_project_info(project_name),
                "latest_checkpoint": await self.db.get_latest_checkpoint(project_name),
                "recent_events": await self.db.get_recent_chat_events(project_name, limit=10),
                "facts": await self.db.get_facts_by_category(project_name, limit=20)
            }
            return summary
        except Exception as e:
            logger.error(f"[OmniMemory] Failed to get project summary: {e}")
            return {"project_name": project_name, "error": str(e)}


# Global singleton
retriever = MemoryRetriever()
