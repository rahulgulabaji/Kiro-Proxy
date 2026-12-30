# -*- coding: utf-8 -*-
"""
Laya Router for OmniMemory.
Uses Convai Innovations' Laya (421M) model for local intent routing.
Open-weights alternative to TypeSafe's Jev - runs 100% locally.

Model: convai-innovations/laya-typed-decisions (421M params)
Latency: ~30-40ms GPU, <100ms CPU
License: Apache 2.0
"""

import os
import re
import asyncio
from typing import Optional, Dict, Any, List, Set
from dataclasses import dataclass
from loguru import logger

# Lazy load to avoid startup delay
_model = None
_tokenizer = None
_model_loaded = False


@dataclass
class RoutingDecision:
    """Structured routing decision from Laya."""
    intent: str  # casual_chat, resume_project, create_project, recall_memory, task_work
    project_name: Optional[str]
    should_store: bool
    is_safe: bool
    confidence: float


def _load_model():
    """Lazy-load Laya model on first use."""
    global _model, _tokenizer, _model_loaded

    if _model_loaded:
        return _model is not None

    _model_loaded = True

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_id = "convai-innovations/laya-typed-decisions"
        logger.info(f"[LayaRouter] Loading model: {model_id}")

        _tokenizer = AutoTokenizer.from_pretrained(model_id)
        _model = AutoModelForSequenceClassification.from_pretrained(model_id)

        # Move to GPU if available
        if torch.cuda.is_available():
            _model = _model.cuda()
            logger.info("[LayaRouter] Model loaded on GPU")
        else:
            logger.info("[LayaRouter] Model loaded on CPU")

        _model.eval()
        return True

    except Exception as e:
        logger.warning(f"[LayaRouter] Failed to load Laya model: {e}")
        logger.warning("[LayaRouter] Falling back to heuristic routing")
        return False


class LayaRouter:
    """
    Intelligent router using Laya 421M for intent classification.
    Falls back to heuristics if model unavailable.
    """

    # Intent labels (must match model's training)
    INTENT_LABELS = [
        "casual_chat",      # Greetings, small talk, general questions
        "resume_project",   # Continue existing project work
        "create_project",   # Create a new project
        "recall_memory",    # Remember/recall past decisions
        "task_work",        # Working on specific task
        "unsafe_prompt",    # Potential jailbreak/injection
    ]

    def __init__(self):
        self._known_projects: Set[str] = set()
        self._model_available = None  # Lazy check

    def set_known_projects(self, projects: Set[str]):
        """Update the list of known projects for routing."""
        self._known_projects = projects
        logger.debug(f"[LayaRouter] Updated known projects: {len(projects)}")

    @property
    def model_available(self) -> bool:
        """Check if Laya model is available."""
        if self._model_available is None:
            self._model_available = _load_model()
        return self._model_available

    async def route(
        self,
        user_message: str,
        conversation_context: Optional[str] = None,
        recent_messages: Optional[List[Dict]] = None
    ) -> RoutingDecision:
        """
        Determine routing decision for user message.
        Uses Laya if available, falls back to heuristics.
        """
        if not user_message or not user_message.strip():
            return RoutingDecision(
                intent="casual_chat",
                project_name=None,
                should_store=False,
                is_safe=True,
                confidence=1.0
            )

        # Try Laya model first
        if self.model_available:
            try:
                decision = await self._route_with_laya(user_message, conversation_context)
                if decision:
                    return decision
            except Exception as e:
                logger.warning(f"[LayaRouter] Laya inference failed: {e}")

        # Fallback to heuristic routing
        return self._route_heuristic(user_message)

    async def _route_with_laya(
        self,
        user_message: str,
        context: Optional[str] = None
    ) -> Optional[RoutingDecision]:
        """Route using Laya 421M model."""
        import torch

        # Build input text
        if context:
            input_text = f"Context: {context[:200]}\nUser: {user_message}"
        else:
            input_text = user_message

        # Run inference in thread pool to not block async
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, self._laya_inference, input_text)

        if result is None:
            return None

        intent, confidence, is_safe = result

        # Extract project name using patterns (Laya classifies intent, we extract entities)
        project_name = self._extract_project_name(user_message, intent)

        # Determine storage based on intent
        should_store = intent not in ["casual_chat", "unsafe_prompt"]

        logger.info(
            f"[LayaRouter] Laya decision: intent={intent}, project={project_name}, "
            f"store={should_store}, safe={is_safe}, conf={confidence:.2f}"
        )

        return RoutingDecision(
            intent=intent,
            project_name=project_name,
            should_store=should_store,
            is_safe=is_safe,
            confidence=confidence
        )

    def _laya_inference(self, input_text: str) -> Optional[tuple]:
        """Run Laya model inference (blocking, called in executor)."""
        import torch

        if _model is None or _tokenizer is None:
            return None

        try:
            # Tokenize
            inputs = _tokenizer(
                input_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )

            # Move to same device as model
            if next(_model.parameters()).is_cuda:
                inputs = {k: v.cuda() for k, v in inputs.items()}

            # Inference
            with torch.no_grad():
                outputs = _model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)

                # Get top prediction
                confidence, predicted_idx = torch.max(probs, dim=-1)
                confidence = confidence.item()
                predicted_idx = predicted_idx.item()

            # Map to intent label
            if predicted_idx < len(self.INTENT_LABELS):
                intent = self.INTENT_LABELS[predicted_idx]
            else:
                intent = "task_work"  # Default

            # Check safety (if model has safety class)
            is_safe = intent != "unsafe_prompt"
            if intent == "unsafe_prompt":
                intent = "casual_chat"  # Don't process unsafe prompts

            return (intent, confidence, is_safe)

        except Exception as e:
            logger.error(f"[LayaRouter] Inference error: {e}")
            return None

    def _extract_project_name(self, user_message: str, intent: str) -> Optional[str]:
        """Extract project name from message using patterns."""
        lower = user_message.lower()

        # Patterns for project extraction
        patterns = [
            r'continue\s+(?:with\s+)?(?:the\s+)?([a-zA-Z0-9_-]+)',
            r'resume\s+(?:the\s+)?([a-zA-Z0-9_-]+)',
            r'back\s+to\s+([a-zA-Z0-9_-]+)',
            r'switch\s+to\s+([a-zA-Z0-9_-]+)',
            r'working\s+on\s+([a-zA-Z0-9_-]+)',
            r'load\s+([a-zA-Z0-9_-]+)',
            r'project\s*:\s*([a-zA-Z0-9_-]+)',
            r'(?:create|new|start)\s+project\s+([a-zA-Z0-9_-]+)',
        ]

        ignore_words = {
            "the", "a", "an", "this", "my", "our", "new", "old", "project",
            "context", "memory", "with", "from", "work", "working", "that",
            "where", "what", "how", "task", "here", "there"
        }

        for pattern in patterns:
            match = re.search(pattern, lower)
            if match:
                candidate = match.group(1).lower()
                if candidate not in ignore_words and len(candidate) >= 3:
                    # For resume/switch, only return if project exists
                    if intent in ["resume_project", "task_work"]:
                        if candidate in self._known_projects:
                            return candidate
                    # For create, return even if new
                    elif intent == "create_project":
                        return candidate

        return None

    def _route_heuristic(self, user_message: str) -> RoutingDecision:
        """Fallback heuristic routing when Laya unavailable."""
        lower = user_message.lower().strip()

        # Casual chat detection
        casual_starters = [
            "hi", "hello", "hey", "how are you", "what's up", "thanks",
            "thank you", "bye", "goodbye", "ok", "okay", "sure", "yes", "no",
            "good morning", "good evening", "good night"
        ]

        if any(lower.startswith(p) or lower == p for p in casual_starters):
            if len(lower) < 50:
                return RoutingDecision(
                    intent="casual_chat",
                    project_name=None,
                    should_store=False,
                    is_safe=True,
                    confidence=0.8
                )

        # Project resume patterns
        resume_patterns = [
            r'continue\s+(?:with\s+)?(?:the\s+)?([a-zA-Z0-9_\s-]+?)(?:\s*$|\s+(?:project|and|but|for))',
            r'resume\s+(?:the\s+)?([a-zA-Z0-9_\s-]+?)(?:\s*$|\s+(?:project|and|but|for))',
            r'back\s+to\s+([a-zA-Z0-9_\s-]+?)(?:\s*$|\s+(?:project|and|but|for))',
            r'switch\s+to\s+([a-zA-Z0-9_\s-]+?)(?:\s*$|\s+(?:project|and|but|for))',
            r'working\s+on\s+([a-zA-Z0-9_\s-]+?)(?:\s*$|\s+(?:project|and|but|for))',
            r'load\s+([a-zA-Z0-9_\s-]+?)(?:\s*$|\s+(?:project|and|but|for))',
        ]

        ignore_words = {
            "the", "a", "an", "this", "my", "our", "new", "old", "project",
            "context", "memory", "with", "from", "work", "working", "that",
            "where", "what", "how", "task", "here", "there", "brain", "data"
        }

        for pattern in resume_patterns:
            match = re.search(pattern, lower)
            if match:
                candidate = match.group(1).lower().strip()
                # Normalize: try both original and hyphenated version
                candidate_hyphen = candidate.replace(' ', '-')
                candidate_underscore = candidate.replace(' ', '_')
                for variant in [candidate, candidate_hyphen, candidate_underscore]:
                    if variant not in ignore_words and variant in self._known_projects:
                        candidate = variant
                        break
                else:
                    continue
                if candidate in self._known_projects:
                    return RoutingDecision(
                        intent="resume_project",
                        project_name=candidate,
                        should_store=True,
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
                    return RoutingDecision(
                        intent="create_project",
                        project_name=candidate,
                        should_store=True,
                        is_safe=True,
                        confidence=0.85
                    )

        # Recall patterns
        recall_patterns = ["remember", "recall", "what did we", "earlier", "previously", "history"]
        if any(p in lower for p in recall_patterns):
            return RoutingDecision(
                intent="recall_memory",
                project_name=None,
                should_store=True,
                is_safe=True,
                confidence=0.75
            )

        # Default: task work
        return RoutingDecision(
            intent="task_work",
            project_name=None,
            should_store=True,
            is_safe=True,
            confidence=0.6
        )


# Global singleton
laya_router = LayaRouter()

# Also export as jev_router for backward compatibility
jev_router = laya_router
