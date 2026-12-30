# -*- coding: utf-8 -*-
"""
OmniMemory REST API Routes.
Provides endpoints for memory management, checkpointing, and recall.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Query
from loguru import logger

router = APIRouter(prefix="/v1/memory", tags=["OmniMemory"])


# ==================== REQUEST/RESPONSE MODELS ====================

class ProjectInfoRequest(BaseModel):
    project_name: str
    description: Optional[str] = None
    tech_stack: Optional[List[str]] = None
    conventions: Optional[Dict[str, Any]] = None
    architecture_notes: Optional[str] = None


class CheckpointRequest(BaseModel):
    project_name: str
    current_status: str
    where_we_left_off: str
    last_file_touched: Optional[str] = None
    next_tasks: Optional[str] = None
    session_id: Optional[str] = None


class FactRequest(BaseModel):
    project_name: str
    category: str = Field(..., description="Category: decision, tech_choice, convention, architecture, note")
    content: str
    importance: int = Field(default=5, ge=1, le=10)


class RecallRequest(BaseModel):
    project_name: str
    query: str
    limit: int = Field(default=10, ge=1, le=50)


class ChatEventRequest(BaseModel):
    project_name: str
    role: str = Field(..., description="user or assistant")
    content: str
    conversation_id: Optional[str] = None
    session_id: Optional[str] = None


# ==================== HEALTH & STATUS ====================

@router.get("/health")
async def health_check():
    """Check OmniMemory system health."""
    from kiro.memory.db import db
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return {"status": "healthy", "database": "connected"}
    except Exception as e:
        logger.error(f"[OmniMemory] Health check failed: {e}")
        return {"status": "unhealthy", "database": "disconnected", "error": str(e)}


@router.get("/projects")
async def list_projects():
    """List all known projects."""
    from kiro.memory.db import db
    try:
        projects = await db.get_all_projects()
        return {"projects": projects, "count": len(projects)}
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to list projects: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== PROJECT MANAGEMENT ====================

@router.get("/project/{project_name}")
async def get_project(project_name: str):
    """Get project information and summary."""
    from kiro.memory.db import db
    from kiro.memory.retriever import retriever

    try:
        info = await db.get_project_info(project_name)
        if not info:
            return {
                "status": "not_found",
                "project": project_name,
                "message": "Project not found. It will be created automatically when conversations are recorded."
            }

        checkpoint = await db.get_latest_checkpoint(project_name)
        facts_count = len(await db.get_facts_by_category(project_name, limit=100))
        events_count = len(await db.get_recent_chat_events(project_name, limit=100))

        return {
            "status": "found",
            "project": project_name,
            "info": info,
            "latest_checkpoint": checkpoint,
            "stats": {
                "facts_count": facts_count,
                "events_count": events_count
            }
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to get project: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/project")
async def update_project(req: ProjectInfoRequest):
    """Create or update project information."""
    from kiro.memory.db import db

    try:
        await db.ensure_project(req.project_name)
        await db.update_project_info(
            project_name=req.project_name,
            description=req.description,
            tech_stack=req.tech_stack,
            conventions=req.conventions,
            architecture_notes=req.architecture_notes
        )
        return {"status": "success", "message": f"Project '{req.project_name}' updated"}
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to update project: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== CHECKPOINTS ====================

@router.get("/checkpoint/{project_name}")
async def get_checkpoint(project_name: str):
    """Get the latest checkpoint for a project."""
    from kiro.memory.db import db

    try:
        checkpoint = await db.get_latest_checkpoint(project_name)
        if not checkpoint:
            return {
                "status": "not_found",
                "project": project_name,
                "message": "No checkpoint recorded for this project."
            }
        return {
            "status": "found",
            "project": project_name,
            "checkpoint": checkpoint
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to get checkpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/checkpoint")
async def create_checkpoint(req: CheckpointRequest):
    """Save a project checkpoint."""
    from kiro.memory.db import db

    try:
        checkpoint_id = await db.save_checkpoint(
            project_name=req.project_name,
            current_status=req.current_status,
            where_we_left_off=req.where_we_left_off,
            last_file_touched=req.last_file_touched,
            next_tasks=req.next_tasks,
            session_id=req.session_id
        )
        return {
            "status": "success",
            "checkpoint_id": checkpoint_id,
            "message": f"Checkpoint saved for '{req.project_name}'"
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to save checkpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== FACTS ====================

@router.get("/facts/{project_name}")
async def get_facts(
    project_name: str,
    category: Optional[str] = Query(None, description="Filter by category"),
    limit: int = Query(20, ge=1, le=100)
):
    """Get facts for a project."""
    from kiro.memory.db import db

    try:
        facts = await db.get_facts_by_category(project_name, category=category, limit=limit)
        return {
            "project": project_name,
            "category": category,
            "facts": facts,
            "count": len(facts)
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to get facts: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/fact")
async def store_fact(req: FactRequest):
    """Store a project fact."""
    from kiro.memory.db import db
    from kiro.memory.embeddings import embeddings

    try:
        embedding = embeddings.embed(req.content)
        fact_id = await db.store_fact(
            project_name=req.project_name,
            category=req.category,
            content=req.content,
            content_embedding=embedding,
            importance=req.importance
        )
        return {
            "status": "success",
            "fact_id": fact_id,
            "message": f"Fact stored for '{req.project_name}'"
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to store fact: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== RECALL & SEARCH ====================

@router.post("/recall")
async def recall_memory(req: RecallRequest):
    """Semantic search over project memory."""
    from kiro.memory.db import db
    from kiro.memory.embeddings import embeddings

    try:
        query_embedding = embeddings.embed(req.query)
        if not query_embedding:
            raise HTTPException(status_code=400, detail="Failed to generate query embedding")

        # Search both chat events and facts
        chat_results = await db.search_chat_events_semantic(
            req.project_name, query_embedding, limit=req.limit
        )
        fact_results = await db.search_facts_semantic(
            req.project_name, query_embedding, limit=req.limit // 2
        )

        return {
            "project": req.project_name,
            "query": req.query,
            "chat_results": chat_results,
            "fact_results": fact_results
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[OmniMemory] Recall failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recent/{project_name}")
async def get_recent_events(
    project_name: str,
    limit: int = Query(20, ge=1, le=100)
):
    """Get recent chat events for a project."""
    from kiro.memory.db import db

    try:
        events = await db.get_recent_chat_events(project_name, limit=limit)
        return {
            "project": project_name,
            "events": events,
            "count": len(events)
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to get recent events: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== MANUAL EVENT RECORDING ====================

@router.post("/event")
async def record_event(req: ChatEventRequest):
    """Manually record a chat event."""
    from kiro.memory.db import db
    from kiro.memory.embeddings import embeddings

    try:
        embedding = embeddings.embed(req.content)
        event_id = await db.record_chat_event(
            project_name=req.project_name,
            role=req.role,
            content=req.content,
            conversation_id=req.conversation_id,
            session_id=req.session_id,
            content_embedding=embedding
        )
        return {
            "status": "success",
            "event_id": event_id,
            "message": f"Event recorded for '{req.project_name}'"
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Failed to record event: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== CONTEXT INJECTION (FOR TESTING) ====================

@router.post("/context")
async def get_context_preview(req: RecallRequest):
    """Preview what context would be injected for a given query."""
    from kiro.memory.retriever import retriever

    try:
        context = await retriever.get_context_for_request(
            project_name=req.project_name,
            user_message=req.query
        )
        return {
            "project": req.project_name,
            "query": req.query,
            "context": context,
            "context_length": len(context) if context else 0
        }
    except Exception as e:
        logger.error(f"[OmniMemory] Context generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
