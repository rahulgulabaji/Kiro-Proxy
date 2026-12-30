#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniMemory MCP HTTP Server

HTTP/SSE transport for MCP protocol - works with Claude.ai custom connectors.
Deploy this on your VPS and point Claude.ai to https://your-domain.com/mcp
"""

import os
import json
import asyncio
import asyncpg
from typing import Optional, List, Any
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
import uvicorn

# ==================== CONFIG ====================

DATABASE_CONFIG = {
    "host": os.getenv("OMNIMEMORY_DB_HOST", "127.0.0.1"),
    "port": int(os.getenv("OMNIMEMORY_DB_PORT", "5432")),
    "database": os.getenv("OMNIMEMORY_DB_NAME", "omnimemory_db"),
    "user": os.getenv("OMNIMEMORY_DB_USER", "kiro_admin"),
    "password": os.getenv("OMNIMEMORY_DB_PASSWORD", "MasterDbSecret2026!"),
}

# ==================== DATABASE ====================

_pool: Optional[asyncpg.Pool] = None

async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(**DATABASE_CONFIG, min_size=1, max_size=10)
    return _pool

async def close_pool():
    global _pool
    if _pool:
        await _pool.close()
        _pool = None

# ==================== MCP TOOLS ====================

TOOLS = [
    {
        "name": "omnimemory_save_checkpoint",
        "description": "Save a checkpoint marking where you left off on a project. Use when the user says they're stopping, pausing, or ending a session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_name": {"type": "string", "description": "Name of the project"},
                "current_status": {"type": "string", "description": "Brief summary of current project state"},
                "where_we_left_off": {"type": "string", "description": "What was being worked on when stopping"},
                "next_tasks": {"type": "string", "description": "What should be done next when resuming"}
            },
            "required": ["project_name", "current_status", "where_we_left_off"]
        }
    },
    {
        "name": "omnimemory_get_checkpoint",
        "description": "Get the last checkpoint for a project to see where you left off.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_name": {"type": "string", "description": "Name of the project"}
            },
            "required": ["project_name"]
        }
    },
    {
        "name": "omnimemory_store_fact",
        "description": "Store an important fact about a project (decision, convention, architecture note). Use to remember key information for future sessions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_name": {"type": "string", "description": "Name of the project"},
                "category": {"type": "string", "enum": ["decision", "architecture", "convention", "context", "note", "bug", "todo"], "description": "Type of fact"},
                "content": {"type": "string", "description": "The fact content to remember"},
                "importance": {"type": "integer", "minimum": 1, "maximum": 10, "description": "Importance 1-10"}
            },
            "required": ["project_name", "category", "content"]
        }
    },
    {
        "name": "omnimemory_get_facts",
        "description": "Get stored facts about a project, optionally filtered by category.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_name": {"type": "string", "description": "Name of the project"},
                "category": {"type": "string", "enum": ["decision", "architecture", "convention", "context", "note", "bug", "todo"]},
                "limit": {"type": "integer", "description": "Max facts to return (default 20)"}
            },
            "required": ["project_name"]
        }
    },
    {
        "name": "omnimemory_get_context",
        "description": "Get full context for a project including checkpoint, facts, and recent history. Use at the start of a session to understand project state.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_name": {"type": "string", "description": "Name of the project"}
            },
            "required": ["project_name"]
        }
    },
    {
        "name": "omnimemory_record_message",
        "description": "Record a message in the conversation history for future reference.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_name": {"type": "string", "description": "Name of the project"},
                "role": {"type": "string", "enum": ["user", "assistant"], "description": "Who sent the message"},
                "content": {"type": "string", "description": "The message content"}
            },
            "required": ["project_name", "role", "content"]
        }
    },
    {
        "name": "omnimemory_list_projects",
        "description": "List all known projects in the memory system.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "omnimemory_search",
        "description": "Search past conversations and facts for relevant information.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_name": {"type": "string", "description": "Name of the project"},
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "description": "Max results (default 10)"}
            },
            "required": ["project_name", "query"]
        }
    }
]

# ==================== TOOL IMPLEMENTATIONS ====================

async def ensure_project(pool: asyncpg.Pool, project_name: str):
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO projects (name) VALUES ($1) ON CONFLICT (name) DO NOTHING;",
            project_name.lower()
        )

async def handle_tool_call(name: str, args: dict) -> dict:
    """Execute a tool and return the result."""
    pool = await get_pool()

    try:
        if name == "omnimemory_save_checkpoint":
            project = args["project_name"].lower()
            await ensure_project(pool, project)
            async with pool.acquire() as conn:
                result = await conn.fetchrow(
                    """INSERT INTO checkpoints (project_name, current_status, where_we_left_off, next_tasks)
                       VALUES ($1, $2, $3, $4) RETURNING id, created_at;""",
                    project, args["current_status"], args["where_we_left_off"], args.get("next_tasks", "")
                )
            return {"content": [{"type": "text", "text": f"✓ Checkpoint saved for '{project}' (ID: {result['id']})"}]}

        elif name == "omnimemory_get_checkpoint":
            project = args["project_name"].lower()
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM checkpoints WHERE project_name = $1 ORDER BY created_at DESC LIMIT 1;",
                    project
                )
            if not row:
                return {"content": [{"type": "text", "text": f"No checkpoint found for '{project}'"}]}
            return {"content": [{"type": "text", "text":
                f"## Checkpoint: {project}\n**Status:** {row['current_status']}\n"
                f"**Left off:** {row['where_we_left_off']}\n**Next:** {row['next_tasks'] or 'Not specified'}\n"
                f"**Saved:** {row['created_at'].strftime('%Y-%m-%d %H:%M')}"
            }]}

        elif name == "omnimemory_store_fact":
            project = args["project_name"].lower()
            await ensure_project(pool, project)
            async with pool.acquire() as conn:
                existing = await conn.fetchrow(
                    "SELECT id FROM facts WHERE project_name = $1 AND content = $2;",
                    project, args["content"]
                )
                if existing:
                    return {"content": [{"type": "text", "text": f"Fact already exists (ID: {existing['id']})"}]}
                result = await conn.fetchrow(
                    "INSERT INTO facts (project_name, category, content, importance) VALUES ($1, $2, $3, $4) RETURNING id;",
                    project, args["category"], args["content"], args.get("importance", 5)
                )
            return {"content": [{"type": "text", "text": f"✓ Fact stored [{args['category']}] (ID: {result['id']})"}]}

        elif name == "omnimemory_get_facts":
            project = args["project_name"].lower()
            category = args.get("category")
            limit = args.get("limit", 20)
            async with pool.acquire() as conn:
                if category:
                    rows = await conn.fetch(
                        "SELECT * FROM facts WHERE project_name = $1 AND category = $2 ORDER BY importance DESC LIMIT $3;",
                        project, category, limit
                    )
                else:
                    rows = await conn.fetch(
                        "SELECT * FROM facts WHERE project_name = $1 ORDER BY importance DESC LIMIT $2;",
                        project, limit
                    )
            if not rows:
                return {"content": [{"type": "text", "text": f"No facts found for '{project}'"}]}
            text = f"## Facts: {project}\n" + "\n".join(f"- [{r['category']}] {r['content']}" for r in rows)
            return {"content": [{"type": "text", "text": text}]}

        elif name == "omnimemory_get_context":
            project = args["project_name"].lower()
            parts = [f"# OmniMemory Context: {project}\n"]
            async with pool.acquire() as conn:
                # Checkpoint
                cp = await conn.fetchrow(
                    "SELECT * FROM checkpoints WHERE project_name = $1 ORDER BY created_at DESC LIMIT 1;",
                    project
                )
                if cp:
                    parts.append(f"\n## Last Session\n**Status:** {cp['current_status']}\n**Left off:** {cp['where_we_left_off']}\n**Next:** {cp['next_tasks'] or 'N/A'}\n")

                # Facts
                facts = await conn.fetch(
                    "SELECT category, content FROM facts WHERE project_name = $1 ORDER BY importance DESC LIMIT 10;",
                    project
                )
                if facts:
                    parts.append("\n## Key Facts\n" + "\n".join(f"- [{f['category']}] {f['content']}" for f in facts))

                # Recent messages
                msgs = await conn.fetch(
                    "SELECT role, content FROM chat_events WHERE project_name = $1 ORDER BY created_at DESC LIMIT 5;",
                    project
                )
                if msgs:
                    parts.append("\n## Recent History\n" + "\n".join(
                        f"- **{m['role']}:** {m['content'][:100]}..." for m in reversed(msgs)
                    ))

            return {"content": [{"type": "text", "text": "".join(parts)}]}

        elif name == "omnimemory_record_message":
            project = args["project_name"].lower()
            await ensure_project(pool, project)
            async with pool.acquire() as conn:
                result = await conn.fetchrow(
                    "INSERT INTO chat_events (project_name, role, content) VALUES ($1, $2, $3) RETURNING id;",
                    project, args["role"], args["content"]
                )
            return {"content": [{"type": "text", "text": f"✓ Message recorded (ID: {result['id']})"}]}

        elif name == "omnimemory_list_projects":
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """SELECT p.name,
                              (SELECT COUNT(*) FROM facts WHERE project_name = p.name) as facts,
                              (SELECT COUNT(*) FROM chat_events WHERE project_name = p.name) as events
                       FROM projects p ORDER BY p.updated_at DESC NULLS LAST LIMIT 30;"""
                )
            if not rows:
                return {"content": [{"type": "text", "text": "No projects found."}]}
            text = "## Projects\n" + "\n".join(f"- **{r['name']}** ({r['facts']} facts, {r['events']} events)" for r in rows)
            return {"content": [{"type": "text", "text": text}]}

        elif name == "omnimemory_search":
            project = args["project_name"].lower()
            query = args["query"]
            limit = args.get("limit", 10)
            async with pool.acquire() as conn:
                facts = await conn.fetch(
                    "SELECT category, content FROM facts WHERE project_name = $1 AND content ILIKE $2 LIMIT $3;",
                    project, f"%{query}%", limit
                )
                msgs = await conn.fetch(
                    "SELECT role, content FROM chat_events WHERE project_name = $1 AND content ILIKE $2 LIMIT $3;",
                    project, f"%{query}%", limit
                )
            parts = [f"## Search: '{query}' in {project}\n"]
            if facts:
                parts.append("\n### Facts\n" + "\n".join(f"- [{f['category']}] {f['content'][:150]}" for f in facts))
            if msgs:
                parts.append("\n### Messages\n" + "\n".join(f"- **{m['role']}:** {m['content'][:150]}" for m in msgs))
            if not facts and not msgs:
                parts.append("No results found.")
            return {"content": [{"type": "text", "text": "".join(parts)}]}

        else:
            return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}

    except Exception as e:
        return {"content": [{"type": "text", "text": f"Error: {str(e)}"}], "isError": True}


# ==================== FASTAPI APP ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await get_pool()
    yield
    # Shutdown
    await close_pool()

app = FastAPI(title="OmniMemory MCP Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session storage for SSE connections
sessions: dict[str, asyncio.Queue] = {}


@app.head("/mcp")
async def mcp_head():
    """HEAD request for health checks (Gemini uses this)."""
    return Response(status_code=200, headers={"Content-Type": "application/json"})


@app.get("/mcp")
async def mcp_sse(request: Request):
    """SSE endpoint for MCP protocol."""
    session_id = request.query_params.get("session_id", str(id(request)))

    # Create a queue for this session
    queue = asyncio.Queue()
    sessions[session_id] = queue

    async def event_generator():
        try:
            # Send initial endpoint message
            yield {
                "event": "endpoint",
                "data": json.dumps({"url": f"/mcp/message?session_id={session_id}"})
            }

            # Keep connection alive and send messages from queue
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=30.0)
                    yield {"event": "message", "data": json.dumps(msg)}
                except asyncio.TimeoutError:
                    # Send keepalive
                    yield {"event": "ping", "data": ""}
        except asyncio.CancelledError:
            pass
        finally:
            sessions.pop(session_id, None)

    return EventSourceResponse(event_generator())


@app.post("/mcp")
async def mcp_post(request: Request):
    """Handle direct POST to /mcp (streamable HTTP transport)."""
    body = await request.json()
    jsonrpc_id = body.get("id")
    method = body.get("method")
    params = body.get("params", {})

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": jsonrpc_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "omnimemory", "version": "1.0.0"}
            }
        }
    elif method == "notifications/initialized":
        return Response(status_code=202)
    elif method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": jsonrpc_id,
            "result": {"tools": TOOLS}
        }
    elif method == "tools/call":
        result = await handle_tool_call(params.get("name"), params.get("arguments", {}))
        return {"jsonrpc": "2.0", "id": jsonrpc_id, "result": result}
    else:
        return {
            "jsonrpc": "2.0",
            "id": jsonrpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"}
        }


@app.post("/mcp/message")
async def mcp_message(request: Request):
    """Handle MCP JSON-RPC messages."""
    session_id = request.query_params.get("session_id")
    body = await request.json()

    jsonrpc_id = body.get("id")
    method = body.get("method")
    params = body.get("params", {})

    # Handle different MCP methods
    if method == "initialize":
        response = {
            "jsonrpc": "2.0",
            "id": jsonrpc_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "omnimemory", "version": "1.0.0"}
            }
        }

    elif method == "notifications/initialized":
        # No response needed for notifications
        return Response(status_code=202)

    elif method == "tools/list":
        response = {
            "jsonrpc": "2.0",
            "id": jsonrpc_id,
            "result": {"tools": TOOLS}
        }

    elif method == "tools/call":
        tool_name = params.get("name")
        tool_args = params.get("arguments", {})
        result = await handle_tool_call(tool_name, tool_args)
        response = {
            "jsonrpc": "2.0",
            "id": jsonrpc_id,
            "result": result
        }

    else:
        response = {
            "jsonrpc": "2.0",
            "id": jsonrpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"}
        }

    # If we have an SSE session, send via queue
    if session_id and session_id in sessions:
        await sessions[session_id].put(response)
        return Response(status_code=202)

    # Otherwise return directly
    return response


@app.get("/health")
async def health():
    """Health check endpoint."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return {"status": "healthy", "database": "connected"}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
