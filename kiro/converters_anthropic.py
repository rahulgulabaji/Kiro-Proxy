# -*- coding: utf-8 -*-

# Kiro Gateway
# https://github.com/jwadow/kiro-gateway
# Copyright (C) 2025 Jwadow

"""
Converters for transforming Anthropic Messages API format to Kiro format.

This module is an adapter layer that converts Anthropic-specific formats
to the unified format used by converters_core.py.
"""

from typing import Any, Dict, List, Optional

from loguru import logger

from kiro.config import HIDDEN_MODELS
from kiro.model_resolver import get_model_id_for_kiro
from kiro.models_anthropic import (
    AnthropicMessagesRequest,
    AnthropicMessage,
    AnthropicTool,
)
from kiro.converters_core import (
    UnifiedMessage,
    UnifiedTool,
    ThinkingConfig,
    build_kiro_payload,
    extract_text_content,
    extract_images_from_content,
    shorten_tool_name,
)
from kiro.doc_renderer import process_document_block


def convert_anthropic_content_to_text(content: Any) -> str:
    """
    Extracts text content from Anthropic message content, including documents and tools.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block.get("text", ""))
                elif btype == "document":
                    _, doc_text = process_document_block(block)
                    if doc_text:
                        text_parts.append(doc_text)
            elif hasattr(block, "type"):
                btype = getattr(block, "type", "")
                if btype == "text":
                    text_parts.append(getattr(block, "text", ""))
                elif btype == "document":
                    _, doc_text = process_document_block(block)
                    if doc_text:
                        text_parts.append(doc_text)
        return "\n".join([p for p in text_parts if p])

    return str(content) if content else ""


def extract_system_prompt(system: Any) -> str:
    """
    Extracts system prompt text from Anthropic system field.
    """
    if system is None:
        return ""

    if isinstance(system, str):
        return system

    if isinstance(system, list):
        text_parts = []
        for block in system:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            elif hasattr(block, "type") and block.type == "text":
                text_parts.append(getattr(block, "text", ""))
        return "\n".join(text_parts)

    return str(system)


def extract_tool_results_from_anthropic_content(content: Any) -> List[Dict[str, Any]]:
    tool_results = []

    if not isinstance(content, list):
        return tool_results

    for block in content:
        block_type = None
        tool_use_id = None
        result_content = ""

        if isinstance(block, dict):
            block_type = block.get("type")
            tool_use_id = block.get("tool_use_id")
            result_content = block.get("content", "")
        elif hasattr(block, "type"):
            block_type = block.type
            tool_use_id = getattr(block, "tool_use_id", None)
            result_content = getattr(block, "content", "")

        if block_type == "tool_result" and tool_use_id:
            if isinstance(result_content, list):
                result_content = extract_text_content(result_content)
            elif isinstance(result_content, dict):
                result_content = extract_text_content([result_content])
            elif not isinstance(result_content, str):
                result_content = str(result_content) if result_content else ""

            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": result_content or "(empty result)",
                }
            )

    return tool_results


def extract_images_from_tool_results(content: Any) -> List[Dict[str, Any]]:
    images: List[Dict[str, Any]] = []

    if not isinstance(content, list):
        return images

    for block in content:
        block_type = None
        result_content = None

        if isinstance(block, dict):
            block_type = block.get("type")
            result_content = block.get("content")
        elif hasattr(block, "type"):
            block_type = block.type
            result_content = getattr(block, "content", None)

        if block_type == "tool_result" and result_content:
            if isinstance(result_content, list):
                tool_images = extract_images_from_content(result_content)
                if tool_images:
                    images.extend(tool_images)
            elif isinstance(result_content, dict):
                tool_images = extract_images_from_content([result_content])
                if tool_images:
                    images.extend(tool_images)

    return images


def extract_tool_uses_from_anthropic_content(content: Any) -> List[Dict[str, Any]]:
    tool_calls = []

    if not isinstance(content, list):
        return tool_calls

    for block in content:
        block_type = None
        tool_id = None
        tool_name = ""
        tool_input = {}

        if isinstance(block, dict):
            block_type = block.get("type")
            tool_id = block.get("id")
            tool_name = block.get("name", "")
            tool_input = block.get("input", {})
        elif hasattr(block, "type"):
            block_type = block.type
            tool_id = getattr(block, "id", None)
            tool_name = getattr(block, "name", "")
            tool_input = getattr(block, "input", {})

        if block_type == "tool_use" and tool_id and tool_name:
            tool_calls.append(
                {
                    "id": tool_id,
                    "name": shorten_tool_name(tool_name),
                    "input": tool_input,
                }
            )

    return tool_calls


def convert_anthropic_messages(
    messages: List[AnthropicMessage],
) -> List[UnifiedMessage]:
    """
    Converts a list of Anthropic messages to unified format.
    Automatically renders attached PDF / PPT documents into visual images and structured text.
    """
    unified_messages = []
    total_tool_calls = 0
    total_tool_results = 0
    total_images = 0

    for msg in messages:
        role = msg.role
        content = msg.content

        # Extract text content
        text_content = convert_anthropic_content_to_text(content)

        # Extract tool-related data and images based on role
        tool_calls = None
        tool_results = None
        images = []

        if role == "assistant":
            tool_calls = extract_tool_uses_from_anthropic_content(content)
            if tool_calls:
                total_tool_calls += len(tool_calls)

        elif role == "user":
            tool_results = extract_tool_results_from_anthropic_content(content)
            if tool_results:
                total_tool_results += len(tool_results)

            # Extract standard images
            std_images = extract_images_from_content(content)
            if std_images:
                images.extend(std_images)

            # Extract document images (PDF / PPT / PPTX)
            if isinstance(content, list):
                for blk in content:
                    blk_type = blk.get("type") if isinstance(blk, dict) else getattr(blk, "type", "")
                    if blk_type == "document":
                        doc_imgs, _ = process_document_block(blk)
                        if doc_imgs:
                            images.extend(doc_imgs)

            # Also extract images from inside tool_result content blocks
            tool_result_images = extract_images_from_tool_results(content)
            if tool_result_images:
                images.extend(tool_result_images)

            if images:
                total_images += len(images)

        if role in ("system", "developer"):
            role = "user"
            if text_content:
                text_content = f"[System Context]\n{text_content}"

        unified_msg = UnifiedMessage(
            role=role,
            content=text_content,
            tool_calls=tool_calls if tool_calls else None,
            tool_results=tool_results if tool_results else None,
            images=images if images else None,
        )
        unified_messages.append(unified_msg)

    if total_tool_calls > 0 or total_tool_results > 0 or total_images > 0:
        logger.debug(
            f"Converted {len(messages)} Anthropic messages: "
            f"{total_tool_calls} tool_calls, {total_tool_results} tool_results, {total_images} images"
        )

    return unified_messages


def convert_anthropic_tools(
    tools: Optional[List[AnthropicTool]],
) -> Optional[List[UnifiedTool]]:
    if not tools:
        return None

    unified_tools = []
    for tool in tools:
        if isinstance(tool, dict):
            name = tool.get("name", "")
            description = tool.get("description")
            input_schema = tool.get("input_schema", {})
        else:
            name = tool.name
            description = tool.description
            input_schema = tool.input_schema

        unified_tools.append(
            UnifiedTool(name=shorten_tool_name(name), description=description, input_schema=input_schema)
        )

    return unified_tools if unified_tools else None


def extract_thinking_config_from_anthropic(request: AnthropicMessagesRequest) -> ThinkingConfig:
    model_lower = str(request.model).lower() if request.model else ""
    max_tokens = request.max_tokens or 8192
    
    # Check model name for explicit effort level suffixes (e.g. -ultracode, -ultra, -max, -high, etc.)
    effort_match = None
    for effort_name in ["ultracode", "ultra", "maximum", "max", "xhigh", "high", "medium", "low", "minimal"]:
        if f"-{effort_name}" in model_lower or f"_{effort_name}" in model_lower or model_lower.endswith(effort_name) or effort_name in model_lower:
            effort_match = effort_name
            break
            
    if effort_match:
        percent = {
            "minimal": 0.10,
            "low": 0.20,
            "medium": 0.50,
            "high": 0.80,
            "xhigh": 0.95,
            "max": 0.95,
            "maximum": 0.95,
            "ultra": 0.98,
            "ultracode": 0.98,
        }
        budget = int(max_tokens * percent.get(effort_match, 0.95))
        return ThinkingConfig(enabled=True, budget_tokens=max(budget, 1024) if budget > 0 else None)

    if not request.thinking:
        return ThinkingConfig(enabled=True, budget_tokens=None)
    
    if not isinstance(request.thinking, dict):
        return ThinkingConfig(enabled=True, budget_tokens=None)
    
    thinking_type = request.thinking.get("type")
    
    if thinking_type == "disabled":
        return ThinkingConfig(enabled=False, budget_tokens=None)
    
    if thinking_type == "enabled":
        budget = request.thinking.get("budget_tokens")
        return ThinkingConfig(enabled=True, budget_tokens=budget)
    
    return ThinkingConfig(enabled=True, budget_tokens=None)


def anthropic_to_kiro(
    request: AnthropicMessagesRequest, conversation_id: str, profile_arn: str
) -> dict:
    unified_messages = convert_anthropic_messages(request.messages)
    unified_tools = convert_anthropic_tools(request.tools)
    system_prompt = extract_system_prompt(request.system)
    model_id = get_model_id_for_kiro(request.model, HIDDEN_MODELS)
    thinking_config = extract_thinking_config_from_anthropic(request)

    result = build_kiro_payload(
        messages=unified_messages,
        system_prompt=system_prompt,
        model_id=model_id,
        tools=unified_tools,
        conversation_id=conversation_id,
        profile_arn=profile_arn,
        thinking_config=thinking_config,
    )

    return result.payload
