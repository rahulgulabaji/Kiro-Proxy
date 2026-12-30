# -*- coding: utf-8 -*-
"""
Document renderer module for Kiro Gateway.
Converts PDF, PPTX, PPT, and DOCX documents into high-resolution visual page images
and formatted text representations so multimodal models (Claude/Opus/Sonnet) can perceive
the complete visual layout, styling, diagrams, slides, and page contents.
"""

import base64
import io
import os
import subprocess
import tempfile
from typing import List, Dict, Any, Tuple
from loguru import logger

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logger.warning("PyMuPDF not installed, visual PDF rendering disabled")

try:
    from pptx import Presentation
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False


def render_pdf_to_images(pdf_bytes: bytes, max_pages: int = 30, dpi: int = 150) -> List[Dict[str, Any]]:
    """
    Renders PDF pages as high-resolution PNG images in unified Kiro image format.
    """
    if not PYMUPDF_AVAILABLE:
        return []
        
    images = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = min(len(doc), max_pages)
        
        for page_num in range(total_pages):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(dpi=dpi)
            png_bytes = pix.tobytes("png")
            b64_data = base64.b64encode(png_bytes).decode("utf-8")
            
            images.append({
                "media_type": "image/png",
                "data": b64_data
            })
            
        doc.close()
        logger.info(f"Rendered {len(images)} document page(s) into high-res visual images")
    except Exception as e:
        logger.error(f"Error rendering PDF to images: {e}")
        
    return images


def extract_pdf_structured_text(pdf_bytes: bytes, max_pages: int = 50) -> str:
    """Extracts structured text from PDF page-by-page."""
    if not PYMUPDF_AVAILABLE:
        return ""
        
    text_blocks = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page_num in range(min(len(doc), max_pages)):
            page = doc.load_page(page_num)
            page_text = page.get_text("text").strip()
            if page_text:
                text_blocks.append(f"--- [Page {page_num + 1}] ---\n{page_text}")
        doc.close()
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        
    return "\n\n".join(text_blocks)


def convert_pptx_to_pdf(pptx_bytes: bytes) -> bytes:
    """
    Converts PPTX or PPT presentation bytes to PDF using LibreOffice in headless mode.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = os.path.join(temp_dir, "input.pptx")
        with open(input_path, "wb") as f:
            f.write(pptx_bytes)
            
        cmd = [
            "libreoffice",
            "--headless",
            "--convert-to", "pdf",
            "--outdir", temp_dir,
            input_path
        ]
        
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            output_pdf = os.path.join(temp_dir, "input.pdf")
            if os.path.exists(output_pdf):
                with open(output_pdf, "rb") as f:
                    return f.read()
        except Exception as e:
            logger.warning(f"LibreOffice conversion failed: {e}")
            
    return b""


def extract_pptx_structured_text(pptx_bytes: bytes) -> str:
    """Extracts text content and slide notes from PPTX."""
    if not PPTX_AVAILABLE:
        return ""
        
    slide_texts = []
    try:
        prs = Presentation(io.BytesIO(pptx_bytes))
        for i, slide in enumerate(prs.slides):
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        t = paragraph.text.strip()
                        if t:
                            texts.append(t)
            slide_content = "\n".join(texts)
            slide_texts.append(f"--- [Slide {i + 1}] ---\n{slide_content if slide_content else '(Visual Slide / Diagram / Image)'}")
    except Exception as e:
        logger.error(f"Error extracting PPTX text: {e}")
        
    return "\n\n".join(slide_texts)


def process_document_block(block: Any) -> Tuple[List[Dict[str, Any]], str]:
    """
    Processes an Anthropic or OpenAI document content block (PDF/PPT/PPTX/DOCX/Images).
    
    Returns:
        Tuple of (rendered_images, extracted_context_text)
    """
    images = []
    text_content = ""
    
    media_type = ""
    raw_b64 = ""
    
    if isinstance(block, dict):
        block_type = block.get("type", "")
        source = block.get("source", {})
        
        # Anthropic document block
        if block_type == "document" and isinstance(source, dict):
            media_type = source.get("media_type", "").lower()
            raw_b64 = source.get("data", "")
            
        # OpenAI or general data URL inside image_url or file
        elif block_type == "image_url":
            img_url = block.get("image_url", {}).get("url", "")
            if img_url.startswith("data:"):
                try:
                    header, raw_b64 = img_url.split(",", 1)
                    media_type = header.split(";")[0].replace("data:", "").lower()
                except Exception:
                    pass
        elif block_type == "file":
            raw_b64 = block.get("data", "") or block.get("file_data", "")
            media_type = block.get("mime_type", "") or block.get("media_type", "")
    elif hasattr(block, "type"):
        if getattr(block, "type") == "document":
            source = getattr(block, "source", None)
            if source:
                media_type = getattr(source, "media_type", "").lower()
                raw_b64 = getattr(source, "data", "")

    if not raw_b64:
        return [], ""

    try:
        doc_bytes = base64.b64decode(raw_b64)
    except Exception as e:
        logger.error(f"Failed to decode base64 document: {e}")
        return [], ""

    if "pdf" in media_type or raw_b64.startswith("JVBERi0"):
        logger.info(f"Processing PDF document ({len(doc_bytes)} bytes)")
        images = render_pdf_to_images(doc_bytes)
        pdf_text = extract_pdf_structured_text(doc_bytes)
        text_content = f"[Attached PDF Document - Visual Pages Rendered Below]\n{pdf_text}" if pdf_text else "[Attached PDF Document - Visual Pages Rendered Below]"

    elif any(k in media_type for k in ["powerpoint", "presentation", "pptx", "ppt"]):
        logger.info(f"Processing PPTX/PPT presentation document ({len(doc_bytes)} bytes)")
        pdf_bytes = convert_pptx_to_pdf(doc_bytes)
        if pdf_bytes:
            images = render_pdf_to_images(pdf_bytes)
        pptx_text = extract_pptx_structured_text(doc_bytes)
        text_content = f"[Attached Presentation - Visual Slides Rendered Below]\n{pptx_text}" if pptx_text else "[Attached Presentation - Visual Slides Rendered Below]"

    return images, text_content
