"""Stage 1: Boundary-safe .md, .txt, and .pdf (pypdf) file ingestion & chunking."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader


def load_research_file(
    filepath: str | Path,
    doc_id: str,
    source_tier: str,
    parent_context: str = "",
) -> list[dict[str, Any]]:
    """Load a local .md, .txt, or .pdf document into provenance-tagged chunks."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")

    ext = path.suffix.lower()
    doc_title = path.stem.replace("_", " ").title()
    chunks: list[dict[str, Any]] = []

    if ext == ".md":
        raw_text = path.read_text(encoding="utf-8")
        sections = re.split(r"(?m)^##\s+", raw_text.strip())
        sec_num = 0
        for block in sections:
            block = block.strip()
            if not block:
                continue
            sec_num += 1
            lines = block.split("\n", 1)
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_S{sec_num}",
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "source_tier": source_tier,
                    "parent_context": parent_context,
                    "section": lines[0].strip(),
                    "text": lines[1].strip() if len(lines) > 1 else "",
                }
            )
    elif ext == ".txt":
        raw_text = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text.strip()) if p.strip()]
        for idx, para in enumerate(paragraphs, start=1):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_P{idx}",
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "source_tier": source_tier,
                    "parent_context": parent_context,
                    "section": f"Paragraph {idx}",
                    "text": para,
                }
            )
    elif ext == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            clean_page = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
            if not clean_page:
                continue
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_PG{page_num}",
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "source_tier": source_tier,
                    "parent_context": parent_context,
                    "section": f"Page {page_num}",
                    "text": clean_page,
                }
            )
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use .md, .txt, or .pdf")

    return chunks
