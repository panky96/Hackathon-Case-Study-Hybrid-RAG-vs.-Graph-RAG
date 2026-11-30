"""Document loading and chunking (pipeline steps 1-3).

Loads PDF, DOCX, Markdown and TXT with page numbers and section headers, tags every chunk
with tenant_id and practice_area, and splits recursively by token budget with overlap.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from config import settings

SUPPORTED = {".pdf", ".docx", ".md", ".txt"}


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    page: int
    section: str
    tenant_id: str
    practice_area: str
    entities: list[str] = field(default_factory=list)


def _tokenizer():
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return lambda s: enc.encode(s)
    except Exception:  # noqa: BLE001 - offline or encoding not cached: whitespace tokens (see decisions.md)
        return lambda s: s.split()


TOKENIZE = _tokenizer()


def count_tokens(text: str) -> int:
    return len(TOKENIZE(text))


def load_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return [(page_number, text)]. Non-paged formats are a single page 1."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported file type: {suffix}")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs)
        return [(1, text)]
    return [(1, data.decode("utf-8", errors="replace"))]


_HEADER = re.compile(r"^(#{1,6})\s+(.*)$|^(\d+(\.\d+)*)\s+([A-Z][^\n]{2,80})$", re.MULTILINE)


def _split_by_headers(text: str) -> list[tuple[str, str]]:
    """Yield (section_title, body) blocks, keeping the nearest header for each block."""
    sections: list[tuple[str, str]] = []
    last_index = 0
    title = "Document"
    for match in _HEADER.finditer(text):
        if match.start() > last_index:
            sections.append((title, text[last_index : match.start()]))
        title = (match.group(2) or match.group(5) or title).strip()
        last_index = match.end()
    sections.append((title, text[last_index:]))
    return [(t, b.strip()) for t, b in sections if b.strip()]


def split_recursive(body: str, max_tokens: int, overlap_pct: int) -> list[str]:
    """Greedy paragraph/sentence packing within a token budget, with token overlap."""
    overlap = max(0, int(max_tokens * overlap_pct / 100))
    pieces = [p for p in re.split(r"\n\s*\n|(?<=[.!?])\s+", body) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for piece in pieces:
        n = count_tokens(piece)
        if n > max_tokens:  # hard-wrap oversized pieces by words
            words = piece.split()
            step = max(1, max_tokens)
            for i in range(0, len(words), step):
                chunks.append(" ".join(words[i : i + step]))
            continue
        if current_tokens + n > max_tokens and current:
            chunks.append(" ".join(current))
            tail: list[str] = []
            tail_tokens = 0
            for prev in reversed(current):
                t = count_tokens(prev)
                if tail_tokens + t > overlap:
                    break
                tail.insert(0, prev)
                tail_tokens += t
            current, current_tokens = tail, tail_tokens
        current.append(piece)
        current_tokens += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_document(
    filename: str,
    data: bytes,
    *,
    tenant_id: str,
    practice_area: str,
    chunk_size: int | None = None,
    overlap_pct: int | None = None,
) -> list[Chunk]:
    size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap_pct if overlap_pct is None else overlap_pct
    stem = Path(filename).stem
    out: list[Chunk] = []
    counter = 0
    for page_no, page_text in load_pages(filename, data):
        for section, body in _split_by_headers(page_text):
            for text in split_recursive(body, size, overlap):
                counter += 1
                out.append(
                    Chunk(
                        chunk_id=f"{stem}-p{page_no}-c{counter}",
                        source=filename,
                        text=text,
                        page=page_no,
                        section=section,
                        tenant_id=tenant_id,
                        practice_area=practice_area,
                    )
                )
    return out
