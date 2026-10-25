"""Section-aware chunking that keeps page numbers for citation."""
from __future__ import annotations

import re

from .paths import SourceDoc

# "6.2 Nutrition", "6.2.1 Autotrophic Nutrition", "Activity 6.3", "Example 4"
_HEADING = re.compile(
    r"^\s*((\d{1,2}(\.\d{1,2}){1,3})\s+\S.{0,80}|(Activity|Example|Exercise|गतिविधि|उदाहरण)\s+[\d.]+.*)$"
)
# End-of-chapter question sets: the book's own exercises are never indexed, so the tool
# cannot hand them out verbatim. Indexing resumes at the next numbered heading.
_EXERCISE_BLOCK = re.compile(
    r"^\s*(EXERCISES?|Exercises?|QUESTIONS|Questions|Intext Questions|अभ्यास|प्रश्न)\s*[:.]?\s*$")
# Figure/table captions (the figures themselves are never extracted)
_CAPTION = re.compile(r"^\s*(Fig\.?|Figure|Table|चित्र|सारणी)\s*\d+(\.\d+)*")


def _pieces(pages: list[dict]):
    """Yield (section_heading, page_number, line) for every indexable line."""
    section, skipping = None, False
    for p in pages:
        page_no = p.get("printed_page") or p["pdf_page"]
        for line in p["text"].splitlines():
            line = line.strip()
            if not line or line.isdigit():
                continue
            if _EXERCISE_BLOCK.match(line):
                skipping = True
                continue
            if _HEADING.match(line) and re.match(r"^\s*\d", line):
                skipping = False
            if skipping or _CAPTION.match(line):
                continue
            if _HEADING.match(line):
                section = line[:90]
            yield section, page_no, line


def chunk_pages(pages: list[dict], doc: SourceDoc, target_words: int = 220,
                overlap_words: int = 40) -> list[dict]:
    chunks: list[dict] = []
    buf: list[tuple[int, str]] = []  # (page, word)
    cur_section = None

    def flush(section):
        if not buf:
            return
        words = [w for _, w in buf]
        pages_in = sorted({p for p, _ in buf})
        chunks.append(
            {
                "chunk_id": f"{doc.doc_id}#{len(chunks):04d}",
                **doc.meta(),
                "section": section,
                "pages": pages_in,
                "text": " ".join(words),
            }
        )

    for section, page_no, line in _pieces(pages):
        if section != cur_section and buf:
            flush(cur_section)  # never mix two sections in one chunk
            buf.clear()
        cur_section = section
        buf.extend((page_no, w) for w in line.split())
        if len(buf) >= target_words:
            flush(cur_section)
            del buf[: max(1, len(buf) - overlap_words)]
    if buf and (not chunks or len(buf) > overlap_words):
        flush(cur_section)
    return chunks
