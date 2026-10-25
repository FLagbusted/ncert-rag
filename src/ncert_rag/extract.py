"""PDF -> one record per page. Flags pages whose text layer looks unusable (common with
Hindi PDFs that use legacy, non-Unicode Devanagari fonts) so they can be OCR'd."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .krutidev import krutidev_to_unicode, looks_like_krutidev
from .paths import SourceDoc

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_PRINTED_PAGE = re.compile(r"^\s*(\d{1,4})\s*$")


def looks_garbled(text: str, medium: str) -> bool:
    """Heuristic: empty pages, Hindi pages with almost no Devanagari, or lots of
    private-use / replacement characters usually mean a broken font encoding."""
    stripped = text.strip()
    if len(stripped) < 40:
        return True
    letters = [c for c in stripped if c.isalpha()]
    if not letters:
        return True
    bad = sum(1 for c in stripped if c == "�" or unicodedata.category(c) == "Co")
    if bad / len(stripped) > 0.02:
        return True
    if medium in ("hindi", "sanskrit"):
        deva = len(_DEVANAGARI.findall(stripped))
        return deva / len(letters) < 0.5
    return False


def guess_printed_page(text: str) -> int | None:
    """Book page numbers usually sit alone on the first or last line."""
    lines = [l for l in text.splitlines() if l.strip()]
    for line in (lines[-1:] + lines[:1]) if lines else []:
        m = _PRINTED_PAGE.match(line)
        if m:
            return int(m.group(1))
    return None


def extract_pdf(pdf_path: Path, doc: SourceDoc) -> list[dict]:
    import pymupdf

    records = []
    with pymupdf.open(pdf_path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = page.get_text("text", sort=True)
            font = "unicode"
            if doc.medium in ("hindi", "sanskrit") and looks_like_krutidev(text):
                text, font = krutidev_to_unicode(text), "krutidev"  # legacy font re-encoding
            text = unicodedata.normalize("NFC", text)
            records.append(
                {
                    "doc_id": doc.doc_id,
                    "pdf_page": i,
                    "printed_page": guess_printed_page(text),
                    "text": text,
                    "needs_ocr": looks_garbled(text, doc.medium),
                    "font": font,
                }
            )
    return records


def write_jsonl(records: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
