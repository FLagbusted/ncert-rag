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

# Symbol-encoded fonts put characters at U+F000 + their 8-bit code. In the Symbol (math)
# font, letters are Greek and the upper half holds operators; matrix/brace pieces sit at
# U+F8E5..F8FE.
_SYMBOL_GREEK = dict(zip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
                         "αβχδεφγηιϕκλμνοπθρστυϖωξψζΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ"),
                     **{"^": "⊥", "@": "≅", "\\": "∴", "$": "∃", '"': "∀", "'": "∋"})
_SYMBOL_HIGH = {
    0xA2: "′", 0xA3: "≤", 0xA5: "∞", 0xAB: "↔", 0xAC: "←", 0xAD: "↑", 0xAE: "→", 0xAF: "↓",
    0xB0: "°", 0xB1: "±", 0xB2: "″", 0xB3: "≥", 0xB4: "×", 0xB5: "∝", 0xB6: "∂", 0xB7: "•",
    0xB8: "÷", 0xB9: "≠", 0xBA: "≡", 0xBB: "≈", 0xBC: "…", 0xC4: "⊗", 0xC5: "⊕", 0xC6: "∅",
    0xC7: "∩", 0xC8: "∪", 0xC9: "⊃", 0xCA: "⊇", 0xCB: "⊄", 0xCC: "⊂", 0xCD: "⊆", 0xCE: "∈",
    0xCF: "∉", 0xD0: "∠", 0xD1: "∇", 0xD5: "∏", 0xD6: "√", 0xD7: "⋅", 0xD8: "¬", 0xD9: "∧",
    0xDA: "∨", 0xDB: "⇔", 0xDC: "⇐", 0xDE: "⇒", 0xE1: "〈", 0xE5: "∑", 0xF1: "〉", 0xF2: "∫",
}
_PIECES = {**dict.fromkeys(range(0xF8EB, 0xF8EE), "("), **dict.fromkeys(range(0xF8EE, 0xF8F1), "["),
           **dict.fromkeys(range(0xF8F1, 0xF8F5), "{"), **dict.fromkeys(range(0xF8F6, 0xF8F9), ")"),
           **dict.fromkeys(range(0xF8F9, 0xF8FC), "]"), **dict.fromkeys(range(0xF8FC, 0xF8FF), "}"),
           0xF8E5: "", 0xF8E6: "|", 0xF8E7: "—"}


# Fake bold: headings printed 3-10 times over, read back as "UnitUnitUnit" or as the same
# line repeated. Collapsing restores the words and lets "Questions"/"Exercises" headings
# match, so the book's own exercises stay out of the index.
_OVERPRINT_WORD = re.compile(r"(\S{3,}?)\1{2,}|(\S{5,}?)\2+")
_OVERPRINT_LINES = re.compile(r"^([^\n]+)\n(?:\1\n){2,}", re.M)


def collapse_overprint(text: str) -> str:
    text = _OVERPRINT_LINES.sub(r"\1\n", text)
    return _OVERPRINT_WORD.sub(lambda m: m[1] or m[2], text)


def fix_symbol_font(text: str) -> str:
    """Map U+F0xx / U+F8xx private-use glyphs back to text. A page that is mostly U+F0xx is
    a whole text font shifted into the private-use area (plain ASCII); a few scattered ones
    are the Symbol math font (Greek letters, operators). Other private-use glyphs are dropped."""
    shifted = sum(1 for c in text if 0xF020 <= ord(c) <= 0xF0FF)
    if not shifted and not any(unicodedata.category(c) == "Co" for c in text):
        return text
    plain = shifted > 0.3 * max(1, len(text.strip()))
    out = []
    for c in text:
        o = ord(c)
        if 0xF020 <= o <= 0xF07E:
            ch = chr(o - 0xF000)
            out.append(ch if plain else _SYMBOL_GREEK.get(ch, ch))
        elif 0xF0A0 <= o <= 0xF0FF:
            out.append(_SYMBOL_HIGH.get(o - 0xF000, ""))
        elif o in _PIECES:
            out.append(_PIECES[o])
        elif unicodedata.category(c) != "Co":
            out.append(c)
    return "".join(out)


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


def _low_devanagari(text: str) -> bool:
    letters = sum(1 for c in text if c.isalpha())
    return letters > 0 and len(_DEVANAGARI.findall(text)) / letters < 0.5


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

    with pymupdf.open(pdf_path) as pdf:
        texts = [collapse_overprint(fix_symbol_font(page.get_text("text", sort=True)))
                 for page in pdf]
    indic = doc.medium in ("hindi", "sanskrit")
    # looks_like_krutidev needs common Hindi words, which short poems and Sanskrit pages
    # lack; once any page of the chapter is Kruti Dev, so is every page without Devanagari
    kruti_doc = indic and any(looks_like_krutidev(t) for t in texts)
    records = []
    for i, text in enumerate(texts, start=1):
        font = "unicode"
        if indic and (looks_like_krutidev(text) or (kruti_doc and _low_devanagari(text))):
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
