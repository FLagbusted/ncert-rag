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


# Legacy (Kruti Dev-encoded) Devanagari fonts in NCERT Hindi/Sanskrit books. English words,
# numbers and maths in those books use ordinary fonts (Bookman, Times, Symbol) and must not
# be converted.
_LEGACY_FONT = re.compile(r"walkman|kruti|chanakya|devlys", re.I)
# Latin, symbol and Unicode-Devanagari families seen in NCERT books: never converted
_KNOWN_FONT = re.compile(r"times|bookman|arial|helvetica|symbol|wingding|minion|calibri|cambria|"
                         r"courier|georgia|verdana|palatino|garamond|futura|myriad|century|"
                         r"kokila|laila|noto|mangal|utsaah|aparajita|nirmala", re.I)
_SLOT = "\ue000"   # placeholder: _SLOT + chr(0xE100 + n) stands for the n-th kept span


def _legacy_fonts(pdf) -> set[str]:
    """Fonts of a chapter holding Kruti Dev-encoded text: the named legacy families, plus
    fonts with meaningless subset names (TT6FAT00) whose text does not read as English."""
    legacy, unknown = set(), {}
    for page in pdf:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    font = span["font"]
                    if _LEGACY_FONT.search(font):
                        legacy.add(font)
                    elif not _KNOWN_FONT.search(font):
                        unknown[font] = unknown.get(font, "") + " " + span["text"]
    for font, text in unknown.items():
        # URLs are neither; English words carry a vowel and no capitals inside the word,
        # while Kruti Dev is full of them (laxBu = संगठन, Hkkjr = भारत)
        words = [w for w in text.split() if len(w) >= 3 and re.search(r"[A-Za-z]", w)
                 and not re.search(r"://|www\.|\.com|\.org|\.in\b", w)]
        english = sum(bool(re.fullmatch(r"[A-Z]?[a-z]+[.,;:!?)]?|[A-Z]+[.,;:!?)]?", w)
                           and re.search("[aeiouyAEIOUY]", w)) for w in words)
        if words and english < 0.5 * len(words):
            legacy.add(font)
    return legacy


def _legacy_page(page, legacy_fonts: set[str]) -> str | None:
    """Text of a page set in a legacy Devanagari font, converted to Unicode, with text in
    other fonts kept as it is. None when the page uses no legacy font."""
    kept, lines, legacy = [], [], False
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            parts = []
            for span in line["spans"]:
                if span["font"] in legacy_fonts:
                    legacy = True
                    parts.append(span["text"])
                elif span["text"].strip() and len(kept) < 3800:
                    parts.append(_SLOT + chr(0xE100 + len(kept)))
                    kept.append(span["text"])
                else:
                    parts.append(span["text"])
            lines.append("".join(parts))
    if not legacy:
        return None
    text = krutidev_to_unicode("\n".join(lines) + "\n")
    return re.sub(_SLOT + "(.)", lambda m: kept[ord(m[1]) - 0xE100], text)


def fill_printed_pages(records: list[dict]) -> list[dict]:
    """Printed page = PDF page + a fixed offset within a chapter. Pages where no number was
    found, or a stray number was taken for it, get the chapter's usual offset, so citations
    never mix printed and PDF page numbers ("pp. 3-82")."""
    from collections import Counter

    offsets = Counter(r["printed_page"] - r["pdf_page"] for r in records if r.get("printed_page"))
    if not offsets:
        for r in records:
            r["printed_page"] = None
        return records
    offset, votes = offsets.most_common(1)[0]
    if votes < 2 and len(records) > 2:
        offset = None   # one number alone is not a pattern (may be a year): cite PDF pages
    for r in records:
        r["printed_page"] = None if offset is None else r["pdf_page"] + offset
    return records


def extract_pdf(pdf_path: Path, doc: SourceDoc) -> list[dict]:
    import pymupdf

    indic = doc.medium in ("hindi", "sanskrit")
    with pymupdf.open(pdf_path) as pdf:
        raw = [page.get_text("text", sort=True) for page in pdf]
        fonts = _legacy_fonts(pdf) if indic else set()
        legacy = [_legacy_page(page, fonts) if fonts else None for page in pdf]
    # Fallback for legacy text in fonts without a telling name (subset names like TT771T00):
    # looks_like_krutidev needs common Hindi words, which short poems and Sanskrit pages
    # lack, so once any such page of the chapter is Kruti Dev, so is every page without
    # Devanagari. Pages whose fonts were recognised are never guessed at.
    unnamed = [t for t, conv in zip(raw, legacy) if conv is None]
    kruti_doc = indic and not any(legacy) and any(looks_like_krutidev(t) for t in unnamed)
    records = []
    for i, (text, converted) in enumerate(zip(raw, legacy), start=1):
        font = "unicode"
        if converted is not None:
            text, font = converted, "krutidev"
        elif indic and (looks_like_krutidev(text) or (kruti_doc and _low_devanagari(text))):
            text, font = krutidev_to_unicode(text), "krutidev"
        text = unicodedata.normalize("NFC", collapse_overprint(fix_symbol_font(text)))
        text = text.replace("\u200d", "").replace("\u200c", "")   # joiners split words
        records.append(
            {
                "doc_id": doc.doc_id,
                "pdf_page": i,
                "printed_page": guess_printed_page(text),
                "text": text,
                # with the encoding known from the font, a page with little Devanagari is
                # mostly maths or English, not broken text
                "needs_ocr": looks_garbled(text, "english" if converted else doc.medium),
                "font": font,
            }
        )
    return fill_printed_pages(records)


def write_jsonl(records: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
