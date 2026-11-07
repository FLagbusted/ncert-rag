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


# Overprinted Devanagari also comes back as one vowel sign read twice ("मेें", "काा",
# "हैैं", "ऊर््जा"); a vowel sign, anusvara, candrabindu, nukta or virama never repeats in
# real text. Doubled consonants ("ययह") are left: "जानने" and "ततो" are words too.
_DOUBLED_SIGN = re.compile(r"([ँं़ा-्ॢॣ])\1+")


def collapse_doubled_signs(text: str) -> str:
    return _DOUBLED_SIGN.sub(r"\1", text)


# Some Devanagari fonts map a conjunct's glyph to its first half only: "द्ारा" for द्वारा,
# "क्ेत्र" for क्षेत्र. A virama straight before a vowel sign marks the gap (never valid);
# the missing consonant is the one that makes the word the books print most often.
_GAP = re.compile(r"्(?=[ा-ौ])")
_DEV_WORD = re.compile(r"[ऀ-ॿ]+")
_CONSONANTS = [chr(c) for c in range(0x915, 0x93a)]


def conjunct_repairs(texts) -> dict[str, str]:
    """Broken word -> repaired word, learned from the corpus itself. Words with more than
    two gaps, or with no filled form in the corpus, are left as they are."""
    from collections import Counter
    from itertools import product

    vocab = Counter(w for t in texts for w in _DEV_WORD.findall(t))
    repairs = {}
    for w in vocab:
        gaps = [m.start() + 1 for m in _GAP.finditer(w)]
        if not gaps or len(gaps) > 2:
            continue
        best = (0, w)
        for fill in product(_CONSONANTS, repeat=len(gaps)):
            cand = w
            for i, c in sorted(zip(gaps, fill), reverse=True):
                cand = cand[:i] + c + cand[i:]
            best = max(best, (vocab[cand], cand))
        if best[0]:
            repairs[w] = best[1]
    return repairs


def repair_conjuncts(text: str, repairs: dict[str, str]) -> str:
    return _DEV_WORD.sub(lambda m: repairs.get(m[0], m[0]), text)


# Other Devanagari fonts map a conjunct's ligature to a Latin-1 code: "Ïोत" for स्रोत,
# "चêðान" for चट्टान. The same code is a different conjunct in another font (ß is ह्र in
# one book, त् in the next), so a book's own words decide, and the whole corpus decides
# for books with too few of them.
_GLYPH = re.compile(r"[À-ÿ]+")
_GLYPH_WORD = re.compile(r"[ऀ-ॿÀ-ÿ]+")
_CLUSTERS = _CONSONANTS + [a + "्" + b for a in _CONSONANTS for b in _CONSONANTS]
_CLUSTERS += [c + "्" for c in _CLUSTERS]

# Codes read off the printed page, per book, for the case the vote cannot reach: a code
# the font table never had, whose word no other book prints whole (change 55). The vote
# needs a repair the corpus spells out somewhere, and a legacy font breaks the same word
# in every book that uses it, so these can only come from the page. Each line carries the
# word the book prints, which is the evidence -- a reading nobody can check is a guess.
# The same byte means different things in different fonts, so this is keyed by book.
_BOOK_GLYPHS: dict[str, dict[str, str]] = {
    # Class 12 Sociology (Hindi), ch03 p.53: eight half-consonants the font numbers in the
    # Latin-1 range. Not a linear offset -- 0xD0 is ल् and 0xD3 व्, which no arithmetic
    # gives -- so every one is read, not extrapolated.
    "lhsy1": {
        "Ö": "स्",   # िहÖसा / संÖथाएँ / Öवयं / संÖकृित -> हिस्सा, संस्थाएँ, स्वयं, संस्कृति
        "Å": "ध्",   # मÅय / अÅययन -> मध्य, अध्ययन
        "Õ": "ष्",   # भिवÕय / (दृ)िÕट -> भविष्य, दृष्टि
        "Ó": "व्",   # Óयवसायाें -> व्यवसायों
        "Ð": "ल्",   # कÐचर -> कल्चर
        "Ê": "ब्",   # ट्राइÊस -> ट्राइब्स
        "È": "प्",   # Èयार -> प्यार
        "É": "फ्",   # सॉÉटवेयर -> सॉफ्टवेयर
    },
}


def glyph_maps(books: dict[str, list[str]]) -> dict[str, dict[str, str]]:
    """Book -> {Latin-1 glyph run -> Devanagari cluster}. A cluster wins when it turns at
    least three of the broken words into words the corpus prints whole, twice as many as
    any other cluster does."""
    from collections import Counter, defaultdict

    vocab = Counter(w for texts in books.values() for t in texts for w in _GLYPH_WORD.findall(t))
    broken = {book: defaultdict(set) for book in books}
    for book, texts in books.items():
        for t in texts:
            for w in _GLYPH_WORD.findall(t):
                if _GLYPH.search(w) and _DEV_WORD.search(w):
                    for g in _GLYPH.findall(w):
                        broken[book][g].add(w)

    def decide(words, glyph):
        votes = Counter(r for w in words for r in _CLUSTERS
                        if vocab.get(w.replace(glyph, r), 0) >= 2
                        and not _GLYPH.search(w.replace(glyph, r)))
        (best, a), (_, b) = (votes.most_common(2) + [(None, 0), (None, 0)])[:2]
        return best if a >= 3 and a >= 2 * b else None

    pooled = defaultdict(set)
    for gl in broken.values():
        for g, words in gl.items():
            pooled[g] |= words
    corpus = {g: decide(words, g) for g, words in pooled.items()}
    maps = {}
    for book, gl in broken.items():
        m = {g: decide(words, g) or corpus[g] for g, words in gl.items()}
        maps[book] = {g: r for g, r in m.items() if r}
        # a code read off the printed page outranks the vote: the vote is evidence from
        # other books' spelling, this is evidence from the book itself
        maps[book].update(_BOOK_GLYPHS.get(book, {}))
    return maps


def repair_glyphs(text: str, glyphs: dict[str, str]) -> str:
    if not glyphs:
        return text
    fixed = _GLYPH_WORD.sub(lambda m: _GLYPH.sub(lambda g: glyphs.get(g[0], g[0]), m[0])
                            if _DEV_WORD.search(m[0]) else m[0], text)
    return collapse_doubled_signs(fixed)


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


def _english_share(text: str) -> float | None:
    """Share of the words that read as English; None when there are none to judge. URLs
    are not counted; English words carry a vowel and no capitals inside the word, while
    Kruti Dev is full of them (laxBu = संगठन, Hkkjr = भारत)."""
    words = [w for w in text.split() if len(w) >= 3 and re.search(r"[A-Za-z]", w)
             and not re.search(r"://|www\.|\.com|\.org|\.in\b", w)]
    english = sum(bool(re.fullmatch(r"[A-Z]?[a-z]+[.,;:!?)]?|[A-Z]+[.,;:!?)]?", w)
                       and re.search("[aeiouyAEIOUY]", w)) for w in words)
    return english / len(words) if words else None


def _font_texts(pdf) -> dict[str, str]:
    texts = {}
    for page in pdf:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    texts[span["font"]] = texts.get(span["font"], "") + " " + span["text"]
    return texts


def _legacy_fonts(pdf, font_texts: dict[str, str] | None = None) -> set[str]:
    """Fonts of a chapter holding Kruti Dev-encoded text: the named legacy families, plus
    fonts with meaningless subset names (TT6FAT00) whose text does not read as English."""
    legacy = set()
    for font, text in (font_texts or _font_texts(pdf)).items():
        if _LEGACY_FONT.search(font):
            legacy.add(font)
        elif not _KNOWN_FONT.search(font):
            share = _english_share(text)
            if share is not None and share < 0.5:
                legacy.add(font)
    return legacy


# A font whose codes are its glyph numbers in the standard TrueType order (glyph 3 is the
# space) reads "In the previous unit" as "IQ WKH SUHYLRXV XQLW": every character 29 low.
_GLYPH_SHIFT = 29


def unshift(text: str) -> str:
    return "".join(chr(ord(c) + _GLYPH_SHIFT) if 0x03 <= ord(c) <= 0x5d and c != " " else c
                   for c in text)


# three letters or more: two-letter ones come from geometry labels ("RQ" = on, "LQ" = in)
_FUNCTION_WORDS = {"the", "and", "are", "for", "with", "that", "this", "from", "which",
                   "was", "were", "has", "have", "not", "can", "also"}
_SHORT_FUNCTION_WORDS = {"of", "in", "to", "is", "on", "an", "as", "be", "by", "or", "at", "it"}


def _function_word_gain(text: str) -> int:
    """How many more of the commonest English words appear once the text is shifted back.
    A glyph-index font spells them "WKH", "RI", "DQG", "LQ", which no real text does; a
    vowel test is not enough, since capitals shift into lowercase strings that pass it
    (THE = "qeb", "2026" = "OMOS"). Only words with no lowercase letter count: in a
    capitalised word just the capital shifts ("What" = "that")."""
    words = [w for w in re.split(r"[\s\x03]+", text) if w and not re.search(r"[a-z]", w)]
    # between shifted spaces (\x03) a two-letter word is no label: "1DPH\x03RI\x03DOFRKRO"
    spaced = re.findall(r"(?<=\x03)[A-Z\\]{2}(?=\x03)", text)
    return (sum(unshift(w).strip(".,;:()") in _FUNCTION_WORDS for w in words)
            + sum(unshift(w) in _SHORT_FUNCTION_WORDS for w in spaced))


def glyph_index_fonts(pdf, font_texts: dict[str, str] | None = None) -> set[str]:
    """Fonts whose text shifted back gains the commonest English words: kech2 ch08, a
    legy2 ch03 table, and kech1 ch04, which mixes both encodings. Named Kruti Dev families
    are legacy text, never this."""
    out = set()
    for font, text in (font_texts or _font_texts(pdf)).items():
        if not _LEGACY_FONT.search(font) and _function_word_gain(text) >= 2:
            out.add(font)
    return out


_SHIFT_CONTROL = re.compile(r"[\x03-\x08\x0b\x0c\x0e-\x1f]")


def _shiftable(word: str) -> bool:
    """A word that may be shifted: it has letters, mostly not lowercase. Shifted text is
    capitals and punctuation ("WKH", "/HZLs" = Lewis), so a mostly lowercase word in the
    same font is plain ("(Why", "-elimination"), and so are bare digits ("0.142857")."""
    letters = re.findall(r"[A-Za-z]", word)
    return bool(letters) and 2 * sum(c.islower() for c in letters) <= len(letters)


def _unshift_span(text: str) -> str:
    """Shift back the words of a glyph-index font span that read better so. A span can mix
    both encodings ("tKHQ GUDZ" = then draw; unshift leaves b-z alone). Control characters
    are shifted digits, punctuation and spaces ("\x15\x18\x1b" = 258) and never plain
    text. Shifted capitals read as English too ("XQVKDUHG" = unshared), so a tie goes to
    the shifted reading when no b-z shows the words are plain."""
    if _SHIFT_CONTROL.search(text):
        return unshift(text)
    if re.search(r"[\u0900-\u097f]", text):
        return text
    parts = re.split(r"(\s+)", text)
    words = " ".join(w for w in parts if _shiftable(w))
    if not words:
        return text
    raw, shifted = _english_share(words) or 0, _english_share(unshift(words)) or 0
    if shifted > raw or (shifted and shifted == raw and not re.search(r"[b-z]", words)):
        return "".join(unshift(w) if _shiftable(w) else w for w in parts)
    return text


def unshifted_blocks(page, fonts: set[str]) -> list[tuple]:
    """page.get_text("blocks") with the shifted spans of glyph-index fonts shifted back."""
    out = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        lines = ["".join(_unshift_span(s["text"]) if s["font"] in fonts else s["text"]
                         for s in line["spans"]) for line in block.get("lines", [])]
        if lines:
            out.append((*block["bbox"], "\n".join(lines) + "\n"))
    return out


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
        font_texts = _font_texts(pdf)
        shifted = glyph_index_fonts(pdf, font_texts)
        raw = [("".join(b[4] for b in unshifted_blocks(page, shifted)) if shifted
                else page.get_text("text", sort=True)) for page in pdf]
        fonts = _legacy_fonts(pdf, font_texts) - shifted if indic else set()
        legacy = [_legacy_page(page, fonts) if fonts else None for page in pdf]
    # Fallback for legacy text in fonts without a telling name (subset names like TT771T00):
    # looks_like_krutidev needs common Hindi words, which short poems and Sanskrit pages
    # lack, so once any such page of the chapter is Kruti Dev, so is every page without
    # Devanagari. Pages whose fonts were recognised are never guessed at.
    unnamed = [t for t, conv in zip(raw, legacy) if conv is None]
    kruti_doc = indic and not any(legacy) and any(looks_like_krutidev(t) for t in unnamed)
    records = []
    for i, (text, converted) in enumerate(zip(raw, legacy), start=1):
        font = "glyph-index" if shifted else "unicode"
        if converted is not None:
            text, font = converted, "krutidev"
        elif indic and (looks_like_krutidev(text) or (kruti_doc and _low_devanagari(text))):
            text, font = krutidev_to_unicode(text), "krutidev"
        text = unicodedata.normalize("NFC", collapse_overprint(fix_symbol_font(text)))
        if indic:
            text = collapse_doubled_signs(text)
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


def pages_path(extracted_dir: Path, doc_id: str) -> Path:
    rel = Path(doc_id)
    return extracted_dir / rel.parent / f"{rel.name}.pages.jsonl"


def load_pages(extracted_dir: Path, doc_id: str) -> list[dict]:
    p = pages_path(extracted_dir, doc_id)
    return read_jsonl(p) if p.exists() else []


def pdf_page_for(extracted_dir: Path, doc_id: str, page: int) -> int | None:
    """The PDF page that prints page number `page`, so a teacher can be shown the page a
    citation names. A chunk's `pages` are printed numbers where the chapter had any and
    PDF numbers where it had none (`chunk._pieces`), so both have to be tried — and in
    that order, or a chapter whose printed 5 sits on PDF 7 would open at the wrong page."""
    records = load_pages(extracted_dir, doc_id)
    for r in records:
        if r.get("printed_page") == page:
            return r["pdf_page"]
    for r in records:
        if r.get("printed_page") is None and r["pdf_page"] == page:
            return r["pdf_page"]
    return None
