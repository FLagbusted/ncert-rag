"""Figure index: where each captioned figure sits in its chapter PDF. Only the page, box
and caption are stored (~200 bytes a figure); the picture is cropped from the PDF when it
is asked for, so the index costs no image storage.

A figure is found from its caption ("Figure 5.1 ...", "Fig. 2.3:", "चित्र 4.2"). The page is
rendered small in grey and its ink grouped into blobs; the figure is the blob(s) touching
the caption, on one side of it, with running text, other captions, the page header/footer
and the faint NCERT watermark blanked out first. Reading the vector paths instead is far
too slow: one biology page draws a micrograph as 1.6 million dots.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .extract import (_low_devanagari, _unshift_span, fill_printed_pages, fix_symbol_font,
                      glyph_index_fonts, guess_printed_page)
from .krutidev import krutidev_to_unicode, looks_like_krutidev
from .paths import SourceDoc

# number group: "5.1", "2.1(a)" (sub-figures have their own captions)
_CAPTION = re.compile(
    r"^(Fig\.?|Figure|FIGURE|चित्र)\s*(\d{1,2}(?:\.\d{1,2}){1,2}(?:\([a-z]\))?)\s*[:.–—-]?\s*(.*)$", re.S)
# fake-bold text is printed several times over: "Figure 5.2 Figure 5.2 Figure 5.2"
_REPEAT = re.compile(r"(\S.{2,40}?)(?:\s*\1){1,6}")
_BODY_WORDS = 12    # a block this long is running text, not a figure label
_ZOOM = 0.5         # render scale: 1 px = 2 pt
_INK = 215          # grey level: darker is ink; the watermark and tinted panels are lighter
_GAP = 8            # px: parts of one figure lie at most this far apart (16 pt)
_HEADER, _FOOTER = 0.12, 0.93   # page-height fractions: running header / footer art
_WHOLE_PAGE = 0.55  # box/page area above which the figure is shown as the whole page
_LINE_GAP = 12      # pt: lines this close belong to one wall of text
_SENTENCE_WORDS = 5  # words in ONE line: fewer is a figure's own label, not prose
_FAR_GAP = 32       # px: second reach (64 pt up or down) when nothing touches the caption


def _blocks(page, shifted: set[str]) -> list[tuple]:
    """Text blocks as `(x0, y0, x1, y1, text, lines)`, `lines` being the block's own lines
    as `(x0, y0, x1, y1, text)`, with the spans of glyph-index fonts shifted back.

    A block's rectangle is the union of its lines, so a paragraph that wraps around a
    figure claims the figure's column as well: on the first page of Class 10 Science
    ch. 10, the paragraph beside the eye runs to x=287 pt against the diagram and to
    x=414 pt below it, and the block says 414 for every line. The lines claim only the
    text, which is what a figure's ink has to keep out of."""
    out = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        lines = block.get("lines", [])
        if not lines:   # an image block: no text to bound a figure with
            continue
        texts = ["".join(_unshift_span(s["text"]) if s["font"] in shifted else s["text"]
                         for s in line["spans"]) for line in lines]
        out.append((*block["bbox"], "\n".join(texts) + "\n",
                    [(*line["bbox"], t) for line, t in zip(lines, texts)]))
    return out


def _clean(text: str) -> str:
    return _REPEAT.sub(r"\1", re.sub(r"\s+", " ", text)).strip()


_SECTION = re.compile(r"^\d{1,2}(\.\d{1,2}){1,3}\s+\S")   # "1.4.1 Additivity of charges"


def _is_body(block) -> bool:
    return len(block[4].split()) >= _BODY_WORDS and not _CAPTION.match(_clean(block[4]))


def _is_stop(block) -> bool:
    """Running text, section headings and captions bound a figure."""
    text = _clean(block[4])
    return _is_body(block) or bool(_CAPTION.match(text)) or bool(_SECTION.match(text))


def _stop_rects(block, shape) -> list[tuple[int, int, int, int]]:
    """The pixel rectangles one stop block denies a figure: its lines, each grown down to
    meet the next, so a column of text stays one solid wall and the dilation cannot creep
    between the lines, while the gutter beside a short line stays free."""
    lines = sorted(block[5] or [block[:4]], key=lambda r: r[1])
    rects = []
    for line, below in zip(lines, lines[1:] + [None]):
        y1 = line[3]
        if (below and 0 <= below[1] - line[3] < _LINE_GAP
                and min(line[2], below[2]) > max(line[0], below[0])):
            y1 = below[1]
        rects.append(_px((line[0], line[1], line[2], y1), shape))
    return rects


def _ink(page):
    import numpy as np
    import pymupdf

    pix = page.get_pixmap(matrix=pymupdf.Matrix(_ZOOM, _ZOOM), colorspace=pymupdf.csGRAY)
    grey = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ink = grey < _INK
    ink[: int(_HEADER * pix.height)] = False
    ink[int(_FOOTER * pix.height):] = False
    ink[_long_rows(ink, 0.35 * pix.width)] = False   # rules and banners link everything
    return ink


def _long_rows(ink, min_run: float, max_height: int = 6):
    """Thin bands (at most `max_height` rows) whose rows each hold an unbroken run of ink
    at least `min_run` pixels long: rules and banner bars. Taller bands are photos."""
    import numpy as np

    padded = np.pad(ink, ((0, 0), (1, 1))).astype(np.int8)
    edges = np.diff(padded, axis=1)
    rows = np.zeros(ink.shape[0], bool)
    for r in np.nonzero(ink.sum(axis=1) >= min_run)[0]:
        starts, ends = np.nonzero(edges[r] == 1)[0], np.nonzero(edges[r] == -1)[0]
        rows[r] = ((ends - starts) >= min_run).any()
    out = np.zeros_like(rows)
    r = 0
    while r < len(rows):
        if rows[r]:
            end = r
            while end < len(rows) and rows[end]:
                end += 1
            if end - r <= max_height:
                out[r:end] = True
            r = end
        else:
            r += 1
    return out


def _px(r, shape) -> tuple[int, int, int, int]:
    h, w = shape
    return (max(0, int(r[0] * _ZOOM)), max(0, int(r[1] * _ZOOM)),
            min(w, int(r[2] * _ZOOM) + 1), min(h, int(r[3] * _ZOOM) + 1))


def _beside_each_other(lines) -> bool:
    """Do these lines stand side by side rather than stack into a column?

    pymupdf returns text printed at opposite ends of a figure as ONE block: the two
    `Platinized Pt electrode` labels under Class 12 Chemistry Fig. 2.4 are 240 pt apart
    and come back as a single six-word block. Nothing that shares a column is treated
    this way, so a paragraph, a bullet list and an overprinted running head are all
    still judged on the whole block."""
    if len(lines) < 2:
        return False
    spans = sorted((line[0], line[2]) for line in lines)
    end = spans[0][1]
    for sx0, sx1 in spans[1:]:
        if sx0 < end:       # two lines share a column: prose, not a row of labels
            return False
        end = max(end, sx1)
    return True


def _sentence_text(blocks, x0: int, x1: int, y0: int, y1: int, shape) -> bool:
    """Is there sentence-like text (not a figure label) centred in this pixel range?

    A block of labels pymupdf merged out of separate ends of a figure is counted line by
    line, because there the word count and the geometry have to describe the same thing:
    six words spread over two three-word labels read as a sentence and denied Fig. 2.4
    the column its two cells stand in, leaving a crop of the caption alone. Everything
    else is counted on the block, as before -- including a running head the book prints
    in fake bold, whose five overprinted copies of four words are what bounds a figure
    against the decorated margin of a geography page."""
    for b in blocks:
        if _CAPTION.match(_clean(b[4])):
            continue
        lines = b[5] or [(*b[:4], b[4])]
        by_line = _beside_each_other(lines)
        if not by_line and len(b[4].split()) < _SENTENCE_WORDS:
            continue
        for line in lines:   # by line: a wrapped block is centred nowhere
            if by_line and len(line[4].split()) < _SENTENCE_WORDS:
                continue
            bx0, by0, bx1, by1 = _px(line, shape)
            if x0 <= (bx0 + bx1) // 2 < x1 and by1 > y0 and by0 < y1:
                return True
    return False


def _attached(mask, stops, cap_px, gap: int, reach: int | None = None):
    """Pixels of `mask` joined to the caption when ink within `gap` is treated as one
    figure. Stop rectangles are holes: the search never bridges across running text.

    `reach` makes the join vertical: ink that far above or below counts as the same
    figure, while sideways it still has to be within `gap`. A caption sits over or under
    what it names, never across the gutter from it."""
    import numpy as np
    from scipy import ndimage

    joined = ndimage.binary_dilation(
        mask, np.ones((2 * (reach or gap) + 1, 2 * gap + 1), bool))
    for x0, y0, x1, y1 in stops:    # joining ink never bridges across them
        joined[y0:y1, x0:x1] = False
    labels, _ = ndimage.label(joined)
    cx0, cy0, cx1, cy1 = cap_px
    seed = set(np.unique(labels[cy0:cy1, cx0:cx1])) - {0}
    return np.nonzero(mask & np.isin(labels, list(seed)))


def _reaches_past(ys, xs, cap_px) -> bool:
    """Did the search find anything that is not the caption's own type?"""
    cx0, cy0, cx1, cy1 = cap_px
    return bool(len(ys)) and bool((
        (xs < cx0) | (xs >= cx1) | (ys < cy0) | (ys >= cy1)).any())


def _figure_box(ink, cap, blocks, page_rect) -> list[float]:
    """Blobs of ink touching the caption, on the nearer side of it, cut at a white gutter
    beyond which a neighbouring text panel starts."""
    import numpy as np
    from scipy import ndimage

    mask = ink.copy()
    stops = [r for b in blocks if b[:4] != cap and _is_stop(b)
             for r in _stop_rects(b, mask.shape)]
    for x0, y0, x1, y1 in stops:
        mask[y0:y1, x0:x1] = False
    cx0, cy0, cx1, cy1 = _px(cap, mask.shape)
    mask[cy0:cy1, cx0:cx1] = True   # the caption seeds the search
    ys, xs = _attached(mask, stops, (cx0, cy0, cx1, cy1), _GAP)
    if not _reaches_past(ys, xs, (cx0, cy0, cx1, cy1)):
        # Nothing within reach of the caption: Class 11 Physics prints `Fig. 6.20 (b)`
        # half an inch under the rod it names, and a crop of the caption alone is no use
        # to anyone. Reach further, once, rather than hand back a strip of type. Running
        # text still stops the search, so the further reach crosses white paper only.
        far_ys, far_xs = _attached(mask, stops, (cx0, cy0, cx1, cy1), _GAP, reach=_FAR_GAP)
        if _reaches_past(far_ys, far_xs, (cx0, cy0, cx1, cy1)):
            ys, xs = far_ys, far_xs
    above, below = ys < cy0 - 1, ys >= cy1 + 1
    if above.any() or below.any():
        # the figure is on the side with more drawn (non-text) ink; NCERT captions sit
        # under their figures, so "above" wins unless "below" clearly has more
        text = np.zeros(mask.shape, bool)
        for b in blocks:
            for x0, y0, x1, y1 in _stop_rects(b, mask.shape):
                text[y0:y1, x0:x1] = True
        drawn = ~text[ys, xs]
        keep = ~below if (drawn & above).sum() * 1.5 >= (drawn & below).sum() else ~above
        ys, xs = ys[keep], xs[keep]
    if not len(ys):
        return [round(v, 1) for v in cap]
    # white gutters split the region into column segments; drop segments holding running
    # text (a side panel), keeping the caption's segment and figure parts next to it
    lo, hi = min(xs.min(), cx0), max(xs.max() + 1, cx1)
    used = np.zeros(hi - lo, bool)
    used[xs - lo] = True
    used[cx0 - lo:cx1 - lo] = True
    segments, start_x = [], None
    for i, u in enumerate(np.append(used, False)):
        if u and start_x is None:
            start_x = i
        elif not u and start_x is not None:
            segments.append([start_x + lo, i + lo])
            start_x = None
    merged = [segments[0]]
    for s0, s1 in segments[1:]:   # gaps narrower than 4 px (8 pt) are not gutters
        if s0 - merged[-1][1] < 4:
            merged[-1][1] = s1
        else:
            merged.append([s0, s1])
    y_lo, y_hi = ys.min(), ys.max() + 1
    home = [i for i, (s0, s1) in enumerate(merged) if s0 < cx1 and s1 > cx0]
    first, last = home[0], home[-1]
    while first > 0 and not _sentence_text(blocks, *merged[first - 1], y_lo, y_hi, mask.shape):
        first -= 1
    while last < len(merged) - 1 and not _sentence_text(blocks, *merged[last + 1], y_lo, y_hi, mask.shape):
        last += 1
    x_lo, x_hi = merged[first][0], merged[last][1]
    keep = (xs >= x_lo) & (xs < x_hi)
    ys, xs = ys[keep], xs[keep]
    x0, y0 = min(xs.min(), cx0), min(ys.min(), cy0)
    x1, y1 = max(xs.max() + 1, cx1), max(ys.max() + 1, cy1)
    pad = 4
    return [round(float(max(0.0, x0 / _ZOOM - pad)), 1), round(float(max(0.0, y0 / _ZOOM - pad)), 1),
            round(float(min(page_rect.width, x1 / _ZOOM + pad)), 1),
            round(float(min(page_rect.height, y1 / _ZOOM + pad)), 1)]


def extract_figures(pdf_path: Path, doc: SourceDoc) -> list[dict]:
    import pymupdf

    indic = doc.medium in ("hindi", "sanskrit")
    figures = []
    with pymupdf.open(pdf_path) as pdf:
        shifted = glyph_index_fonts(pdf)
        texts = [fix_symbol_font(p.get_text("text", sort=True)) for p in pdf]
        kruti_doc = indic and any(looks_like_krutidev(t) for t in texts)
        # the same printed page numbers as the chunks, so figures match cited pages
        printed = [r["printed_page"] for r in fill_printed_pages(
            [{"pdf_page": i, "printed_page": guess_printed_page(t)} for i, t in enumerate(texts, 1)])]
        for page, text in zip(pdf, texts):
            kruti = indic and (looks_like_krutidev(text) or (kruti_doc and _low_devanagari(text)))
            blocks = []
            for b in _blocks(page, shifted):
                t = fix_symbol_font(b[4])
                blocks.append((*b[:4], krutidev_to_unicode(t) if kruti else t, b[5]))
            seen, ink = set(), None
            for b in blocks:
                m = _CAPTION.match(_clean(b[4]))
                if not m or m[2] in seen:
                    continue
                seen.add(m[2])
                if ink is None:
                    ink = _ink(page)   # only pages with a caption are rendered
                figures.append({
                    "doc_id": doc.doc_id,
                    "pdf_page": page.number + 1,
                    "page": printed[page.number] or page.number + 1,
                    "number": m[2],
                    # caption_raw is the evidence: the corpus-wide Indic repair votes on
                    # the text the PDF gave, so `caption` is only ever derived from it
                    "caption": (caption := _clean(m[3])[:200]),
                    "caption_raw": caption,
                    "bbox": (box := _figure_box(ink, b[:4], blocks, page.rect)),
                    # a box this big means the figure could not be told apart from the
                    # page: show the whole page rather than a misleading crop
                    "whole_page": bool((box[2] - box[0]) * (box[3] - box[1])
                                       > _WHOLE_PAGE * page.rect.width * page.rect.height),
                })
    return figures


def figures_path(figures_dir: Path, doc_id: str) -> Path:
    rel = Path(doc_id)
    return figures_dir / rel.parent / f"{rel.name}.figures.jsonl"


def write_figures(figures: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(f, ensure_ascii=False) + "\n" for f in figures),
                        encoding="utf-8")


def load_figures(figures_dir: Path, doc_id: str) -> list[dict]:
    p = figures_path(figures_dir, doc_id)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


_FIG_REF = re.compile(r"\b(?:Fig(?:ure)?s?\.?|चित्र)\s*(\d{1,2}(?:\.\d{1,2}){1,2})")


# question words that say "a figure, please" rather than which figure
_ASK_WORDS = {"draw", "show", "diagram", "labelled", "label", "explain", "describe", "with",
              "what", "which", "their", "parts", "help", "neat",
              "चित्र", "आरेख", "बनाइए", "खींचिए", "नामांकित", "समझाइए", "दर्शाइए", "वर्णन",
              "कीजिए", "लिखिए", "बताइए", "दीजिए", "क्या", "कैसे", "किसे", "सहित",
              "निम्नलिखित"}

# A Devanagari matra is a combining mark, which `\w` does not match, so `\w+` cuts every
# Hindi word into pieces at its vowel signs — मानव comes back as म and नव — and none of
# the pieces survive the length test below. Marks are matched here with the letters, but
# not the danda (U+0964) or double danda, which end a sentence.
_WORD = re.compile(r"[\wऀ-ॣ०-ॿ]+")


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 3} - _ASK_WORDS


def caption_overlap(figure: dict, question: str) -> int:
    """Content words the figure's caption shares with the question."""
    return len(_content_words(question) & _content_words(figure["caption"]))


def overlap_needed(question: str) -> int:
    """How many shared content words make a caption worth offering for this question.

    Two, normally, because one is nearly free: "Draw a sectional view of the human heart"
    was illustrated with "Endocrine glands in human beings" and "The human eye" on the
    strength of the word *human* (change 25).

    But a question whose whole content is one word can never reach two, and was therefore
    never offered a figure at all. `हृदय का नामांकित चित्र बनाइए।` is हृदय and three words
    asking for a drawing; Fig. 5.10 `मानव हृदय का व्यवस्थात्मक काट दृश्य` -- the sectional
    view of the heart, exactly what was asked for -- scored 1 and was dropped, in both
    languages' prompts and every repeat. One shared word out of one asked is the whole
    question, not a coincidence; one out of four is a coincidence.
    """
    return max(1, min(2, len(_content_words(question))))


def figures_for_hits(figures_dir: Path, hits: list[dict], limit: int = 4,
                     question: str | None = None) -> list[dict]:
    """Figures a reader of these passages would look at: those the passage text refers to
    ("see Fig. 5.1"), then any other figure printed on the cited pages. Given the question,
    figures whose caption shares its words come first, and a figure elsewhere in a cited
    chapter is added when its caption shares at least two of them (the dipole figure a page
    after the dipole passage)."""
    out, seen = [], set()
    asked = _content_words(question or "")
    overlap = lambda f: len(asked & _content_words(f["caption"]))
    need = overlap_needed(question or "")
    for pass_ in ("ref", "page", "chapter"):
        for h in hits:
            doc_id = h["chunk_id"].split("#")[0]
            refs = set(_FIG_REF.findall(h.get("text", "")))
            for f in load_figures(figures_dir, doc_id):
                key = (doc_id, f["number"])
                if key in seen:
                    continue
                if (f["number"].split("(")[0] in refs if pass_ == "ref" else
                        f["page"] in h.get("pages", []) if pass_ == "page"
                        else overlap(f) >= need):
                    seen.add(key)
                    out.append({**f, "hit": h})
    out.sort(key=overlap, reverse=True)   # stable: ties keep the order above
    return out[:limit]


def render_figure(pdf_path: Path, fig: dict, zoom: float = 2.0) -> bytes:
    """PNG crop of one figure, rendered from the source PDF on demand."""
    import pymupdf

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[fig["pdf_page"] - 1]
        clip = page.rect if fig.get("whole_page") else pymupdf.Rect(fig["bbox"])
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip).tobytes("png")


def render_page(pdf_path: Path, pdf_page: int, zoom: float = 1.5) -> bytes:
    """PNG of one whole page, for a teacher checking an answer against the printed book.
    A citation is only worth as much as the page behind it is easy to reach, and a figure
    crop is not enough: the claim being checked is usually in the prose around it."""
    import pymupdf

    with pymupdf.open(pdf_path) as pdf:
        if not 1 <= pdf_page <= pdf.page_count:
            raise ValueError(f"page {pdf_page} is outside this chapter")
        return pdf[pdf_page - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
