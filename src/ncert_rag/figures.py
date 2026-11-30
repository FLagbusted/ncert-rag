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
_RULE_H = 0.25      # fraction of page width an unbroken run must span to be a rule
_RULE_V = 0.05      # same, of page height, for a vertical rule
_RULE_TOL = 5       # px: rules this far apart are the same edge
_FRAME_SIDES = 2    # vertical rules a ruled frame must stand on
_FRAME_GAP = 14     # px: a caption this close to a frame's edge is that frame's caption
_FRAME_MIN = 0.02   # fraction of the page a ruled frame must cover to be a figure
_HEAD_GAP = 6       # px: a line standing this close over a frame is its own heading
_HEAD_RISE = 20     # px: a heading is a line or two (40 pt), never a column of prose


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
    """`(mask, frames)`: the page's ink with the rules taken out, and the ruled frames
    those rules drew. The rules have to go before blobs are grouped -- a table's border
    links its every cell to the page -- but they are also the only honest evidence of
    where a table ends, so they are read off first (see `_ruled_frames`)."""
    import numpy as np
    import pymupdf

    pix = page.get_pixmap(matrix=pymupdf.Matrix(_ZOOM, _ZOOM), colorspace=pymupdf.csGRAY)
    grey = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ink = grey < _INK
    # read before the margins go: a table can begin inside the header band (Class 11
    # Accountancy ch. 7 p. 240 starts its table 74 pt down a 666 pt page)
    frames = _ruled_frames(ink)
    ink[: int(_HEADER * pix.height)] = False
    ink[int(_FOOTER * pix.height):] = False
    ink[_long_rows(ink, 0.35 * pix.width)] = False   # rules and banners link everything
    return ink, frames


def _runs(line, min_len: int):
    """Start and end of every unbroken run of at least `min_len` set pixels."""
    import numpy as np

    edges = np.diff(np.pad(line.astype(np.int8), 1))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    return [(a, b) for a, b in zip(starts, ends) if b - a >= min_len]


def _rules(ink, axis: int, min_len: int) -> list[tuple[int, int, int]]:
    """`(offset, from, to)` for each ruled line across `axis`, neighbouring rows or
    columns of the same extent merged into one (a rule is drawn 1-3 px thick).

    Which rows hold a long run is decided by one erosion over the whole page rather than
    by scanning every row in Python: a page is ~330 x 240 px, so the scan was 570 small
    numpy calls and cost more than rendering the page did. The exact run ends still come
    from `_runs`, but only for the handful of rows the erosion kept."""
    import numpy as np
    from scipy import ndimage

    lines = ink if axis == 0 else ink.T
    if min_len < 1 or min_len > lines.shape[1]:
        return []
    long_enough = ndimage.binary_erosion(
        lines, np.ones((1, min_len), bool), border_value=0).any(axis=1)
    found = [(i, a, b) for i in np.nonzero(long_enough)[0]
             for a, b in _runs(lines[i], min_len)]
    merged: list[tuple[int, int, int]] = []
    for off, a, b in found:
        for j, (poff, pa, pb) in enumerate(merged):
            if (off - poff <= _RULE_TOL and abs(a - pa) <= _RULE_TOL
                    and abs(b - pb) <= _RULE_TOL):
                merged[j] = (off, min(a, pa), max(b, pb))
                break
        else:
            merged.append((off, a, b))
    return merged


def _ruled_frames(ink) -> list[tuple[int, int, int, int]]:
    """Boxes drawn with rules: two horizontal rules of the same width standing on at
    least `_FRAME_SIDES` vertical ones.

    A table printed as a figure is made of text, and text is what bounds a figure, so
    the blob search blanks the whole first column and hands back a crop that begins
    mid-word -- Class 11 Accountancy Fig. 7.3 cropped `Basis of Difference` to
    `f Difference`. Nothing in the ink can say that text is part of the figure; the
    border can, and it is the one thing on the page drawn rather than typed."""
    h, w = ink.shape
    horizontals = _rules(ink, 0, int(_RULE_H * w))
    verticals = _rules(ink, 1, int(_RULE_V * h))
    frames = []
    for i, (y0, x0, x1) in enumerate(horizontals):
        for y1, bx0, bx1 in horizontals[i + 1:]:
            if (y1 - y0 < 2 * _RULE_TOL or abs(bx0 - x0) > _RULE_TOL
                    or abs(bx1 - x1) > _RULE_TOL):
                continue
            left, right = min(x0, bx0), max(x1, bx1)
            sides = sum(x0 - _RULE_TOL <= vx <= x1 + _RULE_TOL
                        and vy0 <= y0 + _RULE_TOL and vy1 >= y1 - _RULE_TOL
                        for vx, vy0, vy1 in verticals)
            if sides >= _FRAME_SIDES and (right - left) * (y1 - y0) >= _FRAME_MIN * h * w:
                frames.append((left, y0, right, y1))
    return frames


def _frame_heading(blocks, frame, shape, header_px: int) -> int:
    """Where a ruled frame's figure really starts: the heading standing on the rules.

    A table printed as a figure carries its title above the border -- `Trading and
    Profit and Loss Account of Ankit / for the year ended March 31, 2026`, with `Dr.`
    and `Cr.` at the ends of the second line -- so a crop that begins at the top rule
    hands back a ledger with no title and no sides. Absorbed one block at a time, so a
    heading set over two lines comes whole, and bounded twice: nothing whose bottom is
    inside the running-head band, and never more than `_HEAD_RISE` above the frame,
    which is what keeps `290 Accountancy` off the top of the crop."""
    x0, y0, x1, y1 = frame
    top = y0
    for _ in range(3):      # a heading of three lines in separate blocks is already rare
        for b in blocks:
            if _is_stop(b):         # running text, a section heading or another caption
                continue
            bx0, by0, bx1, by1 = _px(b[:4], shape)
            if by1 < header_px or min(bx1, x1) - max(bx0, x0) <= 0:
                continue
            if by0 < top <= by1 + _HEAD_GAP and y0 - by0 <= _HEAD_RISE:
                top = by0
    for b in blocks:    # never leave half a line of type in the crop
        if _is_stop(b):
            continue
        bx0, by0, bx1, by1 = _px(b[:4], shape)
        if by1 < header_px or min(bx1, x1) - max(bx0, x0) <= 0:
            continue
        # `_HEAD_RISE` cuts the heading of Class 11 Accountancy Fig. 8.6 between its two
        # lines, and the crop's padding then shows the bottom half of the first one.
        # A box that ends inside a line of type always looks like a mistake, whether or
        # not the line belonged to the figure, so take the whole line or none of it.
        # Measured against the PADDED edge, which is where the crop actually starts:
        # checking the unpadded one leaves `_PAD` of descenders behind.
        if by0 < top and by1 > top - _PAD * _ZOOM:
            top = by0
    return top


def _holds_text(frame, blocks, shape) -> bool:
    """Is this ruled box a table -- that is, is the thing inside it made of text?

    This is what keeps the rule to the case it was built for. A photograph is also a
    drawn rectangle, and its edges are read as rules just as a table's border is, so
    without this test the frame replaces a perfectly good ink search on every picture
    in the corpus: measured over 60 chapters, 36 of 200 boxes moved, and while three of
    them happened to improve, Class 12 History Fig. 6.16 was cut to the top sliver of a
    Mughal painting by a rule printed inside the painting itself. The ink search is
    defeated only when the figure's own content is text, which is the one thing a
    photograph never has inside it."""
    x0, y0, x1, y1 = frame
    for b in blocks:
        if not _is_stop(b):
            continue
        bx0, by0, bx1, by1 = _px(b[:4], shape)
        inside = max(0, min(bx1, x1) - max(bx0, x0)) * max(0, min(by1, y1) - max(by0, y0))
        if inside >= 0.8 * max(1, (bx1 - bx0) * (by1 - by0)):
            return True
    return False


def _frame_for(frames, cap_px, blocks, shape) -> tuple[int, int, int, int] | None:
    """The ruled table this caption belongs to: the one it sits just under, within the
    width of. A caption further away than `_FRAME_GAP` names something else.

    Only a frame ABOVE the caption counts. NCERT prints a caption under what it names,
    and the box below a caption is the next thing on the page -- on Class 12 History
    p. 12 it is a tinted `Matrilocal residence` note, which holds text and would
    otherwise pass `_holds_text` and be served as Fig. 6.8."""
    cx0, cy0, cx1, cy1 = cap_px
    best = None
    for x0, y0, x1, y1 in frames:
        if min(cx1, x1) - max(cx0, x0) <= 0:      # not over the caption at all
            continue
        if cy0 < y1 - _RULE_TOL:                  # the caption is inside it, or under it
            continue
        gap = cy0 - y1
        if gap <= _FRAME_GAP and (best is None or gap < best[0]):
            if _holds_text((x0, y0, x1, y1), blocks, shape):
                best = (gap, (x0, y0, x1, y1))
    return best[1] if best else None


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


def _figure_box(ink, frames, cap, blocks, page_rect) -> list[float]:
    """Blobs of ink touching the caption, on the nearer side of it, cut at a white gutter
    beyond which a neighbouring text panel starts -- unless the caption stands against a
    ruled frame, which says where the figure ends without having to guess from ink."""
    import numpy as np
    from scipy import ndimage

    mask = ink.copy()
    stops = [r for b in blocks if b[:4] != cap and _is_stop(b)
             for r in _stop_rects(b, mask.shape)]
    for x0, y0, x1, y1 in stops:
        mask[y0:y1, x0:x1] = False
    cx0, cy0, cx1, cy1 = _px(cap, mask.shape)
    frame = _frame_for(frames, (cx0, cy0, cx1, cy1), blocks, mask.shape)
    if frame is not None:
        top = _frame_heading(blocks, frame, mask.shape, int(_HEADER * mask.shape[0]))
        return _pt(min(frame[0], cx0), min(top, cy0),
                   max(frame[2], cx1), max(frame[3], cy1), page_rect)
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
    return _pt(x0, y0, x1, y1, page_rect)


_PAD = 4            # pt of white left around a crop


def _pt(x0, y0, x1, y1, page_rect) -> list[float]:
    """A pixel box back in points, padded, clipped to the page."""
    return [round(float(max(0.0, x0 / _ZOOM - _PAD)), 1),
            round(float(max(0.0, y0 / _ZOOM - _PAD)), 1),
            round(float(min(page_rect.width, x1 / _ZOOM + _PAD)), 1),
            round(float(min(page_rect.height, y1 / _ZOOM + _PAD)), 1)]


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
            seen, ink, frames = set(), None, []
            for b in blocks:
                m = _CAPTION.match(_clean(b[4]))
                if not m or m[2] in seen:
                    continue
                seen.add(m[2])
                if ink is None:
                    ink, frames = _ink(page)   # only pages with a caption are rendered
                figures.append({
                    "doc_id": doc.doc_id,
                    "pdf_page": page.number + 1,
                    "page": printed[page.number] or page.number + 1,
                    "number": m[2],
                    # caption_raw is the evidence: the corpus-wide Indic repair votes on
                    # the text the PDF gave, so `caption` is only ever derived from it
                    "caption": (caption := _clean(m[3])[:200]),
                    "caption_raw": caption,
                    "bbox": (box := _figure_box(ink, frames, b[:4], blocks, page.rect)),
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
