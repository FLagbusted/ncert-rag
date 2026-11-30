"""A printable worksheet and its answer key, as one PDF the teacher can take to the copier.

Paper is the destination: the answer on a screen is read once, the worksheet is handed to
forty students. So the questions come out on their own pages — the key starts on a fresh one
and can simply be kept back — each question followed by ruled space to write in, and the
book's own figure printed beneath the question that needs it.

The PDF is built with PyMuPDF's `Story`, which the project already depends on for reading
the books, and not by hand. The reason is Devanagari: `insert_text` writes glyphs in
codepoint order, so विज्ञान loses its pre-base ि and ह्रास loses its ra, while `Story`
shapes the text properly (measured on this box, both ways). A worksheet whose Hindi is
subtly wrong is worse than no worksheet, because the teacher photocopies it forty times
before anyone notices.

`Story` has no page-break control of its own, so items are placed one at a time and an item
that does not fit the space left on the page starts the next one instead of being sawn in
half. Nothing here touches the index or the model: it is a pure function of the spec the
browser posts, plus whatever the figure loader hands back.
"""
from __future__ import annotations

import io
from pathlib import Path

# Fontconfig's own answer on this box is Lohit; a school box may be built differently, so
# look for the usual packages in turn. Any Devanagari-capable TTF works — this list is only
# to avoid asking a teacher to configure a font path. `worksheet.font` in settings wins.
FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "/usr/share/fonts/truetype/Sahadeva/samanata.ttf",
    "/usr/share/fonts/truetype/fonts-deva-extra/kalimati.ttf",
    "/usr/share/fonts/truetype/Gargi/Gargi.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
)

A4 = (595, 842)                 # points; `pymupdf.paper_rect("a4")`
MARGIN = 48
GAP = 10                        # between one item and the next
MAX_ITEMS = 60                  # a worksheet, not a book: bounds the work one POST can ask
MAX_FIGURE_WIDTH = 300          # points, about 60% of the text column
MAX_FIGURE_HEIGHT = 340         # a whole-page figure fallback must not eat the page

CSS = """
body { font-family: deva, sans-serif; font-size: 10.5px; line-height: 1.45; color: #000 }
h1 { font-size: 15px; margin: 0 0 2px 0 }
.sub { font-size: 9px; color: #555; margin: 0 0 4px 0 }
.q { margin: 0 }
.n { font-weight: bold }
.rule { border-bottom: 1px solid #aaa; height: 17px; margin: 0 }
.cite { font-size: 8.5px; color: #555; margin: 2px 0 0 0 }
.cap { font-size: 8.5px; color: #555; margin: 1px 0 0 0 }
.a { margin: 0 0 2px 0 }
"""


def find_font(settings: dict | None = None) -> Path | None:
    """The Devanagari face to embed, or None if this box has none — in which case an
    English worksheet still prints and a Hindi one would print boxes, so the caller refuses
    rather than handing a teacher forty unreadable copies."""
    configured = (settings or {}).get("worksheet", {}).get("font")
    if configured:
        return Path(configured) if Path(configured).is_file() else None
    return next((Path(p) for p in FONT_CANDIDATES if Path(p).is_file()), None)


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _image_size(png: bytes) -> tuple[float, float]:
    """Width and height in points, scaled to fit the column and keep the aspect ratio."""
    w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    if not (w and h):                           # not a PNG header we understand
        return MAX_FIGURE_WIDTH, MAX_FIGURE_HEIGHT
    scale = min(MAX_FIGURE_WIDTH / w, MAX_FIGURE_HEIGHT / h, 1.0)
    return round(w * scale, 1), round(h * scale, 1)


def _question_html(n: int, item: dict, figures: dict[str, tuple[float, float]],
                   lines: int) -> str:
    parts = [f"<p class=q><span class=n>{n}.</span> {_esc(item['question'])}</p>"]
    for name, (w, h) in figures.items():
        parts.append(f"<p><img src='{name}' width={w} height={h}></p>")
    parts.extend(["<p class=rule> </p>"] * max(0, lines))
    return "".join(parts)


def _answer_html(n: int, item: dict) -> str:
    answer = item.get("answer") or "—"
    out = [f"<p class=a><span class=n>{n}.</span> {_esc(answer)}</p>"]
    for line in item.get("citations") or []:
        out.append(f"<p class=cite>{_esc(line)}</p>")
    return "".join(out)


class _Sheet:
    """A document being written page by page. `Story` flows text but knows nothing about
    what came before it on the page, so the cursor is kept here and each item is placed
    into the space that is actually left."""

    def __init__(self, archive, css: str):
        import pymupdf

        self._mu = pymupdf
        self.buffer = io.BytesIO()
        self.writer = pymupdf.DocumentWriter(self.buffer)
        self.archive, self.css = archive, css
        self.device = None
        self.y = MARGIN

    def _rect(self, top: float):
        return self._mu.Rect(MARGIN, top, A4[0] - MARGIN, A4[1] - MARGIN)

    def new_page(self) -> None:
        self.end_page()
        self.device = self.writer.begin_page(self._mu.Rect(0, 0, *A4))
        self.y = MARGIN

    def end_page(self) -> None:
        if self.device is not None:
            self.writer.end_page()
            self.device = None

    def _story(self, html: str):
        return self._mu.Story(html=f"<body>{html}</body>", user_css=self.css,
                              archive=self.archive)

    def natural_height(self, html: str) -> float:
        """What the block wants on an empty page. Asking `place` to fit it into the space
        that is left answers the wrong question: text it would report as overflowing, but a
        figure it quietly shrinks to whatever room there is and calls that a fit — which is
        how a worksheet ended up with a half-size diagram and no lines to write on."""
        _, filled = self._story(html).place(self._rect(MARGIN))
        return self._mu.Rect(filled).height

    def place(self, html: str, keep_together: bool = True) -> None:
        """Draw one block, starting a page if it would not fit whole on this one."""
        if self.device is None:
            self.new_page()
        if (keep_together and self.y > MARGIN
                and self.natural_height(html) > A4[1] - MARGIN - self.y):
            self.new_page()                     # it gets a whole page to itself instead
        story = self._story(html)
        more, filled = story.place(self._rect(self.y))
        story.draw(self.device)
        while more:                             # longer than a page: let it flow
            self.new_page()
            more, filled = story.place(self._rect(self.y))
            story.draw(self.device)
        self.y = self._mu.Rect(filled).y1 + GAP     # `place` hands back a plain tuple

    def close(self) -> bytes:
        self.end_page()
        self.writer.close()
        return self.buffer.getvalue()


def _stamp_footer(pdf: bytes, note: str) -> bytes:
    """Page numbers and the provenance line, added after layout because `Story` owns the
    flow and the footer belongs to the sheet of paper, not to the text."""
    import pymupdf

    with pymupdf.open("pdf", pdf) as doc:
        for n, page in enumerate(doc, 1):
            page.insert_text((MARGIN, A4[1] - 28), f"{note}  ·  page {n} of {doc.page_count}",
                             fontsize=7.5, color=(0.4, 0.4, 0.4))
        return doc.tobytes()


def build(spec: dict, crop=None, settings: dict | None = None) -> bytes:
    """`spec` is what the browser holds: a title and a list of items, each with the question
    as the teacher edited it, optionally the answer, its citations and figures. `crop` is
    called with (doc_id, number) and returns PNG bytes, or None if that figure cannot be
    rendered — a missing figure costs the worksheet a picture, never the whole PDF."""
    import pymupdf

    items = (spec.get("items") or [])[:MAX_ITEMS]
    if not items:
        raise ValueError("a worksheet needs at least one question")
    font = find_font(settings)
    if font is None:
        raise RuntimeError("no Devanagari font on this box; set worksheet.font in settings")

    archive = pymupdf.Archive()
    archive.add(font.read_bytes(), "deva.ttf")
    css = f"@font-face {{ font-family: deva; src: url(deva.ttf); }}{CSS}"

    lines = max(0, min(int(spec.get("lines", 4)), 20))
    sheet = _Sheet(archive, css)
    title = spec.get("title") or "Worksheet"
    subtitle = spec.get("subtitle") or ""
    sheet.place(f"<h1>{_esc(title)}</h1>"
                + (f"<p class=sub>{_esc(subtitle)}</p>" if subtitle else ""))

    for n, item in enumerate(items, 1):
        figures: dict[str, tuple[float, float]] = {}
        for i, fig in enumerate(item.get("figures") or []):
            png = crop(fig.get("doc_id"), fig.get("number")) if crop else None
            if not png:
                continue
            name = f"fig-{n}-{i}.png"
            archive.add(png, name)
            figures[name] = _image_size(png)
        sheet.place(_question_html(n, item, figures, lines))

    if spec.get("answer_key", True):
        sheet.new_page()                        # the key is kept back, so it starts clean
        sheet.place(f"<h1>{_esc(title)} — answer key</h1>"
                    "<p class=sub>Check every answer against the page it cites before use.</p>")
        for n, item in enumerate(items, 1):
            sheet.place(_answer_html(n, item), keep_together=False)

    return _stamp_footer(sheet.close(), "NCERT answers — verify against the cited page")
