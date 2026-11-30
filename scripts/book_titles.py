"""Vote each book's printed title out of its running head or foot.

    python scripts/book_titles.py [tenant] [--all] [--code CODE] [--pages N]

A citation has to name its book (DECISIONS 59, `books.py`), and NCERT prints the book's
name in the running head or foot of one side of each spread, so a line that recurs across
a book's CHAPTERS is the title where a chapter's own name recurs only inside it. Two
things this has to get right, both learned the hard way:

1. **Score by distinct chapters, not by share of pages.** A correct title tops out near
   50% of pages, because the other side of the spread carries the chapter name, and
   scoring that way picked `jhss3` -> "संक्षेप में लिखें" and `kepy1` -> "Introduction".
2. **Decode the legacy font first.** More than half this corpus's Hindi books set the
   running foot in Walkman-Chanakya, so the foot reads `ekuo Hkwxksy osQ ewy fl¼kar` and
   a vote over the raw text layer sees nothing but `Reprint 2026-27`. That is why 52 books
   had no title: the vote was run on undecoded text, not because the page lacks one.

The running foot is printed on every page, so the vote reads only `--pages` of each
chapter (8 by default, spread through it, which covers both sides of several spreads),
and only the two margin bands of those. `get_text("dict")` costs 0.4-0.9 s on a Hindi
page here, 40x `get_text("blocks")`, because it carries every span's font -- so the
legacy font is looked up once per chapter with `get_page_fonts` instead of per span.

Output is a DRAFT. A title is only as good as the printed page, so read the candidates
before copying them into `books.py` -- the script cannot tell a title from a section
heading that happens to run throughout, and it prints the runners-up so you can see when
the margin is thin.
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pymupdf  # noqa: E402

from ncert_rag.books import BOOK_TITLES  # noqa: E402
from ncert_rag.extract import _low_devanagari, collapse_doubled_signs  # noqa: E402
from ncert_rag.krutidev import krutidev_to_unicode, looks_like_krutidev  # noqa: E402

LEGACY_FONT = re.compile(r"walkman|kruti|chanakya|devlys", re.I)
MARGIN = 0.12            # fraction of page height searched at each edge
# Boilerplate the press prints on every page, and the page number itself.
NOISE = re.compile(
    r"^(reprint\s*\d{4}[-–]\d{2}|rationalised\s*\d{4}[-–]\d{2}|\d{1,4}|[ivxlc]{1,6}|"
    r"[०-९]{1,4})$",
    re.I,
)
# Headings that recur through a whole book and are not its name.
BLOCKLIST = {
    "exercises", "exercise", "summary", "questions", "activity", "glossary", "notes",
    "अभ्यास", "प्रश्न", "सारांश", "अध्याय", "क्रियाकलाप", "शब्दावली", "पाठ",
    "संक्षेप में लिखें", "introduction", "अभ्यासः", "अभ्यास:",
}


def _foot_and_head(page: pymupdf.Page, legacy: bool) -> list[str]:
    """Every distinct line printed in this page's top or bottom margin, decoded."""
    w, h = page.rect.width, page.rect.height
    out = []
    for band in (pymupdf.Rect(0, 0, w, h * MARGIN),
                 pymupdf.Rect(0, h * (1 - MARGIN), w, h)):
        for block in page.get_text("blocks", clip=band):
            for text in str(block[4]).splitlines():
                if legacy and (looks_like_krutidev(text) or _low_devanagari(text)):
                    text = krutidev_to_unicode(text)
                text = collapse_doubled_signs(re.sub(r"\s+", " ", text)).strip(" .,|-–—:;")
                if 2 < len(text) <= 80 and not NOISE.match(text):
                    out.append(text)
    return out


def vote(book_dir: Path, per_chapter: int) -> tuple[list[tuple[str, int, int]], int]:
    """(candidate, chapters it appears in, pages it appears on) ranked, and chapter count."""
    chapters = sorted(book_dir.glob("ch*.pdf"))
    in_chapters: dict[str, set[int]] = defaultdict(set)
    on_pages: dict[str, int] = defaultdict(int)
    for n, pdf in enumerate(chapters):
        with pymupdf.open(pdf) as doc:
            step = max(1, len(doc) // per_chapter)
            legacy = any(LEGACY_FONT.search(f[3] or "")
                         for i in range(len(doc)) for f in doc.get_page_fonts(i))
            for page in (doc[i] for i in range(0, len(doc), step)):
                for text in set(_foot_and_head(page, legacy)):  # fake bold prints 5x
                    if text.casefold() in BLOCKLIST:
                        continue
                    in_chapters[text].add(n)
                    on_pages[text] += 1
    ranked = sorted(((t, len(c), on_pages[t]) for t, c in in_chapters.items()),
                    key=lambda r: (-r[1], -r[2], r[0]))
    return ranked, len(chapters)


def main() -> int:
    args = sys.argv[1:]
    want_all = "--all" in args
    args = [a for a in args if a != "--all"]
    per_chapter = 8
    if "--pages" in args:
        i = args.index("--pages")
        per_chapter = int(args[i + 1])
        del args[i:i + 2]
    only = None
    if "--code" in args:
        i = args.index("--code")
        only = args[i + 1]
        del args[i:i + 2]
    tenant = args[0] if args else "dev"

    root = Path(f"data/tenants/{tenant}/sources/ncert")
    if not root.is_dir():
        print(f"no such tenant sources: {root}", file=sys.stderr)
        return 2

    resolved = unresolved = 0
    for book_dir in sorted(root.glob("class*/*/*/*_*")):
        code = book_dir.name.rsplit("_", 1)[0]
        if only and code != only:
            continue
        if not want_all and not only and code in BOOK_TITLES:
            continue
        ranked, n_ch = vote(book_dir, per_chapter)
        best = ranked[0] if ranked else None
        # A title has to appear in most of the book's chapters.
        ok = best and (best[1] >= max(2, round(n_ch * 0.8)))
        mark = "  " if ok else "??"
        resolved += bool(ok)
        unresolved += not ok
        known = BOOK_TITLES.get(code)
        print(f"{mark} {code:12s} {n_ch:2d} ch"
              + (f"   [books.py: {known}]" if known else ""))
        for text, chs, pages in ranked[:3]:
            print(f"     {chs:2d}/{n_ch} ch, {pages:3d} pp  {text}")
        if not ranked:
            print("     (no recurring line in either margin -- read the printed cover)")
    print(f"\ndrafted {resolved}, needs the printed page {unresolved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
