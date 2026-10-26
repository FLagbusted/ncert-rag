"""Map a folder of PDFs downloaded from ncert.nic.in (raw names like `kech201.pdf`) into
the tenant layout `ncert/class<NN>/<medium>/<subject>/<book_code>_<edition>/ch<NN>.pdf`.

NCERT file names: <class letter><book code><part><chapter|suffix>.pdf
  class letter  i=9, j=10, k=11, l=12
  book code     medium letter (e/h) + subject code, e.g. "esc" = English-medium science
  suffix        ps=prelims, an=answers, a1/a2=appendix, sm=supplement, cc=cover (all skipped)
Part-2 books continue the chapter numbers of part 1 (kech201 is Unit 7), so the real
chapter number is read from the first chapter's opening page.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

CLASS_LETTER = {"i": 9, "j": 10, "k": 11, "l": 12}
# the optional digit covers codes like "sanskritr2" (isanskritr2101.pdf)
_NAME = re.compile(r"^(?P<cls>[ijkl])(?P<code>[a-z]+?\d??)(?P<part>\d)(?P<ch>\d{2})\.pdf$")
# any ncert.nic.in file name, including the skipped prelims/answers/appendix files
_RAW = re.compile(r"^[ijkl][a-z]+\d*[a-z0-9]{2}\.pdf$")
_EDITION = re.compile(r"Reprint\s+(\d{4}-\d{2})")
_WORDS = ("one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()
_CHAPTER_NO = re.compile(r"\b(?:CHAPTER|Chapter|UNIT|Unit)\s+(\d{1,2}|[A-Za-z]+)\b")

# book code -> (medium, subject). Language books use the language as the medium.
BOOKS = {
    "esc": ("english", "science"), "hsc": ("hindi", "science"),
    "emh": ("english", "maths"), "hmh": ("hindi", "maths"),
    "ess": ("english", "social-science"), "est": ("english", "social-science"),
    "hss": ("hindi", "social-science"), "hst": ("hindi", "social-science"),
    "ebo": ("english", "biology"), "hbo": ("hindi", "biology"),
    "ech": ("english", "chemistry"), "hch": ("hindi", "chemistry"),
    "eph": ("english", "physics"), "hph": ("hindi", "physics"),
    # English language: Beehive, Moments, Hornbill, Snapshots, Flamingo, Vistas
    "ebe": ("english", "english"), "emo": ("english", "english"),
    "ehb": ("english", "english"), "esp": ("english", "english"),
    "efl": ("english", "english"), "evt": ("english", "english"),
    # Hindi language: Kshitij, Kritika, Sparsh, Sanchayan, Aroh, Vitan, Antra, Antral, (new) ga
    "hks": ("hindi", "hindi"), "hkr": ("hindi", "hindi"), "hsp": ("hindi", "hindi"),
    "hsy": ("hindi", "hindi"), "har": ("hindi", "hindi"), "hvt": ("hindi", "hindi"),
    "han": ("hindi", "hindi"), "hat": ("hindi", "hindi"), "hga": ("hindi", "hindi"),
    # English: First Flight, Footprints, Words and Expressions, Woven Words, Kaleidoscope
    "eff": ("english", "english"), "efp": ("english", "english"),
    "ewe": ("english", "english"), "eww": ("english", "english"),
    "ekl": ("english", "english"),
    # Sanskrit: Shemushi (2026 reader / class 10), Vyakaranavithi, Abhyaswaan Bhav,
    # Bhaswati, Shaswati
    "hsh": ("sanskrit", "sanskrit"), "sanskritr2": ("sanskrit", "sanskrit"),
    "hsk": ("sanskrit", "sanskrit"), "hva": ("sanskrit", "sanskrit"),
    "sab": ("sanskrit", "sanskrit"),
    "eac": ("english", "accountancy"), "hac": ("hindi", "accountancy"),
    "eca": ("english", "accountancy"),
    "ebs": ("english", "business-studies"), "hbs": ("hindi", "business-studies"),
    "eec": ("english", "economics"), "hec": ("hindi", "economics"),
    "egy": ("english", "geography"), "hgy": ("hindi", "geography"),
    "ehs": ("english", "history"), "hhs": ("hindi", "history"),
    "eps": ("english", "political-science"), "hps": ("hindi", "political-science"),
    "epy": ("english", "psychology"), "hpy": ("hindi", "psychology"),
    "esy": ("english", "sociology"),
    "ehe": ("english", "home-science"), "hhe": ("hindi", "home-science"),
    "ehh": ("hindi", "home-science"),  # Manav Paristhitiki, class 12 (sic: "e" code)
    "ebt": ("english", "biotechnology"), "ecs": ("english", "computer-science"),
    "eip": ("english", "informatics-practices"),
}
# Codes that mean something else in classes 11-12: Statistics for Economics / Sankhyiki
# (class 9 "est" is social science), Sociology (class 10 "hsy" is Sanchayan)
SENIOR_BOOKS = {
    "est": ("english", "economics"), "hst": ("hindi", "economics"),
    "hsy": ("hindi", "sociology"),
}


def book_subject(cls_letter: str, code: str) -> tuple[str, str] | None:
    if cls_letter in "kl" and code in SENIOR_BOOKS:
        return SENIOR_BOOKS[code]
    return BOOKS.get(code)

# Part-2/3 books whose chapter number detect_chapter cannot read (drawn as artwork, Kruti
# Dev text, "Theme FIVE") or misreads; checked against each book's first page
KNOWN_OFFSETS = {
    "iemh2": 8,
    "khch2": 6, "khph2": 7,
    "lech2": 5, "lhch2": 5, "lhmh2": 6, "lhph2": 8,
    "lehs2": 4, "lhhs2": 4, "lehs3": 8, "lhhs3": 8,  # Themes in Indian History II, III
    "kehe2": 7, "khhe2": 7, "lehe2": 7, "lehh2": 7,  # Human Ecology part II
    # separate books that restart at chapter 1
    **dict.fromkeys("jess2 jess3 jess4 jhss2 jhss3 jhss4 jewe2 keac2 khac2 leac2 lhac2 "
                    "kegy2 khgy2 khgy3 legy3 lhgy2 lhgy3 khps2 leps2 lhps2 khsy2 lesy2 "
                    "lhsy2 lhec2 khsk2 lhsk2".split(), 0),
}


def _first_page_text(pdf: Path) -> str:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        return doc[0].get_text("text", sort=True) if len(doc) else ""


def detect_chapter(text: str) -> int | None:
    """'CHAPTER EIGHT', 'UNIT 7', 'Chapter 1', or a bare number on one of the first lines."""
    m = _CHAPTER_NO.search(text)
    if m:
        tok = m.group(1)
        if tok.isdigit():
            return int(tok)
        if tok.lower() in _WORDS:
            return _WORDS.index(tok.lower()) + 1
    for line in [l.strip() for l in text.splitlines() if l.strip()][:5]:
        if line.isdigit() and 0 < int(line) <= 30:
            return int(line)
    return None


def plan_import(dataset: Path, default_edition: str = "2026-27") -> tuple[list[tuple[Path, str]], list[str]]:
    """Return ([(source_pdf, relative_target_path)], notes)."""
    books: dict[tuple[str, str, str], list[tuple[int, Path]]] = {}
    notes = []
    for pdf in sorted(dataset.rglob("*.pdf")):
        m = _NAME.match(pdf.name)
        if not m:
            if not _RAW.match(pdf.name):
                notes.append(f"not an ncert.nic.in chapter file, skipped: {pdf} "
                             "(use scripts/fetch_ncert.py)")
            continue  # prelims, answers, appendices, supplements
        if book_subject(m["cls"], m["code"]) is None:
            notes.append(f"unknown book code {m['code']!r}: {pdf}")
            continue
        books.setdefault((m["cls"], m["code"], m["part"]), []).append((int(m["ch"]), pdf))

    plan = []
    for (cls_letter, code, part), files in sorted(books.items()):
        files.sort()
        medium, subject = book_subject(cls_letter, code)
        book_code = f"{cls_letter}{code}{part}"
        first_no, first_pdf = files[0]
        text = _first_page_text(first_pdf)
        ed = _EDITION.search(text)
        edition = ed.group(1) if ed else default_edition
        offset = 0
        if part != "1":
            real = detect_chapter(text)
            if book_code in KNOWN_OFFSETS:
                offset = KNOWN_OFFSETS[book_code]
            elif real is None or real < first_no:
                notes.append(f"{book_code}: could not read chapter number; keeping file numbering")
            else:
                offset = real - first_no
        cls = CLASS_LETTER[cls_letter]
        notes.append(f"{book_code}: class {cls} {medium}/{subject}, {len(files)} chapters "
                     f"ch{first_no + offset:02d}-ch{files[-1][0] + offset:02d}, edition {edition}")
        for no, pdf in files:
            rel = (f"ncert/class{cls:02d}/{medium}/{subject}/{book_code}_{edition}/"
                   f"ch{no + offset:02d}.pdf")
            plan.append((pdf, rel))
    return plan, notes


def apply_import(plan: list[tuple[Path, str]], sources_dir: Path, copy: bool = False) -> int:
    n = 0
    for src, rel in plan:
        dst = sources_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy:
            shutil.copy2(src, dst)
        else:
            os.symlink(src.resolve(), dst)
        n += 1
    return n
