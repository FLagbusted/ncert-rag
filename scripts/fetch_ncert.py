"""Download official chapter-wise NCERT textbooks from ncert.nic.in into a folder that
`rag import-ncert` understands (one <book>dd/ folder of kech201.pdf-style files per book).

    python scripts/fetch_ncert.py Dataset                 # every book the importer knows
    python scripts/fetch_ncert.py Dataset 12              # one class
    python scripts/fetch_ncert.py Dataset leph1 leph2     # specific books

Book code = <class letter i/j/k/l = 9/10/11/12><medium e/h><subject><part>.
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BOOKS = {
    "9": "iebe1 iemh1 iemh2 iesc1 iest1 iest2 ihga1 ihsh1 isanskritr21",
    "10": "jemh1 jesc1 jess1 jess2 jess3 jess4 jhks1 jhsp1",
    "11": "kebo1 kech1 kech2 kemh1 keph1 keph2",
    "12": "lebo1 lech1 lech2 lemh1 lemh2 leph1 leph2",
}
URL = "https://ncert.nic.in/textbook/pdf/{}dd.zip"


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    out, sel = Path(argv[0]), argv[1:] or list(BOOKS)
    codes = [c for s in sel for c in (BOOKS[s].split() if s in BOOKS else [s])]
    failed = []
    for code in codes:
        dest = out / f"{code}dd"
        if any(dest.glob("*.pdf")):
            print(f"skip  {code} (already in {dest})")
            continue
        print(f"fetch {code}", flush=True)
        try:
            with urllib.request.urlopen(URL.format(code), timeout=600) as r:
                data = r.read()
            dest.mkdir(parents=True, exist_ok=True)
            zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
        except Exception as e:  # network errors, bad codes, corrupt zips
            print(f"  FAILED {code}: {e}", file=sys.stderr)
            failed.append(code)
    print(f"Next: rag import-ncert --tenant <tenant> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
