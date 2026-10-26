"""Download official chapter-wise NCERT textbooks from ncert.nic.in into a folder that
`rag import-ncert` understands (one <book>dd/ folder of kech201.pdf-style files per book).

    python scripts/fetch_ncert.py Dataset                 # every core book, classes 9-12
    python scripts/fetch_ncert.py Dataset 12              # one class
    python scripts/fetch_ncert.py Dataset leph1 leph2     # specific books

Books land in <out>/class<NN>/<book>dd/. A book is skipped if its chapter PDFs are already
anywhere under <out>. Book code = <class letter i/j/k/l = 9/10/11/12><medium e/h/s>
<subject><part>. The list is the textbook.php catalogue (2026-27), English/Hindi/Sanskrit
medium, core subjects only: no Urdu medium, vocational, arts, music or crafts books.
"""
from __future__ import annotations

import io
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

BOOKS = {
    "9": "iebe1 ihga1 ihsh1 isanskritr21 iemh1 iemh2 ihmh1 iesc1 ihsc1 iest1 iest2",
    "10": "jemh1 jhmh1 jesc1 jhsc1 jhks1 jhsp1 jhsy1 jhkr1 jeff1 jefp1 jewe2 "
          "jess1 jhss1 jess2 jhss2 jess3 jhss3 jess4 jhss4 jhsk1 jhva1 jsab1",
    "11": "khsk1 khsk2 keac1 khac1 keac2 khac2 kebs1 khbs1 kech1 khch1 kech2 khch2 "
          "kemh1 khmh1 kebo1 khbo1 kehe1 kehe2 khhe1 khhe2 kepy1 khpy1 keec1 kest1 "
          "khst1 khec1 kegy1 khgy1 kegy2 khgy2 kegy3 khgy3 keph1 khph1 keph2 khph2 "
          "khat1 khar1 khvt1 khan1 kesy1 khsy1 kesy2 khsy2 keww1 kehb1 kesp1 keps1 "
          "khps1 keps2 khps2 kehs1 khhs1 keip1 kebt1 kecs1",
    "12": "leac1 leac2 lhac1 lhac2 leca1 lemh1 lemh2 lhmh1 lhmh2 leph1 leph2 lhph1 "
          "lhph2 lhat1 lhar1 lhvt1 lhan1 lekl1 lefl1 levt1 lebt1 lebo1 lhbo1 lehs1 "
          "lhhs1 lehs2 lhhs2 lehs3 lhhs3 legy1 lhgy1 legy2 lhgy2 legy3 lhgy3 lepy1 "
          "lhpy1 lesy1 lhsy1 lesy2 lhsy2 lech1 lech2 lhch1 lhch2 lhsk1 lhsk2 leps1 "
          "lhps1 leps2 lhps2 lehe1 lehe2 lehh1 lehh2 leec1 leec2 lhec1 lhec2 lebs1 "
          "lhbs1 lebs2 lhbs2 lecs1 leip1",
}
CLASS_OF = {"i": 9, "j": 10, "k": 11, "l": 12}
URL = "https://ncert.nic.in/textbook/pdf/{}dd.zip"
TRIES = 4  # the server often drops large zips part-way


def fetch(code: str) -> bytes:
    for attempt in range(1, TRIES + 1):
        try:
            with urllib.request.urlopen(URL.format(code), timeout=600) as r:
                return r.read()
        except Exception as e:  # dropped connections, handshake timeouts
            if attempt == TRIES:
                raise
            print(f"  retry {attempt}: {e}", flush=True)
            time.sleep(10 * attempt)
    raise AssertionError


def fix_names(dest: Path, code: str) -> None:
    """Repair typos in NCERT's zips: leac101..pdf, jhss1105.pdf (for jhss105.pdf)."""
    for pdf in dest.glob("*.pdf"):
        name = re.sub(r"\.+pdf$", ".pdf", pdf.name)
        name = re.sub(rf"^{code}{code[-1]}(\d\d)\.pdf$", rf"{code}\1.pdf", name)
        if name != pdf.name and not (dest / name).exists():
            pdf.rename(dest / name)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    out, sel = Path(argv[0]), argv[1:] or list(BOOKS)
    codes = [c for s in sel for c in (BOOKS[s].split() if s in BOOKS else [s])]
    failed = []
    for code in codes:
        have = next(out.rglob(f"{code}[0-9][0-9].pdf"), None) if out.exists() else None
        if have:
            print(f"skip  {code} (already in {have.parent})")
            continue
        dest = out / f"class{CLASS_OF[code[0]]}" / f"{code}dd"
        print(f"fetch {code}", flush=True)
        try:
            data = fetch(code)
            dest.mkdir(parents=True, exist_ok=True)
            zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
            fix_names(dest, code)
        except Exception as e:  # network errors, bad codes, corrupt zips
            print(f"  FAILED {code}: {e}", file=sys.stderr)
            failed.append(code)
    if failed:
        print(f"FAILED: {' '.join(failed)} (re-run to retry)", file=sys.stderr)
    print(f"Next: rag import-ncert --tenant <tenant> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
