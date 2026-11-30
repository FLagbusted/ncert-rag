"""Measure figure crops against the index the box is serving.

    python scripts/crop_survey.py [tenant] [--chapters N] [--seed N] [--doc SUBSTR]
                                  [--out FILE]

Re-runs the figure finder over a random sample of chapters and compares every box with
the one stored in the index, so a change to the crop rules can be priced before the whole
corpus is rebuilt (`rag figures --redo` is 2h33m).

Two numbers, because neither is enough on its own (DECISIONS 54):

* **how the box moved** -- unchanged within 5%, grew, shrank, appeared, disappeared. A
  counter cannot tell a crop that is right from one that is merely bigger, so every
  changed box in the report is meant to be looked at.
* **`ink_text`** -- the share of the ink inside the box that belongs to one of the page's
  own text lines. A figure is drawn, so a box at 1.0 holds no picture at all: it is the
  caption, or a strip of prose. This is what caught the crops collapsing onto their own
  captions, and it is the one number that moves when a crop goes from wrong to useless.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

from ncert_rag import figures as F  # noqa: E402
from ncert_rag.paths import parse_source_path  # noqa: E402


def ink_text_share(pdf_path: Path, page_no: int, bbox) -> float | None:
    """Share of the ink in `bbox` that sits under one of the page's text lines."""
    with pymupdf.open(pdf_path) as doc:
        if not 1 <= page_no <= len(doc):
            return None
        page = doc[page_no - 1]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(F._ZOOM, F._ZOOM),
                              colorspace=pymupdf.csGRAY)
        grey = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        ink = grey < F._INK
        text = np.zeros_like(ink)
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                x0, y0, x1, y1 = F._px(line["bbox"], ink.shape)
                text[y0:y1, x0:x1] = True
    x0, y0, x1, y1 = F._px(bbox, ink.shape)
    box_ink = ink[y0:y1, x0:x1]
    total = int(box_ink.sum())
    if not total:
        return None
    return round(float((box_ink & text[y0:y1, x0:x1]).sum()) / total, 3)


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tenant", nargs="?", default="dev")
    ap.add_argument("--chapters", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--doc", default=None, help="only chapters whose id holds this")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(f"data/tenants/{args.tenant}")
    chapters = sorted((root / "sources" / "ncert").rglob("ch*.pdf"))
    if args.doc:
        chapters = [c for c in chapters if args.doc in str(c)]
    if len(chapters) > args.chapters:
        chapters = random.Random(args.seed).sample(chapters, args.chapters)
        chapters.sort()

    rows, same, grew, shrank, added, lost = [], 0, 0, 0, 0, 0
    for pdf in chapters:
        rel = pdf.relative_to(root / "sources").as_posix()
        doc = parse_source_path(rel)
        old = {f["number"]: f for f in F.load_figures(root / "figures", doc.doc_id)}
        try:
            new = {f["number"]: f for f in F.extract_figures(pdf, doc)}
        except Exception as e:                       # a bad page should not end a survey
            print(f"!! {doc.doc_id}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        for num in sorted(set(old) | set(new)):
            o, n = old.get(num), new.get(num)
            if o and not n:
                lost += 1
                rows.append({"doc": doc.doc_id, "num": num, "change": "lost"})
                continue
            if n and not o:
                added += 1
            ratio = (area(n["bbox"]) / area(o["bbox"])) if o and area(o["bbox"]) else None
            if ratio is not None and 0.95 <= ratio <= 1.05:
                same += 1
                continue
            if ratio is not None:
                grew += ratio > 1.05
                shrank += ratio < 0.95
            rows.append({
                "doc": doc.doc_id, "num": num, "page": n["pdf_page"],
                "change": "added" if not o else ("grew" if ratio > 1 else "shrank"),
                "ratio": round(ratio, 3) if ratio else None,
                "old": o["bbox"] if o else None, "new": n["bbox"],
                "whole_page": n["whole_page"],
                "ink_text": ink_text_share(pdf, n["pdf_page"], n["bbox"]),
                "ink_text_old": ink_text_share(pdf, o["pdf_page"], o["bbox"]) if o else None,
                "caption": n["caption"][:60],
            })
        print(f"  {doc.doc_id}: {len(new)} figures", file=sys.stderr)

    total = same + grew + shrank + added + lost
    print(f"\n{len(chapters)} chapters, {total} figures: {same} unchanged (within 5%), "
          f"{grew} grew, {shrank} shrank, {added} appeared, {lost} disappeared")
    for r in rows:
        if r["change"] == "lost":
            print(f"  LOST   {r['doc']} {r['num']}")
            continue
        print(f"  {r['change']:6s} x{r['ratio'] or 0:.2f}  {r['doc']} {r['num']} "
              f"p{r['page']}  ink_text {r['ink_text_old']} -> {r['ink_text']}"
              f"{'  WHOLE PAGE' if r['whole_page'] else ''}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
