"""Turn eval/seeds.jsonl into gold files: find the chapter and pages that answer each
question from its anchor terms, without using the retriever being evaluated.

    python scripts/resolve_gold.py data/tenants/dev eval/seeds.jsonl eval/gold

A seed is a gold line with "anchors" (short terms the answering passage contains) instead
of "chapter"/"expected_pages"; "chapter" and "section" (part of a section heading, e.g.
"Meaning of Goodwill") may be given to narrow the search. Anchors are
matched case-insensitively against the indexed chunks (exercises are not indexed, so a
term that only appears in an exercise is reported, not resolved). The passages with the
most anchor occurrences give the expected chapter and pages. "figure" (part of a caption,
e.g. "nephron showing blood") names the figure the answer should show; it must match one
figure of the resolved chapter and becomes "expected_figure".

The gold directory is rewritten from the seeds: edit seeds, not gold files.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_chunks(tenant_dir: Path) -> dict:
    by_book = defaultdict(list)   # (class, subject, medium) -> chunks
    for f in sorted((tenant_dir / "chunks").rglob("*.chunks.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            by_book[(c["class"], c["subject"], c["medium"])].append(c)
    return by_book


def load_figures(tenant_dir: Path) -> dict:
    by_chapter = defaultdict(list)   # (book_code, chapter) -> figures
    for f in sorted((tenant_dir / "figures").rglob("*.figures.jsonl")):
        book = f.parent.name.split("_")[0]
        chapter = int(f.name.split(".")[0].removeprefix("ch"))   # ch16.figures.jsonl
        by_chapter[(book, chapter)] += [json.loads(l) for l in
                                        f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return by_chapter


def resolve(seed: dict, chunks: list[dict], figures: dict | None = None) -> dict | None:
    norm = lambda s: s.lower().replace("’", "'").replace("\u200d", "").replace("\u200c", "")
    anchors = [norm(a) for a in seed["anchors"]]
    scored = []
    for c in chunks:
        if seed.get("chapter") and c["chapter"] != seed["chapter"]:
            continue
        if seed.get("section") and norm(seed["section"]) not in norm(c.get("section") or ""):
            continue
        text = norm(c["text"])
        counts = [text.count(a) for a in anchors]
        if all(counts):
            scored.append((sum(counts), c))
    if not scored:
        return None
    scored.sort(key=lambda s: -s[0])
    best = scored[0][0]
    top = [c for n, c in scored if n * 2 >= best][:3]
    # part-1 and part-2 books can both have a chapter 1, so the book is part of the answer
    book, chapter = Counter((c["book_code"], c["chapter"]) for c in top).most_common(1)[0][0]
    pages = sorted({p for c in top if (c["book_code"], c["chapter"]) == (book, chapter)
                    for p in c["pages"]})
    gold = {k: v for k, v in seed.items() if k not in ("anchors", "section", "figure")}
    gold = {**gold, "book_code": book, "chapter": chapter, "expected_pages": pages}
    if seed.get("figure"):
        want = norm(seed["figure"])
        figs = [f for f in (figures or {}).get((book, chapter), []) if want in norm(f["caption"])]
        if len(figs) != 1:
            return None
        gold["expected_figure"] = figs[0]["number"]
    return gold


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    tenant_dir, seeds_path, out_dir = Path(argv[0]), Path(argv[1]), Path(argv[2])
    by_book, figures = load_chunks(tenant_dir), load_figures(tenant_dir)
    files, unresolved = defaultdict(list), []
    for line in seeds_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        seed = json.loads(line)
        g = resolve(seed, by_book[(seed["class"], seed["subject"], seed["medium"])], figures)
        if g is None:
            unresolved.append(seed)
            continue
        files[f"{seed['class']}_{seed['subject']}_{seed['medium']}.jsonl"].append(g)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in sorted(set(p.name for p in out_dir.glob("*.jsonl")) - set(files)):
        (out_dir / stale).unlink()   # every seed for it was removed
        print(f"{stale}: removed")
    for name, golds in sorted(files.items()):
        (out_dir / name).write_text(
            "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in golds), encoding="utf-8")
        print(f"{name}: {len(golds)}")
    for s in unresolved:
        print(f"  unresolved: {s['question']} anchors={s['anchors']}"
              + (f" figure={s['figure']!r}" if s.get("figure") else ""), file=sys.stderr)
    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
