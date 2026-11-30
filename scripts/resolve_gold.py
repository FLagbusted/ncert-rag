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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ncert_rag.gold import norm            # noqa: E402  the one anchor-matching rule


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


def resolve(seed: dict, chunks: list[dict], figures: dict | None = None,
            ambiguous: list | None = None) -> dict | None:
    anchors = [norm(a) for a in seed["anchors"]]
    ambiguous = ambiguous if ambiguous is not None else []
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
    if seed.get("figure"):
        # A seed that names a figure must land in a chapter that HAS that figure, and the
        # caption is the sharper signal: "ureters/urinary bladder/nephron" cluster most
        # densely in kebo1 ch7, which only lists them, while Fig. 16.1 "Human Urinary
        # system" exists in ch16 alone. Same for the dipole, whose terms are thickest in
        # the magnetism chapter.
        want = norm(seed["figure"])
        with_figure = {k for k, fs in (figures or {}).items()
                       if any(want in norm(f["caption"]) for f in fs)}
        scored = [(n, c) for n, c in scored
                  if (c["book_code"], c["chapter"]) in with_figure]
    if not scored:
        return None
    # The passage that repeats the term most is the one that explains it, so the chapter
    # holding that passage wins -- but ties were being broken by filename order, which put
    # "plate tectonics" on a one-line mention in kegy1 ch2 instead of kegy2 ch4, the
    # chapter about it, because every candidate chunk had exactly one occurrence. So when
    # chapters tie on their best passage, prefer the one whose section heading names an
    # anchor, then the one that comes back to the term most often.
    # (part-1 and part-2 books can both have a chapter 1, so the book is part of the key)
    best = max(n for n, _ in scored)
    per_chapter: dict = defaultdict(lambda: [0, 0, 0])  # heading match, best chunk, total
    for n, c in scored:
        tally = per_chapter[(c["book_code"], c["chapter"])]
        tally[0] |= any(a in norm(c.get("section") or "") for a in anchors)
        tally[1] = max(tally[1], n)
        tally[2] += n
    # A section heading that names the term is where the book explains it, and it outranks
    # raw frequency: "electric dipole" is thickest in the magnetism chapter, but leph1 ch1
    # has the heading "1.10 ELECTRIC DIPOLE". Only then does the best passage decide, and
    # only then how often the chapter returns to the term.
    candidates = {(c["book_code"], c["chapter"]) for _, c in scored}
    book, chapter = max(candidates, key=lambda k: (per_chapter[k], k))
    # nothing told the chapters apart, so the winner came down to book order: say so
    # rather than publish a gold that a tie-break chose (narrow the seed with "section",
    # or give an anchor only the explaining passage has)
    undecided = sorted(k for k in candidates
                       if per_chapter[k] == per_chapter[(book, chapter)])
    if len(undecided) > 1:
        ambiguous.append((seed["question"], undecided, "cannot be told apart"))
    else:
        # A term that turns up all over the book cannot locate anything: "न्यूटन" alone
        # matches Newton's cooling law and the work-energy theorem as readily as the law
        # of motion, and which chapter wins is then an accident of how the chunks fell.
        total = sum(n for n, _ in scored)
        share = per_chapter[(book, chapter)][2] / total
        if share < 0.5 and len(candidates) > 3 and not per_chapter[(book, chapter)][0]:
            ambiguous.append((seed["question"], sorted(candidates)[:6],
                              f"spread over {len(candidates)} chapters, "
                              f"{share:.0%} of hits in the winner, no heading names it"))
    here = sorted((pair for pair in scored
                   if (pair[1]["book_code"], pair[1]["chapter"]) == (book, chapter)),
                  key=lambda pair: -pair[0])
    pages = sorted({p for n, c in here[:3] if n * 2 >= best for p in c["pages"]})
    # anchors stay in the gold line: the eval needs them to recognise the *other* page
    # that also answers the question, which this resolver deliberately leaves out
    gold = {k: v for k, v in seed.items() if k not in ("section", "figure")}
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
    files, unresolved, ambiguous = defaultdict(list), [], []
    for line in seeds_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        seed = json.loads(line)
        g = resolve(seed, by_book[(seed["class"], seed["subject"], seed["medium"])], figures,
                    ambiguous)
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
    for question, where, why in ambiguous:
        places = ", ".join(f"{b} ch{c}" for b, c in where)
        print(f"  weak anchors: {question} ({why}): {places} - narrow the seed",
              file=sys.stderr)
    for s in unresolved:
        print(f"  unresolved: {s['question']} anchors={s['anchors']}"
              + (f" figure={s['figure']!r}" if s.get("figure") else ""), file=sys.stderr)
    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
