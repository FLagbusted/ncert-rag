"""Split the eval's hit@k into right-book / right-chapter / right-page.

    python scripts/eval_granularity.py [tenant] [gold-dir] [k]
    python scripts/eval_granularity.py dev eval/gold 6

`rag eval` reports one number: did a gold page come back. That number does not say how a
miss missed, and the two are different failures. Landing in the wrong book is a retrieval
error something better could fix; landing two pages away inside the right chapter is the
gold keeping only its three densest chunks. This is the measurement that decides whether
a reranker or an embedder fine-tune has any headroom left (DECISIONS 58, open item 10).
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ncert_rag.config import Tenant, load_settings      # noqa: E402
from ncert_rag.embed import get_embedder                # noqa: E402
from ncert_rag.generate import normalize_math           # noqa: E402
from ncert_rag.index import Index                       # noqa: E402


def main(tenant_name: str = "dev", gold_dir: str = "eval/gold", k: int = 6) -> int:
    settings = load_settings(None)
    tenant = Tenant.from_settings(tenant_name, settings)
    idx, emb = Index.load(tenant.dir("index")), get_embedder(settings)

    gold = []
    for path in sorted(glob.glob(str(Path(gold_dir) / "*.jsonl"))):
        gold += [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not gold:
        print(f"no gold files under {gold_dir}")
        return 1

    book = chapter = page = 0
    for g in gold:
        res = idx.search(normalize_math(g["question"]), emb, k, filters={
            "class": g["class"], "subject": g["subject"], "medium": g["medium"]})
        in_book = [r for r in res if r.get("book_code") == g["book_code"]]
        in_chapter = [r for r in in_book if r.get("chapter") == g["chapter"]]
        on_page = [r for r in in_chapter
                   if set(r["pages"]) & set(g["expected_pages"])]
        book += bool(in_book)
        chapter += bool(in_chapter)
        page += bool(on_page)
        if not on_page:
            got = sorted({(r.get("book_code"), r.get("chapter")) for r in res})
            print(f"  page miss: {g['question'][:52]:52s} gold {g['book_code']} "
                  f"ch{g['chapter']} pp{g['expected_pages']} | right chapter back: "
                  f"{bool(in_chapter)} | came back: {got}")

    n = len(gold)
    print(f"\n{n} questions at k={k}")
    for name, got in (("right BOOK", book), ("right CHAPTER", chapter),
                      ("gold PAGE", page)):
        print(f"  {name:14s}: {got}/{n} = {got / n:.2%}")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(a[0] if a else "dev", a[1] if len(a) > 1 else "eval/gold",
                  int(a[2]) if len(a) > 2 else 6))
