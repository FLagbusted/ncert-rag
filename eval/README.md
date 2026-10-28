# Evaluation

Write 300–500 gold questions per subject (English and Hindi), each pointing at the page
that answers it. File: `eval/gold/<class>_<subject>_<medium>.jsonl`

```json
{"question": "Which part of the leaf allows gas exchange?", "class": 10, "subject": "science",
 "medium": "english", "chapter": 6, "expected_pages": [98]}
```

Run: `./rag eval --tenant <tenant> --gold eval/gold/*.jsonl -k 6` (add `--answers` to also
generate and check every answer; ~45 s a question on the Orin)

Seeds: `eval/seeds.jsonl` holds questions with short anchor terms instead of pages;
`python scripts/resolve_gold.py data/tenants/<tenant> eval/seeds.jsonl eval/gold` finds the
answering chapter and pages from the indexed text (not from the retriever being tested).
A seed with `"figure": "<part of a caption>"` (e.g. "Draw a labelled diagram of a nephron.",
figure "nephron showing blood") also gets `expected_figure`, and the eval reports how often
that figure is among those shown with the answer.

Re-run every time a textbook edition changes.
