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
that figure is among those shown with the answer. A seed naming a figure is resolved only
within the chapters that actually hold it.

**Anchors decide the gold, so they have to be the words the book explains the term with.**
The resolver picks the chapter by, in order: a section heading that names an anchor, then
the single passage that repeats the anchors most, then how often the chapter returns to
them. An anchor like `"Hund"` or `"न्यूटन"` appears all over a book and locates nothing, so
the resolver prints `weak anchors: ...` for any seed whose term is spread across more than
three chapters with no heading to settle it — fix those seeds rather than trusting the gold.
Anchors stay in the gold line because the eval needs them: an answer citing a page the gold
does not list, but which holds every anchor, is graded `cites_answering`, not `cites_other`.

The grades, worst to best: `guarded` (the copy guard replaced the answer with page
pointers), `not_covered` (the model refused), `cites_other` (a page that does not answer
it), `cites_answering`, `cites_gold`.

Re-run every time a textbook edition changes. Editing a seed means re-running
`resolve_gold.py`; the gold directory is generated, never edited by hand.
