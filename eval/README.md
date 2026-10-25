# Evaluation

Write 300–500 gold questions per subject (English and Hindi), each pointing at the page
that answers it. File: `eval/gold/<class>_<subject>_<medium>.jsonl`

```json
{"question": "Which part of the leaf allows gas exchange?", "class": 10, "subject": "science",
 "medium": "english", "chapter": 6, "expected_pages": [98]}
```

Run: `python -m ncert_rag.cli eval --tenant demo-school --gold eval/gold/10_science_english.jsonl`

Re-run every time a textbook edition changes.
