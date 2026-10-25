# ncert-rag

A school-side RAG engine for CBSE classes 9–12. Teachers get CBSE-pattern question
papers, worksheets and answer keys, with every answer cited to a book, chapter and page.

**This repository contains no textbook content.** Each school downloads its own copy of
the books it prescribes and ingests them on its own machine (or its own dedicated cloud
tenant). The pipeline only runs on files listed in `config/allowlist.yaml`.

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src                                       # or: pip install -e .
python -m ncert_rag.cli init --tenant demo-school          # creates the data/ tree
# copy the school's downloaded PDFs into data/sources/... (layout below)
python -m ncert_rag.cli check  --tenant demo-school        # validates names + allowlist
python -m ncert_rag.cli ingest --tenant demo-school        # extract -> chunk -> index
python -m ncert_rag.cli ask    --tenant demo-school --class 10 --subject science "What is the function of the stomata?"
python -m ncert_rag.cli paper  --tenant demo-school --blueprint config/blueprints/class10_unit_test.yaml --chapters 6 7
```

Run the tests (they use synthetic text, no textbook content): `PYTHONPATH=src pytest -q`

### Running it

From any terminal: `./rag <command>` (uses `.venv`, sets `PYTHONPATH`, starts Ollama if
needed, runs fully offline). New Jetson: copy this folder (without `data/` and `.venv/`), then
`scripts/setup_jetson.sh`, then `./rag import-ncert ...` and `./rag ingest ...`.

### Raw NCERT downloads and the Jetson dev box

`import-ncert` maps files as downloaded from ncert.nic.in (`kech201.pdf`, any folder layout)
into the layout below by symlinking, fixing part-2 chapter numbers (`kech201` is Unit 7):

```bash
python -m ncert_rag.cli import-ncert --tenant dev Dataset --dry-run   # review the mapping
python -m ncert_rag.cli import-ncert --tenant dev Dataset
```

On the AGX Orin: `.venv/` (system torch with CUDA, `--system-site-packages`), embeddings
`BAAI/bge-m3` in fp16 on the GPU, LLM `gemma4:12b` via a user-space Ollama
(`~/.local/ollama`, `systemctl --user status ollama`). Keep `llm.think: false`; thinking
mode makes answers ~10x slower.

## Data directory layout

```
data/                                   # git-ignored; lives only on the school's machine
└── tenants/
    └── <tenant>/                       # one isolated folder per school, never shared
        ├── sources/                    # the school's own downloaded PDFs (read-only input)
        │   ├── <publisher>/LICENCE_BASIS.yaml   # school's declaration: on what basis it holds these
        │   └── <publisher>/class<NN>/<medium>/<subject>/<book_code>_<edition>/ch<NN>.pdf
        │       e.g. ncert/class10/english/science/jesc1_2026-27/ch06.pdf
        │            ncert/class10/hindi/science/jhsc1_2026-27/ch06.pdf
        ├── extracted/                  # one JSONL per chapter: one record per PDF page
        │   └── <same path as source>/ch<NN>.pages.jsonl
        ├── chunks/                     # one JSONL per chapter: section-aware chunks + metadata
        │   └── <same path as source>/ch<NN>.chunks.jsonl
        ├── index/                      # vectors.npy, meta.jsonl, bm25.json, manifest.json
        ├── outputs/                    # generated papers and answer keys (Markdown/JSON)
        └── logs/                       # provenance.jsonl (file, sha256, basis, date) + query logs
question_bank/                          # YOUR original questions (your IP; safe to commit)
└── class<NN>/<subject>/ch<NN>.jsonl
eval/
└── gold/<class>_<subject>_<medium>.jsonl   # your hand-written test questions + expected pages
```

Rules the code enforces:

- `class` is `class01`–`class12`; `medium` is `english`, `hindi` or `sanskrit`; `subject` is lower-case.
- Every publisher folder needs a `LICENCE_BASIS.yaml` (template in `config/`). NCERT accepts
  `school_own_copy` or `written_permission`. **Private publishers (common for classes 1–8:
  Oxford, S. Chand, Ratna Sagar…) need `written_permission` or `open_licence` with a
  reference**; a school's own purchased copy is not enough for them.
- End-of-chapter exercise sets and figure captions are never indexed.
- `<edition>` is the academic year printed in the book (e.g. `2026-27`). New editions get a
  new folder, so old and new books never mix in one index.
- Use the **official Hindi-medium edition** for Hindi. The pipeline never machine-translates
  book text.
- Hindi books typeset in the legacy Kruti Dev font (e.g. class 10 Kshitij, Sparsh) are
  re-encoded to Unicode at extraction (`krutidev.py`; pages get `"font": "krutidev"`).
- Any file not matched by `config/allowlist.yaml` is skipped (blocks privately copyrighted
  reference books from being uploaded).

## Record formats

`extracted/*.pages.jsonl` — one line per page:
```json
{"doc_id": "ncert/class10/english/science/jesc1_2026-27/ch06", "pdf_page": 3, "printed_page": 98,
 "text": "...", "needs_ocr": false}
```

`chunks/*.chunks.jsonl` — one line per chunk:
```json
{"chunk_id": "ncert/class10/english/science/jesc1_2026-27/ch06#0007", "class": 10, "medium": "english",
 "subject": "science", "book_code": "jesc1", "edition": "2026-27", "chapter": 6,
 "section": "6.2 Nutrition", "pages": [98, 99], "text": "..."}
```

`question_bank/*.jsonl` and `eval/gold/*.jsonl` formats are documented in those folders.

## Legal hygiene built in

- No shared index: each tenant has its own folder and index.
- `store_chunk_text` in `config/settings.yaml` can be set to `false` to keep only vectors,
  keyword counts and page pointers, with no readable passages (answers then cite pages
  instead of quoting; quality drops, so test both).
- Copy guard on everything: a generated question or answer that shares 12+ consecutive
  words with the source is regenerated; an answer that still copies falls back to page
  citations only.
- Every ingested file is logged with its SHA-256 hash, declared basis and date.
- Never market this as "NCERT in a box" or use NCERT's name or logo; describe it as working
  with the school's own curriculum materials.
- No student personal data is collected; logs store a pseudonymous session id only.

This is engineering scaffolding, not legal advice. Get a written legal opinion before charging schools.
