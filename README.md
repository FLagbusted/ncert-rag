# ncert-rag

Cited Q&A and CBSE-pattern question papers over NCERT textbooks (classes 9–12), running
fully offline. Answers cite book, chapter and printed page.

Pipeline: PDF → per-page text (PyMuPDF, Kruti Dev → Unicode for legacy Hindi books) →
section-aware chunks (~220 words, 40 overlap) → hybrid index (`BAAI/bge-m3` dense + BM25,
fused with RRF) → local LLM (`gemma4:12b` via Ollama) or Claude.

No textbook content is in this repo. `data/` and `*.pdf` are git-ignored.

## 1. Get the books

The books are not distributed with this repo. Download the official chapter-wise zips
from ncert.nic.in:

```bash
scripts/fetch_ncert.sh Dataset              # classes 9–12, every book the importer knows
scripts/fetch_ncert.sh Dataset 12           # only class 12
scripts/fetch_ncert.sh Dataset leph1 leph2  # specific books (class 12 Physics parts 1–2)
```

This gives `Dataset/leph1dd/leph101.pdf ...`. Use only these official files: whole-book
PDFs from other sites (`NCERT-Class-12-Physics-Part-1.pdf`) are skipped by the importer.

## 2. Build the index

```bash
./rag init         --tenant dev
./rag import-ncert --tenant dev Dataset --dry-run   # review the mapping
./rag import-ncert --tenant dev Dataset             # symlinks into data/ (--copy to copy)
./rag check        --tenant dev                     # names, allowlist, licence file
./rag ingest       --tenant dev                     # extract -> chunk -> index
```

## 3. Use it

```console
$ ./rag ask --tenant dev --class 10 --subject science "What is the function of the stomata?"
Stomata are tiny pores located on the surface of leaves that facilitate the exchange of
gases, which is necessary for photosynthesis [S2]. Additionally, these pores allow for the
loss of water from the plant [S1]. The opening and closing of these pores is controlled by
guard cells, which swell to open the pore when water flows into them and shrink to close it [S1].
  - [S2] NCERT Class 10 Science (english, 2026-27), Ch. 5, pp. 4–5
  - [S1] NCERT Class 10 Science (english, 2026-27), Ch. 5, p. 5
```

(~70 s on the AGX Orin, mostly model loading.)

```bash
./rag ask   --tenant dev --class 11 --subject physics --chapters 8 "What is Young's modulus?"
./rag paper --tenant dev --blueprint config/blueprints/class10_unit_test.yaml --chapters 6 7
./rag eval  --tenant dev --gold eval/gold/10_science_english.jsonl -k 5   # needs a gold file
```

`ask` filters: `--class`, `--subject`, `--medium`, `--chapters`. `paper` writes to
`data/tenants/<tenant>/outputs/`. `./rag` uses `.venv`, sets `PYTHONPATH`, starts Ollama if
it isn't running and sets `HF_HUB_OFFLINE=1`. Without the launcher:
`PYTHONPATH=src python -m ncert_rag.cli ...`.

Tests (synthetic text only): `PYTHONPATH=src pytest -q`

## Jetson AGX Orin setup

Copy the repo (without `data/` and `.venv/`), run `scripts/setup_jetson.sh`, then
`import-ncert` and `ingest`.

- `.venv/` uses the system CUDA torch (`--system-site-packages`); bge-m3 runs fp16 on GPU.
- Ollama is user-space: `~/.local/ollama`, `systemctl --user status ollama`.
- Keep `llm.think: false`. Thinking mode is ~10x slower.

## `import-ncert`

Maps files as named on ncert.nic.in (`kech201.pdf`, any folder layout) to the tenant layout.
Part-2 books continue chapter numbering (`kech201` → chapter 7). The edition is read from
the PDF's reprint year, falling back to `--edition` (default `2026-27`).

## Settings (`config/settings.yaml`)

| key | default | note |
|---|---|---|
| `embedding.backend` | `bge-m3` | `hashing` for offline tests |
| `retrieval.top_k` / `rrf_k` | 6 / 60 | |
| `llm.provider` | `ollama` | `anthropic` or `echo` (tests) |
| `llm.num_ctx` | 16384 | must fit all retrieved chunks; Ollama truncates silently |
| `index.store_chunk_text` | `true` | `false` keeps only vectors + page pointers; answers cite pages without quoting |
| `copy_guard.max_shared_words` | 12 | generated text sharing this many consecutive words with the source is regenerated, then falls back to page citations |

Small local models cite unreliably with long IDs, so retrieved chunks are tagged `S1..Sn`
in the prompt and mapped back to pages afterwards. Hindi questions over English-medium
books translate only the question, never book text.

## Data layout

```
data/tenants/<tenant>/
├── sources/<publisher>/LICENCE_BASIS.yaml
│   └── <publisher>/class<NN>/<medium>/<subject>/<book_code>_<edition>/ch<NN>.pdf
│         e.g. ncert/class10/english/science/jesc1_2026-27/ch06.pdf
├── extracted/<same path>/ch<NN>.pages.jsonl
├── chunks/<same path>/ch<NN>.chunks.jsonl
├── index/            vectors.npy, meta.jsonl, bm25.json, manifest.json
├── outputs/          generated papers and answer keys
└── logs/             provenance.jsonl (file, sha256, basis, date), query logs
question_bank/class<NN>/<subject>/ch<NN>.jsonl   # original questions, safe to commit
eval/gold/<class>_<subject>_<medium>.jsonl       # gold questions + expected pages
```

Enforced by `check` / `ingest`:

- `class01`–`class12`; medium `english` | `hindi` | `sanskrit`; subject lower-case.
- Only files matched by `config/allowlist.yaml` are processed.
- Each publisher folder needs `LICENCE_BASIS.yaml` (template: `config/LICENCE_BASIS.example.yaml`).
  NCERT: `school_own_copy` or `written_permission`. Private publishers: `written_permission`
  or `open_licence` with a reference.
- New editions get a new folder; editions never mix in one index.
- End-of-chapter exercises and figure captions are not indexed.
- Hindi uses the official Hindi-medium edition; Kruti Dev pages are tagged `"font": "krutidev"`.

## Record formats

`*.pages.jsonl`
```json
{"doc_id": "ncert/class10/english/science/jesc1_2026-27/ch06", "pdf_page": 3, "printed_page": 98,
 "text": "...", "needs_ocr": false}
```

`*.chunks.jsonl`
```json
{"chunk_id": "ncert/class10/english/science/jesc1_2026-27/ch06#0007", "class": 10, "medium": "english",
 "subject": "science", "book_code": "jesc1", "edition": "2026-27", "chapter": 6,
 "section": "6.2 Nutrition", "pages": [98, 99], "text": "..."}
```

`question_bank/` and `eval/gold/` formats: see the README in each folder.
