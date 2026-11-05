# ncert-rag

Cited Q&A and CBSE-pattern question papers over NCERT textbooks (classes 9–12), running
fully offline. Answers cite book, chapter and printed page.

**What it is, in one paragraph.** A single box — a Jetson in the staffroom, or any machine
with a GPU — holds all 154 NCERT textbooks for classes 9–12 and answers questions about
them. Every answer quotes a passage and says which book, chapter and *printed* page it
came from, so a teacher can check it against the physical book. It shows the book's own
diagrams alongside the answer, and it will print the lot as a worksheet with an answer key.
Nothing leaves the building: no internet, no accounts, no pupil names, no cloud API.

**Who it is for.** Teachers preparing lessons, worksheets and unit tests, in English, Hindi
or Sanskrit medium. They do not sign in and they are not asked to learn anything: they type
a question and get an answer with the page number next to it.

**What it is not.** Not a chatbot for pupils, and not a general-knowledge model. If the
books do not answer the question it says so rather than inventing something — and the
questions it had to refuse are collected, so a head teacher can see what the shelf is
missing.

**Contents** — [How it works](#how-it-works) · [Setup](#1-setup-one-command) ·
[Use it](#3-use-it) · [Serve it to a school](#serve-it-one-resident-process) ·
[The admin surface](#the-admin-surface-one-secret-per-box) ·
[Settings](#settings-configsettingsyaml) · [Data layout](#data-layout) ·
[Decisions and why](docs/DECISIONS.md)

## How it works

<p align="center"><img src="docs/img/ingest.svg" width="100%" alt="Build the index: books, import, extract, chunk, index"></p>

The books are processed once: text is pulled from each page, split into ~220-word passages,
and stored in a hybrid index (`BAAI/bge-m3` vectors for meaning, BM25 for exact words).

<p align="center"><img src="docs/img/ask.svg" width="100%" alt="Answer a question: prepare, hybrid search, top 6 chunks, local LLM, copy guard, cited answer"></p>

A question searches that index both ways, the two rankings are fused (RRF), and the six best
passages go to the local LLM (`gemma4:12b` via Ollama, or Claude). The answer must cite them,
and a copy guard holds it to one quote's worth of the book's own words in total.

The same passages carry the book's **figures**. Only the page, the box on it and the caption
are stored — about 200 bytes a figure — and the picture is cropped out of the PDF when it is
asked for, so the index costs no image storage. If the text alone cannot answer and the model
can see images, those crops are attached and the question is asked a second time.

Books: [IWontHug/ncert-textbooks](https://huggingface.co/datasets/IWontHug/ncert-textbooks)
on Hugging Face (official NCERT chapter PDFs), topped up from ncert.nic.in: 154 books for
classes 9–12, English/Hindi/Sanskrit medium, core subjects (science, maths, social
science, languages, commerce, humanities, CS/IP, biotechnology). Urdu-medium, vocational,
arts, music and crafts books are left out. Neither the books nor `data/` are in this git repo.

## 1. Setup (one command)

**Linux / macOS / Jetson**
```bash
git clone https://github.com/FLagbusted/ncert-rag && cd ncert-rag
./setup.sh school
```

**Windows 10/11** (PowerShell; needs Python 3.10+ from python.org)
```powershell
git clone https://github.com/FLagbusted/ncert-rag; cd ncert-rag
powershell -ExecutionPolicy Bypass -File setup.ps1 -Tenant school
```

The setup script:
1. creates `.venv` and installs `requirements.txt` (Jetson: keeps the JetPack CUDA torch);
2. installs Ollama if it's missing (macOS: install the app from ollama.com first), then pulls
   `gemma4:12b` and `BAAI/bge-m3`;
3. downloads the books from Hugging Face into `Dataset/`, then fetches any missing book from
   ncert.nic.in (the server drops large zips often; re-running retries only what's missing);
4. runs `init`, `import-ncert` and `ingest` for the tenant (`school` here).

While the HF dataset is private, log in first with an account that can access it:
`.venv/bin/hf auth login` (Windows: `.venv\Scripts\hf.exe auth login`).
Indexing takes minutes on a GPU and an hour or more on CPU. Re-running setup skips
finished steps. Override defaults with `MODEL=...` or `DATASET_REPO=...`.

## 2. Manual steps (what setup runs)

```bash
.venv/bin/hf download IWontHug/ncert-textbooks --repo-type dataset --local-dir Dataset
python scripts/fetch_ncert.py Dataset               # missing books; or: Dataset 12 / Dataset leph1 leph2
./rag init         --tenant school
./rag import-ncert --tenant school Dataset --dry-run   # review the mapping
./rag import-ncert --tenant school Dataset             # symlinks into data/ (--copy on Windows)
./rag check        --tenant school                     # names, allowlist, licence file
./rag ingest       --tenant school                     # extract -> chunk -> index
./rag reindex      --tenant school                     # re-chunk + re-index only (no PDF reading)
```

Use only official NCERT files (`leph101.pdf`). Whole-book PDFs from other sites
(`NCERT-Class-12-Physics-Part-1.pdf`) are skipped by the importer, with a warning.

## 3. Use it

```console
$ ./rag ask --tenant school --class 10 --subject science "What is the function of the stomata?"
Stomata are tiny pores located on the surface of leaves that facilitate the exchange of
gases, which is necessary for photosynthesis [S2]. Additionally, these pores allow for the
loss of water from the plant [S1]. The opening and closing of these pores is controlled by
guard cells, which swell to open the pore when water flows into them and shrink to close it [S1].
  - [S2] NCERT Class 10 Science (jesc1, english, 2026-27), Ch. 5, pp. 4–5
  - [S1] NCERT Class 10 Science (jesc1, english, 2026-27), Ch. 5, p. 5
```

(~70 s on the AGX Orin, mostly model loading.)

A citation names the book it came from, by code always and by title where
`src/ncert_rag/books.py` has one (138 of the 154 books today). This matters more than it
looks: class, subject and medium do **not** identify a book here — 52 of the 81
(class, subject, medium) groups hold more than one, and 254 (class, subject, medium,
chapter) labels name two different books — so `Ch. 4, p. 3` alone could send a teacher to
the wrong book. On screen the page image is one press away; on a printed worksheet the
code is all they have. Above, the title would only repeat the subject so it is dropped;
where it says something new it reads `Class 12 Political-Science — Politics in India since
Independence (leps2, english, 2026-27)`. Run `python scripts/citation_ambiguity.py
<tenant>` for the counts on your own corpus, and `python scripts/book_titles.py <tenant>`
to draft a title for a book the table does not have.

```bash
./rag ask   --tenant school --class 11 --subject physics --chapters 8 "What is Young's modulus?"
./rag paper --tenant school --blueprint config/blueprints/class10_unit_test.yaml --chapters 6 7
./rag eval  --tenant school --gold eval/gold/10_science_english.jsonl -k 5   # needs a gold file
./rag flags --tenant school                      # answers teachers reported wrong
./rag coverage --tenant school                   # what the books did not answer
```

Answers also list the book's own figures for the question: those on the cited pages first,
then figures from the rest of the retrieved passages whose caption shares two words with
the question — or one, when one word is all the question has, so that `हृदय का नामांकित
चित्र बनाइए।` can still be shown the heart. "Draw a labelled diagram of X" is answered with the parts to label and the
figure, even when nothing is cited — the figure is the answer there. If the text alone
covers nothing and the model can see images, the figures offered are cropped and attached
and the question is asked once more, so the labels printed inside the diagram can be read
and cited to the page they are printed on. `--save-figures DIR` writes the figures as
PNGs, cropped from the PDF on demand:

```console
Figures:
  - Fig. 5.1 Cross-section of a leaf (Class 10 Science, Ch. 5, p. 83)
      saved figs/jesc1_ch05_fig5.1.png
```

### Serve it (one resident process)

<p align="center"><img src="docs/img/serve.svg" width="100%" alt="Serving it in a school: one resident process, a teacher page with no sign-in, a printable worksheet, and an admin surface behind one secret"></p>

```bash
./rag serve --tenant school                 # http://127.0.0.1:8000
./rag serve --tenant school --host 0.0.0.0   # the staffroom LAN; teachers do not sign in
```

A cold `rag ask` spends ~9 s loading the index and ~15 s loading the embedder before the
model is asked; `serve` loads both once. Warm answers take ~5-25 s. It gives a plain web
page for teachers plus a JSON API: `GET /health`, `POST /ask`
`{question, class, subject, medium, chapters}` -> answer, citations and figures,
`GET /figure?doc=<doc_id>&number=<n>` -> PNG cropped from the PDF, and
`POST /worksheet.pdf` `{title, lines, answer_key, items: [{question, answer, citations,
figures}]}` -> a printable PDF. Standard library only, so it needs nothing installed
beyond the engine; keep it on the LAN, not the internet.

Teachers are not asked to sign in. That is a decision (DECISIONS 37): a box that holds no
accounts and stores no personal data stays outside the DPDP Act, and the worksheet a
teacher is building lives in their own browser, never on the server.

### The admin surface (one secret per box)

```bash
./rag admin-secret --tenant school               # prints the secret once; stores only its hash
./rag serve --tenant school --host 0.0.0.0 \
            --admin --origin http://<lan-ip>:8000   # mounts /admin
./rag coverage --tenant school                   # the same report, without a server
```

Without `--admin` every `/admin` path is a 404, which is how the box ships. With it,
`/admin` shows **what the books did not answer** (built from the questions the server
abstained on), the answers teachers reported wrong, and this box's state — index age,
chunk and figure counts, log sizes. One button archives both logs into `outputs/` and
empties them; nothing else on the box can be changed from a browser. An index rebuild is
deliberately *not* there: it is a 1.5-hour job that would hold the GPU and the index the
teachers are using, so it stays `./rag reindex` at the box.

The secret is one per box, not one per person — a user table is the one thing that would
put a box holding no personal data back inside the DPDP Act. There is no recovery path
other than `--rotate`, by design. The gate is `scrypt` (n=2^17, ~0.6 s), an opaque session
cookie (`Path=/admin; HttpOnly; SameSite=Strict`, idle 30 min, absolute 8 h), a
per-session `X-CSRF-Token`, an exact `Origin` match against `--origin`, and a lockout —
ten wrong guesses in fifteen minutes locks the box for fifteen, fifty needs `--rotate` at
the machine. Outcomes go to `logs/admin-audit.log` (0600); the secret, the session token
and the CSRF token never do. **Plain HTTP on a LAN is a documented risk acceptance, not a
mitigation**: anyone on the segment can read the page and the secret, so put `--admin`
behind Tailscale or a local certificate. The page says so at the top of every session.
The full reasoning and the parameter table are in
`reports/Offline school server auth design.md`.

On the page, each answer can be added to a **worksheet**: the questions print first, each
with the book's own figure and ruled space to write on, and the answer key starts on its
own page so it can be kept back. Question text is editable before printing. The PDF
embeds a Devanagari font (`worksheet.font` in `config/settings.yaml`, auto-detected
otherwise), because Hindi has to be shaped rather than written glyph by glyph.

`ask` filters: `--class`, `--subject`, `--medium`, `--chapters`. `paper` writes to
`data/tenants/<tenant>/outputs/`. `./rag` uses `.venv`, sets `PYTHONPATH`, starts Ollama if
it isn't running and sets `HF_HUB_OFFLINE=1`; on Windows use `.\rag.ps1`. Without the launcher:
`PYTHONPATH=src python -m ncert_rag.cli ...`.

Tests (synthetic text only): `PYTHONPATH=src pytest -q`

## Jetson notes

`setup.sh` detects a Jetson (`/etc/nv_tegra_release`) and runs `scripts/setup_jetson.sh`:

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
| `llm.vision_options` | `{num_gpu: 0}` | Ollama options for the figure-reading call only. The Jetson CUDA build cannot run the vision encoder on the GPU at all, so the crop is read on the CPU (~150 s, paid only by a question the text cannot answer); `{}` or dropping the key uses the normal options |
| `index.store_chunk_text` | `true` | `false` keeps only vectors + page pointers; answers cite pages without quoting |
| `copy_guard.max_shared_words` | 12 | generated text sharing this many consecutive words with the source is regenerated, then falls back to page citations |
| `copy_guard.max_quote_words` | 40 | how many words of the book an answer may repeat word for word **in total**, across however many runs — a definition, a law, a formula, a list of solvents. Runs are found by matching the text, not by quote marks, and each is shown in quotes; the answer must cite its sources or nothing is allowed. Copy more than this in total and the answer is guarded. Question papers never quote. 0 turns quoting off |

Small local models cite unreliably with long IDs, so retrieved chunks are tagged `S1..Sn`
in the prompt and mapped back to pages afterwards. Hindi questions over English-medium
books translate only the question, never book text.

## Data layout

<p align="center"><img src="docs/img/data-layout.svg" width="100%" alt="Data layout: sources, extracted, chunks, index, outputs, logs"></p>

```
data/tenants/<tenant>/
├── sources/<publisher>/LICENCE_BASIS.yaml
│   └── <publisher>/class<NN>/<medium>/<subject>/<book_code>_<edition>/ch<NN>.pdf
│         e.g. ncert/class10/english/science/jesc1_2026-27/ch06.pdf
├── extracted/<same path>/ch<NN>.pages.jsonl
├── chunks/<same path>/ch<NN>.chunks.jsonl
├── index/            vectors.npy, meta.jsonl, bm25.json, manifest.json
├── figures/<same path>/ch<NN>.figures.jsonl   page, box, number, caption per figure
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
- End-of-chapter exercises and figure captions are not indexed as text. Figures are located
  (page, box, caption; no image files) by `ingest`, or by `rag figures` for an existing index.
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
