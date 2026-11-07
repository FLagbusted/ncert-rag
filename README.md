# ncert-rag

Ask a question about an NCERT textbook, get an answer that tells you the book, the chapter
and the printed page it came from. Runs offline, on one machine.

**What it is.** One box — a Jetson in the staffroom, or any machine with a GPU — holds all
154 NCERT textbooks for classes 9–12 and answers questions about them. Every answer says
which book, chapter and *printed* page it came from, so you can check it against the book on
the shelf. It shows the book's own diagrams next to the answer, and prints the lot as a
worksheet with an answer key. Nothing leaves the building: no internet, no accounts, no
pupil names, no cloud service.

**Who it is for.** Teachers making lessons, worksheets and unit tests, in English, Hindi or
Sanskrit medium. There is no sign-in and nothing to learn: type a question, read the answer,
check the page.

**What it is not.** Not a chatbot for pupils, and not a general-knowledge model. If the
books don't answer a question it says so instead of making something up — and those
questions are kept, so a head teacher can see what the shelf is missing.

**Contents** — [How it works](#how-it-works) · [Setup](#setup) · [Use it](#use-it) ·
[Serve it to a school](#serve-it) · [The admin page](#the-admin-page) ·
[Settings](#settings) · [Data layout](#data-layout) ·
[What the box stores](reports/data-protection-record.md) ·
[Decisions and why](docs/DECISIONS.md)

## How it works

<p align="center"><img src="docs/img/ingest.svg" width="100%" alt="Build the index: books, import, extract, chunk, index"></p>

The books are read once. Each page's text is pulled out, cut into passages of about 220
words, and stored in an index that can be searched two ways: by meaning (`BAAI/bge-m3`) and
by exact words (BM25).

<p align="center"><img src="docs/img/ask.svg" width="100%" alt="Answer a question: prepare, hybrid search, top 6 chunks, local LLM, copy guard, cited answer"></p>

A question is searched both ways, the two lists are merged, and the six best passages go to
the model on the box (`gemma4:12b` through Ollama, or Claude). The answer has to cite those
passages, and a copy guard stops it reprinting more than a quote's worth of the book.

Those passages bring the book's **figures** with them. Only the page, the box on it and the
caption are stored — about 200 bytes a figure — and the picture is cut out of the PDF when
someone asks for it. If the text can't answer and the model can see pictures, the crops are
attached and the question asked again.

The books come from [IWontHug/ncert-textbooks](https://huggingface.co/datasets/IWontHug/ncert-textbooks)
(official NCERT chapter PDFs), topped up from ncert.nic.in: 154 books, classes 9–12,
English/Hindi/Sanskrit medium, core subjects. Urdu-medium, vocational, arts, music and
crafts books are left out. Neither the books nor `data/` are in this repo.

## Setup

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

That makes `.venv`, installs Ollama if it is missing, pulls the two models, downloads the
books, and builds the index for the tenant — `school` above. Indexing takes minutes on a
GPU, an hour or more on a CPU; running setup again skips what is already done.

**It will stop once, on purpose.** NCERT material may only be indexed after the school
says on what basis it holds it, and no script can sign that for you. Setup puts the
template at `data/tenants/<tenant>/sources/ncert/LICENCE_BASIS.yaml`, tells you so, and
stops. Fill in `basis` (`school_own_copy` or `written_permission`), `declared_by` and
`date`, then run `./setup.sh school` again and it carries on from there.

**Where the books come from.** Setup tries three things in order, and any one is enough:

1. **A folder you already have.** Put the official chapter PDFs under `Dataset/` and setup
   skips downloading entirely — the route for a school with the books on a USB stick, or a
   second box being set up from the first.
2. **A Hugging Face mirror.** `DATASET_REPO` names it and defaults to the maintainer's,
   which is private — so for anyone else this step fails and setup carries on to 3. The
   point of a mirror is that **ncert.nic.in goes down, and drops large zips when it is
   up**; a copy you control does not. Once a box has the books, make your own:

   ```bash
   .venv/bin/hf upload <you>/ncert-textbooks Dataset --repo-type dataset --private
   DATASET_REPO=<you>/ncert-textbooks ./setup.sh school     # on the next box
   ```
   (`hf auth login` first; re-running the upload resumes where it stopped.)
3. **ncert.nic.in**, which needs no account. `scripts/fetch_ncert.py` pulls each book's
   chapter zip, retries the drops, and fills in whatever the routes above missed. If the
   site is down this is the step that fails, which is what routes 1 and 2 are for.

<details>
<summary>The same steps by hand</summary>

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

`import-ncert` takes the files named as ncert.nic.in names them (`kech201.pdf`, any folder
layout) and puts them where the tenant expects; part-2 books carry on the chapter numbering
(`kech201` → chapter 7). Use the official per-chapter PDFs — whole-book PDFs from other
sites are skipped, with a warning. `MODEL=...` and `DATASET_REPO=...` override the defaults.
</details>

## Use it

```console
$ ./rag ask --tenant school --class 10 --subject science "What is the function of the stomata?"
Stomata are tiny pores located on the surface of leaves that facilitate the exchange of
gases, which is necessary for photosynthesis [S2]. Additionally, these pores allow for the
loss of water from the plant [S1]. The opening and closing of these pores is controlled by
guard cells, which swell to open the pore when water flows into them and shrink to close it [S1].
  - [S2] NCERT Class 10 Science (jesc1, english, 2026-27), Ch. 5, pp. 4–5
  - [S1] NCERT Class 10 Science (jesc1, english, 2026-27), Ch. 5, p. 5
```

(~70 s on the AGX Orin, nearly all of it loading the model. `serve` pays that once — see
below.)

Every citation carries the book's code, and its title where `src/ncert_rag/books.py` has one
(138 of 154). The code is there because class, subject and medium don't pick out one book —
two different Class 12 Politics books both have a chapter 4, so `Ch. 4, p. 3` alone could
send a teacher to the wrong shelf.

```bash
./rag ask   --tenant school --class 11 --subject physics --chapters 8 "What is Young's modulus?"
./rag paper --tenant school --blueprint config/blueprints/class10_unit_test.yaml --chapters 6 7
./rag flags --tenant school                      # answers teachers reported wrong
./rag coverage --tenant school                   # what the books did not answer
./rag eval  --tenant school --gold eval/gold/10_science_english.jsonl -k 5
```

An answer also lists the book's figures for that question, and `--save-figures DIR` writes
them out as PNGs. "Draw a labelled diagram of X" is answered with the parts to label and the
figure, even when nothing is cited — there, the figure *is* the answer.

## Serve it

<p align="center"><img src="docs/img/serve.svg" width="100%" alt="Serving it in a school: one resident process, a teacher page with no sign-in, a printable worksheet, and an admin surface behind one secret"></p>

```bash
./rag serve --tenant school                  # http://127.0.0.1:8000
./rag serve --tenant school --host 0.0.0.0   # the staffroom LAN; teachers do not sign in
```

One resident process: it loads the index and the models once, then answers in 5–25 s. It
gives teachers a plain web page, and a small API — `GET /health`, `POST /ask`,
`GET /figure?doc=<doc_id>&number=<n>` for a PNG cut from the PDF, and `POST /worksheet.pdf`
for something to take to the photocopier. Standard library only, so nothing extra has to be
installed. Keep it on the school LAN, not on the internet.

Teachers don't sign in, and that is on purpose: a box with no accounts and no personal data
stays outside the DPDP Act, and the worksheet a teacher is building stays in their own
browser. [What the box stores](reports/data-protection-record.md) is one page you can hand
to a parent or an inspector.

On the teacher's page, any answer can be added to a **worksheet**: questions first, each with
the book's figure and ruled space to write on, answer key on its own page so it can be held
back. The PDF carries a Devanagari font with it, because Hindi has to be shaped properly,
not written letter by letter.

### Keep it running

Started by hand, `serve` stops when you close the terminal — fine for a trial, not for a
staffroom. To have it come back by itself after a reboot or a power cut:

```bash
mkdir -p ~/.config/systemd/user && cp deploy/ncert-rag.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ncert-rag
sudo loginctl enable-linger $USER     # without this it waits until someone logs in
```

Edit the paths in the file first if the repo is not in `~/rag/ncert-rag`. When it is not
answering, three commands say why:

```bash
systemctl --user status ncert-rag        # is it running, and what did it say as it died
curl -s localhost:8000/health            # is it loaded (chunk count) or still starting
journalctl --user -u ncert-rag -n 50     # one line per request, and any error
```

For about 25 seconds after a restart nothing answers at all: the index and the embedder
load before the port opens, so a browser says it cannot connect rather than waiting. When
`/health` replies, it is ready.


## The admin page

```bash
./rag admin-secret --tenant school               # prints the secret once; stores only its hash
./rag serve --tenant school --host 0.0.0.0 \
            --admin --origin http://<lan-ip>:8000   # mounts /admin
./rag coverage --tenant school                   # the same report, without a server
```

Without `--admin` every `/admin` address is a 404 — that is how the box ships. With it,
`/admin` shows what the books did not answer, the answers teachers reported wrong, and how
the box is doing: index age, chunk and figure counts, log sizes. One button files both logs
into `outputs/` and empties them; nothing else can be changed from a browser.

One secret for the box, not one per person, because a list of users is the one thing that
would bring a box holding no personal data back under the DPDP Act. If it is lost, `--rotate`
is the only way back. Behind the door: `scrypt`, a session cookie that means nothing on its
own, a CSRF token, an exact `Origin` match and a lockout after ten wrong guesses.

**Plain HTTP on a LAN is a risk we are accepting, not one we have fixed**: anyone on that
network can read the page and the secret, so put `--admin` behind Tailscale or a local
certificate. The page says so at the top of every session. Reasoning and parameters:
`reports/Offline school server auth design.md`.

## Settings

`config/settings.yaml`:

| key | default | note |
|---|---|---|
| `embedding.backend` | `bge-m3` | `hashing` for offline tests |
| `retrieval.top_k` / `rrf_k` | 6 / 60 | |
| `llm.provider` | `ollama` | `anthropic` or `echo` (tests) |
| `llm.num_ctx` | 16384 | must fit every retrieved passage; Ollama cuts them off silently |
| `llm.vision_options` | `{num_gpu: 0}` | for the figure-reading call only; the Jetson CUDA build can't run the vision encoder on the GPU at all, so the crop is read on the CPU (~150 s) |
| `index.store_chunk_text` | `true` | `false` keeps only vectors and page pointers; answers still cite pages, without quoting |
| `copy_guard.max_shared_words` | 12 | an answer sharing this many words in a row with the book is written again, then falls back to page numbers only |
| `copy_guard.max_quote_words` | 40 | how much of the book an answer may repeat word for word **in total**. Each copied run is shown in quotes and must be cited. Question papers never quote; 0 turns quoting off |

Other notes: passages are tagged `S1..Sn` in the prompt, because small local models cite
badly when the labels are long. A Hindi question about an English-medium book translates the
question only, never the book. On a Jetson, leave `llm.think: false` — thinking mode is
about 10x slower — and `.venv` uses the system CUDA torch.

## Data layout

<p align="center"><img src="docs/img/data-layout.svg" width="100%" alt="Data layout: sources, extracted, chunks, index, outputs, logs"></p>

```
data/tenants/<tenant>/
├── sources/<publisher>/LICENCE_BASIS.yaml
│   └── <publisher>/class<NN>/<medium>/<subject>/<book_code>_<edition>/ch<NN>.pdf
│         e.g. ncert/class10/english/science/jesc1_2026-27/ch06.pdf
├── extracted/<same path>/ch<NN>.pages.jsonl    page text, pdf + printed page number
├── chunks/<same path>/ch<NN>.chunks.jsonl      passage, book, chapter, section, pages
├── index/            vectors.npy, meta.jsonl, bm25.json, manifest.json
├── figures/<same path>/ch<NN>.figures.jsonl    page, box, number, caption per figure
├── outputs/          generated papers, answer keys, filed logs
├── auth/             admin.json (scrypt record), keys.json — 0600, only with --admin
└── logs/             provenance.jsonl, flagged.jsonl, abstentions.jsonl, admin-audit.log
question_bank/class<NN>/<subject>/ch<NN>.jsonl   # original questions, safe to commit
eval/gold/<class>_<subject>_<medium>.jsonl       # gold questions + expected pages
```

`check` and `ingest` hold the line on:

- `class01`–`class12`; medium `english` | `hindi` | `sanskrit`; subject in lower case.
- Only files matched by `config/allowlist.yaml` are read.
- Every publisher folder needs `LICENCE_BASIS.yaml` (template:
  `config/LICENCE_BASIS.example.yaml`). NCERT: `school_own_copy` or `written_permission`.
- A new edition gets its own folder; editions never mix in one index.
- End-of-chapter exercises and figure captions aren't indexed as text.
- Hindi uses the official Hindi-medium edition; Kruti Dev pages are marked
  `"font": "krutidev"`.

Tests (synthetic text only): `PYTHONPATH=src pytest -q`. Without the `./rag` launcher:
`PYTHONPATH=src python -m ncert_rag.cli ...` (on Windows, `.\rag.ps1`).
