# ncert-rag

Ask a question about an NCERT textbook, get an answer that tells you the book, the chapter
and the printed page it came from. Runs offline, on one machine.

**What it is.** One box — a Jetson in the staffroom, or any machine with a GPU — holds all
154 NCERT textbooks for classes 9–12 and answers questions about them. Every answer says
which book, chapter and *printed* page it came from, so you can check it against the book on
the shelf. It shows the book's own diagrams next to the answer, and prints the lot as a
worksheet with an answer key. Teachers use it on the school network without accounts or
an internet connection.

**Who it is for.** Teachers making lessons, worksheets and unit tests, in English, Hindi or
Sanskrit medium. There is no sign-in and nothing to learn: type a question, read the answer,
check the page.

**What it is not.** Not a chatbot for pupils, and not a general-knowledge model. If the
books don't answer a question it says so instead of making something up — and those
questions are kept, so a head teacher can see what the shelf is missing.

**Contents** — [Demo](#demo) · [How it works](#how-it-works) · [Setup](#setup) · [Use it](#use-it) ·
[Serve it to a school](#serve-it) · [The admin page](#the-admin-page) ·
[Settings](#settings) · [Data layout](#data-layout) ·
[What the box stores](reports/data-protection-record.md) ·
[Decisions and why](docs/DECISIONS.md)

## Demo

| Cited answer and missing-topic report | Textbook diagram added to a worksheet |
| --- | --- |
| [![Answer about binomial nomenclature with a citation to Class 11 Biology, chapter 1, page 4](docs/demo/cited-answer.png)](docs/demo/cited-answer.png) | [![Labelled human heart diagram from Class 11 Biology with the worksheet addition confirmed](docs/demo/heart-diagram.png)](docs/demo/heart-diagram.png) |
| [Watch a cited answer and a Navier–Stokes question being reported (MP4)](docs/demo/cited-answer-and-report.mp4) | [Watch the heart diagram being added to a worksheet (MP4)](docs/demo/heart-diagram-to-worksheet.mp4) |

| Class 10 Science in English | कक्षा 10 विज्ञान · हिंदी |
| --- | --- |
| [![English answer on how guard cells open and close stomata, with the cited NCERT figure](docs/demo/stomata-english.png)](docs/demo/stomata-english.png) | [![Hindi answer about guard cells with citations to the English and Hindi editions of NCERT Class 10 Science](docs/demo/stomata-hindi.png)](docs/demo/stomata-hindi.png) |
| [Watch the English stomata demo (MP4)](docs/demo/stomata-english.mp4) | [Watch the Hindi stomata demo (MP4)](docs/demo/stomata-hindi.mp4) |

| Class 10 Maths · Arithmetic progressions | कक्षा 10 संस्कृतम् · शुचिपर्यावरणम् |
| --- | --- |
| [![Cited Class 10 Maths answer using an arithmetic progression to sum the first 40 positive multiples of 3](docs/demo/maths-arithmetic-progression.png)](docs/demo/maths-arithmetic-progression.png) | [![Sanskrit answer about pollution in शुचिपर्यावरणम् with a citation to Class 10 शेमुषी](docs/demo/sanskrit-shuchiparyavaranam.png)](docs/demo/sanskrit-shuchiparyavaranam.png) |
| [Watch the Maths worked example (MP4)](docs/demo/maths-arithmetic-progression.mp4) | [Watch the Sanskrit question and answer (MP4)](docs/demo/sanskrit-shuchiparyavaranam.mp4) |

See the [worksheet panel](docs/demo/worksheet-panel.png) and the [Hindi-labelled stomata diagram](docs/demo/stomata-hindi-diagram.png).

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

Run setup on **one** computer that will serve the teacher page. Install Git and Python 3.10+
first. On Windows, use PowerShell and make sure `winget` is available. The first setup needs
internet for dependencies, models and any textbook downloads. The code repository is private.
Use a GitHub account with access. On the repository page, you can also select **Code → Download ZIP**,
extract the folder, and open a terminal in it.

```bash
git clone https://github.com/FLagbusted/ncert-rag.git
cd ncert-rag
```

### Fast setup with the private Hugging Face release

Use this route if you have read access to the [private prepared dataset](https://huggingface.co/datasets/IWontHug/ncert-rag-ready).
It includes **1,250 NCERT chapters for Classes 9–12**, the **45,293 prepared chunks**,
and the search index. Setup downloads the files and skips extraction and embedding.
Allow about 4 GB for the download and additional space for the index, Python dependencies
and both models.

1. Start setup. On the first run, it creates
   `data/tenants/school/sources/ncert/LICENCE_BASIS.yaml` and stops for the school declaration.

   **Linux / macOS / Jetson**
   ```bash
   ./setup.sh school --prepared
   ```

   **Windows PowerShell**
   ```powershell
   powershell -ExecutionPolicy Bypass -File setup.ps1 -Tenant school -Prepared
   ```

2. A school representative fills in `basis` (`school_own_copy` or `written_permission`),
   `declared_by`, and `date`. Include `reference` if using written permission.
3. Sign in with a Hugging Face account that can read the private dataset. Use
   `.venv/bin/hf auth login` on Linux/macOS or `.\.venv\Scripts\hf.exe auth login`
   on Windows. If you already have a read token for the dataset, you can set `HF_TOKEN`
   in your setup environment instead. Each installer should use their own authorized account
   or a scoped read token supplied through a secure channel.
4. Run the same setup command again. Once it prints `Done`, [open the teacher page](#serve-it).

If the matching NCERT chapter PDFs are already on the computer, set `DATASET_DIR` to
their folder to avoid downloading the PDFs again. Setup checks that they match the prepared
index. Keep the downloaded `data/prepared/` folder on the server so citations can open the
source PDFs. Use a new tenant name to install alongside a tenant with an existing index.

### Build the index from your own books

Use `./setup.sh school` on Linux/macOS/Jetson or
`powershell -ExecutionPolicy Bypass -File setup.ps1 -Tenant school` on Windows.
Fill in the school declaration when setup asks, then rerun the same command.
Allow an hour or more for CPU indexing.

**Choose where to get the books before running setup.**

| Source | Linux / macOS / Jetson | Windows PowerShell |
|---|---|---|
| A folder of official chapter PDFs, including a USB drive | `DATASET_DIR="/path/to/books" ./setup.sh school` | `$env:DATASET_DIR = 'D:\books'` |
| A school-managed Hugging Face mirror | `DATASET_REPO=your-school/ncert-textbooks ./setup.sh school` | `$env:DATASET_REPO = 'your-school/ncert-textbooks'` |
| Default | `./setup.sh school` | Use the Windows setup command above |

On Windows, set the environment variable first and then run the setup command above. For
a private mirror, set `HF_TOKEN` in the setup environment or run `hf auth login` from
the project's virtual environment once it exists. Treat a school-managed mirror as the set
of books you want indexed. If no local folder is selected and the mirror cannot be
downloaded, setup tries NCERT's site.

The maintainer's default private mirror currently contains a subset of Classes 9–11. Setup
uses NCERT's site to fill in the remaining books, including Class 12. If the site is down,
use `DATASET_DIR` with the chapters you need or select a school-managed mirror that contains them.
The local-folder route skips both textbook download services. The first setup still needs
network access for dependencies and model downloads.

If your school has permission to keep a private mirror, you can create one from its
textbook folder with `hf upload your-school/ncert-textbooks /path/to/books --repo-type dataset --private`.
This route builds the index from those source PDFs on the school server.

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
sites are skipped, with a warning. If you set `MODEL` to choose a different Ollama model,
set it in the runtime environment too, or set `llm.ollama_model` in `config/settings.yaml`.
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

On Windows, run
`powershell -ExecutionPolicy Bypass -File rag.ps1 serve --tenant school --host 0.0.0.0`.
Find the server's LAN address with `hostname -I` on Linux or `ipconfig` on Windows.
From a teacher device on the same network, open `http://<server-LAN-address>:8000`.
Allow inbound TCP port 8000 on the school network if the server firewall blocks it.
Check `/health`, ask a known question, and print a sample worksheet before exam day.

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
