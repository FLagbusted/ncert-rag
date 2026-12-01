# How NCERT RAG works

## System architecture

![NCERT RAG builds or restores a tenant index, ranks passages locally and returns cited answers, textbook pages, figures and worksheets.](img/ncert-rag-architecture.svg)

The one-time setup builds an index from chapter PDFs or restores the pinned Hugging Face release. During teaching, the school server reads the saved index for retrieval and opens the original PDFs for page and figure views. [Prepared setup and recovery](SETUP.md#recover-a-setup-or-restore-the-baseline) · [Paper figure and export guide](PAPER_FIGURES.md)

## Index and retrieve

The index extracts chapter PDFs page by page and groups the text into passages of about 220 words. BGE-M3 matches by meaning and BM25 matches by wording. Reciprocal rank fusion combines the results and passes the top six passages to the local Ollama model by default. [Index settings](../config/settings.yaml) · [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3)

![Extract, chunk and index the books](img/ingest.svg)

The answer cites the book code, edition, chapter and printed page. Book codes disambiguate chapters across books in the same subject. The copy guard limits verbatim reuse. Figure records store the page, crop box and caption. The server crops figures from the PDF when the browser requests them. A vision-capable model can read relevant figures when the text is insufficient. [Book titles and codes](../src/ncert_rag/books.py) · [Design decisions](DECISIONS.md)

![Search the index and generate a cited answer](img/ask.svg)

The prepared set covers 154 books in the core subjects for Classes 9–12 across English, Hindi and Sanskrit. It includes chapter PDFs from the maintainer's textbook mirror and the official NCERT site. A school can also build an index from its own set of chapter PDFs. [Textbook mirror](https://huggingface.co/datasets/IWontHug/ncert-textbooks) · [Official NCERT catalogue](https://ncert.nic.in/textbook.php) · [Build from chapter PDFs](SETUP.md#build-from-chapter-pdfs)

## Runtime settings

| Setting | Default | When to change it |
| --- | --- | --- |
| `embedding.backend` | `bge-m3` | Use `hashing` for tests. |
| `retrieval.top_k` / `rrf_k` | `6` / `60` | Run the evaluation suite before tuning retrieval. |
| `llm.provider` | `ollama` | `anthropic` selects the hosted provider. `echo` is for tests. |
| `llm.num_ctx` | `16384` | Keep room for the retrieved passages. |
| `llm.vision_options` | `{num_gpu: 0}` | Keeps the figure-reading call on CPU for the Jetson build. |
| `index.store_chunk_text` | `true` | Set to `false` to retain vectors and page pointers only. |
| `copy_guard.max_shared_words` / `max_quote_words` | `12` / `40` | Adjust copy limits. Set `max_quote_words` to `0` to disable quotes. |
| `worksheet.font` | automatic | Set a local Devanagari-capable font path if needed. |

The Jetson setup uses the system CUDA PyTorch. It leaves model thinking disabled by default and gives figure reading a longer timeout. [Jetson setup](../scripts/setup_jetson.sh) · [All runtime settings](../config/settings.yaml) · [Evaluation guide](../eval/README.md)

## Tenant data

```text
data/tenants/<tenant>/
  sources/<publisher>/LICENCE_BASIS.yaml
  sources/<publisher>/class<NN>/<medium>/<subject>/<book_code>_<edition>/ch<NN>.pdf
  extracted/     page text and printed page numbers
  chunks/        passages with source metadata
  index/         vectors, metadata, BM25 and index manifest
  figures/       crop coordinates and captions
  outputs/       generated papers, answer keys and archived logs
  auth/          admin secret hash and signing keys when admin is enabled
  logs/          provenance, flags, missing topics and admin audit
```

![Files in a school's data directory](img/data-layout.svg)

Imports follow the publisher allowlist and declaration. Keep each edition in its own folder. The text index excludes end-of-chapter exercises and figure captions. Hindi uses the official Hindi-medium edition and marks Kruti Dev pages during extraction. Textbooks and tenant data live under ignored paths. [Allowlist](../config/allowlist.yaml) · [Ignored paths](../.gitignore) · [Data storage record](../reports/data-protection-record.md)

Run synthetic tests with `PYTHONPATH=src pytest -q`. To invoke the CLI directly, use `PYTHONPATH=src python -m ncert_rag.cli --help`.
