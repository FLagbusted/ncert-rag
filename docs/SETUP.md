# Set up NCERT RAG

Install on the computer that will serve the teacher page. Have Git, Python 3.10+ and internet access for the first setup. Windows setup uses PowerShell, the `py` launcher and WinGet. On macOS, install and open Ollama once before running the script. [Python downloads](https://www.python.org/downloads/) · [Microsoft WinGet guide](https://learn.microsoft.com/en-us/windows/package-manager/winget/) · [Ollama for macOS](https://docs.ollama.com/macos)

Sign in to GitHub with access to the private code repository. Clone it or choose **Code → Download ZIP**, extract the archive and open a terminal in the extracted folder. [GitHub cloning guide](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository) · [GitHub ZIP instructions](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives)

```sh
git clone https://github.com/FLagbusted/ncert-rag.git
cd ncert-rag
```

## Use the prepared index

Choose this route if your Hugging Face account can read the private release. It includes 1,250 chapters and 45,293 indexed chunks and skips extraction and embedding. Allow about 4 GB for the release download, plus space for the models, dependencies and local index. [Prepared release](https://huggingface.co/datasets/IWontHug/ncert-rag-ready) · [Pinned revision](../config/prepared.yaml)

1. Run the setup command for your platform. On a fresh install it creates `data/tenants/school/sources/ncert/LICENCE_BASIS.yaml` and stops for the declaration.

   | Platform | Setup command |
   | --- | --- |
   | Linux, macOS, Jetson | `./setup.sh school --prepared` |
   | Windows PowerShell | `powershell -ExecutionPolicy Bypass -File setup.ps1 -Tenant school -Prepared` |

2. Have the school's representative fill in `basis` (`school_own_copy` or `written_permission`), `declared_by` and `date`. For written permission, also fill in `reference`. [Declaration template](../config/LICENCE_BASIS.example.yaml)
3. Sign in with a token that can read the release. Run `.venv/bin/hf auth login` on Linux, macOS or Jetson, or `.\.venv\Scripts\hf.exe auth login` in Windows PowerShell. A read token supplied through `HF_TOKEN` also works. [Hugging Face authentication](https://huggingface.co/docs/huggingface_hub/quick-start#authentication) · [Token permissions](https://huggingface.co/docs/hub/en/security-tokens)
4. Rerun the setup command. When setup prints `Done`, start the app. [Start the teacher page](#start-the-teacher-page)

If you already have the matching official chapter PDFs, set `DATASET_DIR` before running setup to reuse them. Setup checks the files against the prepared index. Keep `data/prepared/` on the server so citations can open the source PDFs. Use a fresh tenant name for a separate install alongside an existing index.

## Recover a setup or restore the baseline

Fix the problem, rerun setup, then verify the result before switching the school server to it.

| If setup stops because… | Do this, then rerun |
| --- | --- |
| The school declaration is missing or incomplete | Complete the `LICENCE_BASIS.yaml` for the tenant named in the message. Rerun the same setup command. |
| The private release cannot be downloaded | Check network access and sign in with a Hugging Face token that can read `IWontHug/ncert-rag-ready`. Rerun the prepared setup for the same tenant. |
| The disk is full | Free up space, or point `DATASET_DIR` at the matching PDFs on disk or on an attached drive to avoid downloading a second copy. Leave space for the archive, the restored index and any models still to download. |
| The prepared archive checksum fails | Move `prepared.zip` out of the pinned revision's directory under `data/prepared/`. Rerun prepared setup to fetch a fresh archive. |
| A chapter PDF is missing or has a different checksum | Point `DATASET_DIR` at the matching official chapter PDFs, or clear it to let prepared setup download the release's PDFs. Rerun prepared setup. |
| The tenant already contains data, or its installed index was changed during testing | Choose a fresh tenant, such as `school-baseline`, and rerun prepared setup with that name. Fill in the declaration for that tenant when prompted. |
| The release is unavailable and you have chapter PDFs | Follow the local-folder build steps below. This rebuilds the index from the PDFs you supply. Use the pinned prepared release when you need the verified baseline files byte for byte. |

To restore the verified baseline after changing the code, start from a separate checkout of GitHub commit `22e29e1ca60e59a15f4ee3f287eae305f080b124`. Its `config/prepared.yaml` selects the matching Hugging Face revision. Run prepared setup for `school-baseline` and keep the existing tenant available until you have checked the restored one. [Baseline code](https://github.com/FLagbusted/ncert-rag/tree/22e29e1ca60e59a15f4ee3f287eae305f080b124) · [Baseline dataset](https://huggingface.co/datasets/IWontHug/ncert-rag-ready/tree/30ce251d547f454b6eeb605b7818db0d1df25ce6)

On Linux, macOS or Jetson, run these from the existing Git checkout. After any setup stop, complete the corresponding step above and rerun `./setup.sh school-baseline --prepared`. On Windows, use the PowerShell setup command with `-Tenant school-baseline -Prepared`.

```sh
git worktree add --detach ../ncert-rag-baseline 22e29e1ca60e59a15f4ee3f287eae305f080b124
cd ../ncert-rag-baseline
./setup.sh school-baseline --prepared
```

Use a free port to test the restored tenant while the current server is running. On Windows, use `rag.ps1` with the same arguments.

```sh
./rag check --tenant school-baseline
./rag serve --tenant school-baseline --port 8012
```

For the pinned baseline, `check` should report **1,250 files ready and zero problems**. Open `http://127.0.0.1:8012/health` and check for **45,293 chunks**. Ask a question with a known answer and open its cited page and diagram. After a local rebuild, compare the chapter count to your intended book set and verify the citation the same way. Once these checks pass, use the recovered tenant in the regular serve command or service unit. [School server operations](OPERATIONS.md#serve-on-the-school-network)

Keep separate copies of local edits, tenant logs, outputs, admin state and the school declaration if you need to restore them. The prepared release supplies textbook and search files. Browser worksheet drafts are stored in the teacher's browser. [Data storage record](../reports/data-protection-record.md)

## Build from chapter PDFs

Run the same setup without `--prepared` on Linux, macOS or Jetson, or without `-Prepared` on Windows. Complete the school declaration when prompted and rerun setup. Allow an hour or more for CPU indexing. [Official NCERT chapter PDFs](https://ncert.nic.in/textbook.php)

| Source | Linux, macOS, Jetson | Windows PowerShell |
| --- | --- | --- |
| Official chapter PDFs in a local folder | `DATASET_DIR="/path/to/books" ./setup.sh school` | Set `$env:DATASET_DIR = 'D:\books'`, then run setup. |
| School-managed Hugging Face mirror | `DATASET_REPO=your-school/ncert-textbooks ./setup.sh school` | Set `$env:DATASET_REPO = 'your-school/ncert-textbooks'`, then run setup. |
| Project's default sources | `./setup.sh school` | `powershell -ExecutionPolicy Bypass -File setup.ps1 -Tenant school` |

Setup treats a school-managed mirror as its own book selection. Sign in as above for a private mirror. The default sources use the maintainer's mirror for part of Classes 9–11 and NCERT for the rest, including Class 12. If the NCERT site is unavailable, use chapter PDFs in a local folder. The local folder also works from a USB drive. [Source selection in the setup command](../src/ncert_rag/cli.py)

### Import or rebuild by hand

With the dependencies installed and the school declaration filled in, import the official chapter PDFs. The importer expects NCERT filenames such as `kech201.pdf` in any folder structure and maps Part 2 to the continuing chapter numbers. Use `--copy` to copy the files during import instead of creating symlinks. [Importer](../src/ncert_rag/cli.py)

```sh
./rag init --tenant school
./rag import-ncert --tenant school /path/to/books --dry-run
./rag import-ncert --tenant school /path/to/books
./rag check --tenant school
./rag ingest --tenant school
```

Use `./rag reindex --tenant school` to rebuild from already extracted pages. To fetch missing official chapters into a folder, run `python scripts/fetch_ncert.py /path/to/books`. If you choose a different Ollama model with `MODEL` at setup, set `llm.ollama_model` before serving. [NCERT fetcher](../scripts/fetch_ncert.py) · [Runtime settings](../config/settings.yaml)

## Start the teacher page

| Platform | Start command |
| --- | --- |
| Linux, macOS, Jetson | `./rag serve --tenant school` |
| Windows PowerShell | `powershell -ExecutionPolicy Bypass -File rag.ps1 serve --tenant school` |

Open [localhost:8000](http://localhost:8000/) on the server computer. Once the index and models have loaded, [localhost:8000/health](http://localhost:8000/health) reports the tenant and chunk count. [School network setup](OPERATIONS.md#serve-on-the-school-network)
