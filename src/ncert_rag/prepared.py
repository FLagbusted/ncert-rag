"""Install a pinned private release of source PDFs and their prepared index."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .config import REPO_ROOT, Tenant, load_yaml
from .ncert_import import plan_import
from .paths import BASIS_FILE, is_allowed, parse_source_path
from .pipeline import _sha256

SCHEMA = 1
INDEX_FILES = ("bm25.json", "manifest.json", "meta.jsonl", "vectors.npy")
DOC_FILES = (
    ("chunks", ".chunks.jsonl"),
    ("extracted", ".pages.jsonl"),
    ("figures", ".figures.jsonl"),
)


def prepared_files(sources: dict[str, str]) -> set[str]:
    files = {f"index/{name}" for name in INDEX_FILES}
    for relative in sources:
        doc = parse_source_path(relative).doc_id
        files.update(f"{folder}/{doc}{suffix}" for folder, suffix in DOC_FILES)
    return files


def embedding_id(settings: dict) -> dict:
    cfg = settings.get("embedding", {})
    return {"backend": cfg.get("backend", "hashing"), "model": cfg.get("model", "BAAI/bge-m3")}


def _fresh_tenant(tenant: Tenant, basis: Path) -> bool:
    return all(p == basis or (p.is_dir() and not p.is_symlink())
               for p in tenant.root.rglob("*"))


def _link_pdf(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        destination.symlink_to(source.resolve())
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _install(tenant: Tenant, basis: Path, snapshot: dict, archive: Path,
             pdfs: dict[str, Path], release: dict) -> None:
    if _sha256(archive) != snapshot["archive_sha256"]:
        raise ValueError("The prepared archive checksum does not match.")
    for name, expected in snapshot["sources"].items():
        pdf = pdfs.get(name)
        if pdf is None or not pdf.is_file() or _sha256(pdf) != expected:
            raise ValueError(f"Source PDF missing or different from the release: {name}")

    with TemporaryDirectory(dir=tenant.root.parent) as temp:
        stage = Tenant(tenant.name, Path(temp) / "stage")
        stage.init()
        with ZipFile(archive) as bundle:
            members = bundle.namelist()
            if len(members) != len(set(members)) or set(members) != prepared_files(pdfs):
                raise ValueError("The prepared archive contains unexpected or missing files.")
            bundle.extractall(stage.root)

        index = json.loads((stage.dir("index") / "manifest.json").read_text(encoding="utf-8"))
        if (index["chunks"] != snapshot["chunks"]
                or {f"{doc}.pdf" for doc in index["docs"]} != pdfs.keys()):
            raise ValueError("The prepared index does not match the source list.")

        for name, pdf in pdfs.items():
            _link_pdf(pdf, stage.dir("sources") / name)
        shutil.copy2(basis, stage.dir("sources") / "ncert" / BASIS_FILE)
        (stage.root / "prepared.json").write_text(json.dumps(release) + "\n", encoding="utf-8")

        if not _fresh_tenant(tenant, basis):
            raise ValueError("This tenant already has data. Choose a new tenant for prepared setup.")
        previous = Path(temp) / "previous"
        tenant.root.rename(previous)
        try:
            stage.root.rename(tenant.root)
        except OSError:
            previous.rename(tenant.root)
            raise


def restore(tenant: Tenant, basis: Path, settings: dict, allowlist: dict,
            dataset_dir: str | None = None) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    release = load_yaml(REPO_ROOT / "config" / "prepared.yaml")
    marker = tenant.root / "prepared.json"
    if (marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == release
            and all((tenant.dir("index") / name).is_file() for name in INDEX_FILES)):
        print("Prepared index already installed.")
        return
    if not _fresh_tenant(tenant, basis):
        raise ValueError("This tenant already has data. Choose a new tenant for prepared setup.")

    cache = tenant.root.parent.parent / "prepared" / release["revision"]
    download_args = {"repo_id": release["repo"], "repo_type": "dataset",
                     "revision": release["revision"], "local_dir": cache}
    try:
        print(f"Getting the pinned prepared release from {release['repo']}...", flush=True)
        manifest = Path(hf_hub_download(filename="release.json", **download_args))
        snapshot = json.loads(manifest.read_text(encoding="utf-8"))
        if snapshot["schema"] != SCHEMA or snapshot["embedding"] != embedding_id(settings):
            raise ValueError("This prepared release needs the default embedding settings.")
        sources = snapshot["sources"]
        if snapshot["chunks"] <= 0 or not sources or any(
            parse_source_path(name).publisher != "ncert" or not is_allowed(name, allowlist)
            for name in sources
        ):
            raise ValueError("The prepared release has sources outside this tenant's allowlist.")
        archive = Path(hf_hub_download(filename="prepared.zip", **download_args))
        if dataset_dir:
            plan, _ = plan_import(Path(dataset_dir).expanduser())
            local = {name: path for path, name in plan}
            pdfs = {name: local[name] for name in sources if name in local}
        else:
            snapshot_download(allow_patterns="sources/**/*.pdf", **download_args)
            pdfs = {name: cache / "sources" / name for name in sources}
    except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
        raise ValueError("Could not download the private release. Use a Hugging Face token "
                         "with read access and rerun setup.") from exc

    _install(tenant, basis, snapshot, archive, pdfs, release)
    print(f"Installed {snapshot['chunks']:,} prepared chunks and {len(sources):,} source chapters.")
