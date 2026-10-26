"""Glue: sources -> extracted -> chunks -> index, all inside one tenant folder."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .chunk import chunk_pages
from .config import Tenant
from .embed import get_embedder
from .extract import extract_pdf, fill_printed_pages, read_jsonl, write_jsonl
from .figures import extract_figures, figures_path, write_figures
from .index import Index
from .paths import load_basis, scan_sources


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_provenance(tenant: Tenant, docs) -> Path:
    """Append-only log: which file, which hash, on what declared basis, when."""
    out = tenant.dir("logs") / "provenance.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    src, bases = tenant.dir("sources"), {}
    now = datetime.now(timezone.utc).isoformat()
    with open(out, "a", encoding="utf-8") as f:
        for d in docs:
            if d.publisher not in bases:
                bases[d.publisher] = load_basis(src / d.publisher) or {}
            b = bases[d.publisher]
            f.write(json.dumps({
                "ingested_at": now, "file": d.rel_path, "sha256": _sha256(src / d.rel_path),
                "bytes": (src / d.rel_path).stat().st_size, "basis": b.get("basis"),
                "reference": b.get("reference"), "declared_by": b.get("declared_by"),
                "declared_on": str(b.get("date")), "source_url": b.get("source_url"),
            }, ensure_ascii=False) + "\n")
    return out


def ingest(tenant: Tenant, settings: dict, allowlist: dict, log=print) -> dict:
    src = tenant.dir("sources")
    docs, problems = scan_sources(src, allowlist)
    for p in problems:
        log(f"  ! {p}")
    record_provenance(tenant, docs)
    ccfg = settings.get("chunking", {})
    all_chunks, ocr_pages = [], 0
    for doc in docs:
        rel = Path(doc.doc_id)
        pages_path = tenant.dir("extracted") / rel.parent / f"{rel.name}.pages.jsonl"
        pages = extract_pdf(src / doc.rel_path, doc)
        write_jsonl(pages, pages_path)
        bad = [p for p in pages if p["needs_ocr"]]
        ocr_pages += len(bad)
        usable = [p for p in pages if not p["needs_ocr"]]
        chunks = chunk_pages(usable, doc, ccfg.get("target_words", 220),
                             ccfg.get("overlap_words", 40))
        write_jsonl(chunks, tenant.dir("chunks") / rel.parent / f"{rel.name}.chunks.jsonl")
        all_chunks.extend(chunks)
        figs = extract_figures(src / doc.rel_path, doc)
        write_figures(figs, figures_path(tenant.dir("figures"), doc.doc_id))
        log(f"  {doc.doc_id}: {len(pages)} pages, {len(chunks)} chunks, {len(figs)} figures"
            + (f", {len(bad)} pages need OCR" if bad else ""))
    build_index(tenant, settings, all_chunks)
    return {"docs": len(docs), "chunks": len(all_chunks), "ocr_pages": ocr_pages,
            "problems": problems}


def reindex(tenant: Tenant, settings: dict, allowlist: dict, log=print) -> dict:
    """Re-chunk the already extracted pages and rebuild the index: for chunking or page
    numbering changes, without the hour of PDF extraction."""
    src = tenant.dir("sources")
    docs, _ = scan_sources(src, allowlist)
    ccfg = settings.get("chunking", {})
    all_chunks = []
    for doc in docs:
        rel = Path(doc.doc_id)
        pages_path = tenant.dir("extracted") / rel.parent / f"{rel.name}.pages.jsonl"
        if not pages_path.exists():
            log(f"  ! not extracted yet: {doc.doc_id}")
            continue
        pages = fill_printed_pages(read_jsonl(pages_path))
        write_jsonl(pages, pages_path)
        chunks = chunk_pages([p for p in pages if not p["needs_ocr"]], doc,
                             ccfg.get("target_words", 220), ccfg.get("overlap_words", 40))
        write_jsonl(chunks, tenant.dir("chunks") / rel.parent / f"{rel.name}.chunks.jsonl")
        all_chunks.extend(chunks)
    build_index(tenant, settings, all_chunks)
    return {"docs": len(docs), "chunks": len(all_chunks)}


def build_figures(tenant: Tenant, allowlist: dict, redo: bool = False, log=print) -> int:
    """Figure index alone, for an index built before figures existed (no re-embedding)."""
    src = tenant.dir("sources")
    docs, _ = scan_sources(src, allowlist)
    total = 0
    for doc in docs:
        out = figures_path(tenant.dir("figures"), doc.doc_id)
        if out.exists() and not redo:
            continue
        figs = extract_figures(src / doc.rel_path, doc)
        write_figures(figs, out)
        total += len(figs)
        log(f"  {doc.doc_id}: {len(figs)} figures")
    return total


def build_index(tenant: Tenant, settings: dict, chunks: list[dict] | None = None) -> Index:
    if chunks is None:
        chunks = [c for f in sorted(tenant.dir("chunks").rglob("*.chunks.jsonl"))
                  for c in read_jsonl(f)]
    idx = Index.build(chunks, get_embedder(settings),
                      store_text=settings.get("index", {}).get("store_chunk_text", True))
    idx.save(tenant.dir("index"))
    return idx
