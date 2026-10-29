"""Glue: sources -> extracted -> chunks -> index, all inside one tenant folder."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .chunk import chunk_pages
from .config import Tenant
from .embed import get_embedder
from .extract import (conjunct_repairs, extract_pdf, fill_printed_pages, glyph_maps,
                      read_jsonl, repair_conjuncts, repair_glyphs, write_jsonl)
from .figures import extract_figures, figures_path, load_figures, write_figures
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


def _repair_indic(extracted: list[tuple], log=print):
    """Map Latin-1 ligature codes back to conjuncts and fill dropped conjunct halves in
    Hindi/Sanskrit pages from the whole corpus's spelling (one book's font may break a
    word another book prints whole). Returns the same repair for figure captions:
    fix(text, book_code)."""
    indic = [(doc, pages) for doc, pages in extracted if doc.medium in ("hindi", "sanskrit")]
    books = {}
    for doc, pages in indic:
        books.setdefault(doc.book_code, []).extend(p["text"] for p in pages)
    glyphs = glyph_maps(books)
    for doc, pages in indic:
        for p in pages:
            p["text"] = repair_glyphs(p["text"], glyphs[doc.book_code])
    repairs = conjunct_repairs(p["text"] for _, pages in indic for p in pages)
    for _, pages in indic:
        for p in pages:
            p["text"] = repair_conjuncts(p["text"], repairs)
    log(f"  {sum(map(len, glyphs.values()))} ligature codes mapped, "
        f"{len(repairs)} broken conjunct spellings repaired")
    return lambda text, book: repair_conjuncts(repair_glyphs(text, glyphs.get(book, {})), repairs)


def _chunk_all(tenant: Tenant, settings: dict, extracted: list[tuple]) -> list[dict]:
    ccfg = settings.get("chunking", {})
    all_chunks = []
    # extracted pages stay as the PDF gave them: the Indic repairs vote across the corpus,
    # and voting again on text already repaired loses the evidence ('Ïोत' = स्रोत)
    for doc, pages in extracted:
        rel = Path(doc.doc_id)
        chunks = chunk_pages([p for p in pages if not p["needs_ocr"]], doc,
                             ccfg.get("target_words", 220), ccfg.get("overlap_words", 40))
        write_jsonl(chunks, tenant.dir("chunks") / rel.parent / f"{rel.name}.chunks.jsonl")
        all_chunks.extend(chunks)
    return all_chunks


def ingest(tenant: Tenant, settings: dict, allowlist: dict, log=print) -> dict:
    src = tenant.dir("sources")
    docs, problems = scan_sources(src, allowlist)
    for p in problems:
        log(f"  ! {p}")
    record_provenance(tenant, docs)
    extracted, all_figs, ocr_pages = [], [], 0
    for doc in docs:
        pages = extract_pdf(src / doc.rel_path, doc)
        extracted.append((doc, pages))
        bad = [p for p in pages if p["needs_ocr"]]
        ocr_pages += len(bad)
        figs = extract_figures(src / doc.rel_path, doc)
        all_figs.append((doc, figs))
        log(f"  {doc.doc_id}: {len(pages)} pages, {len(figs)} figures"
            + (f", {len(bad)} pages need OCR" if bad else ""))
    fix = _repair_indic(extracted, log)
    for doc, figs in all_figs:
        for f in figs:
            f["caption"] = fix(f["caption"], doc.book_code)
        write_figures(figs, figures_path(tenant.dir("figures"), doc.doc_id))
    all_chunks = _chunk_all(tenant, settings, extracted)
    build_index(tenant, settings, all_chunks)
    return {"docs": len(docs), "chunks": len(all_chunks), "ocr_pages": ocr_pages,
            "problems": problems}


def reindex(tenant: Tenant, settings: dict, allowlist: dict, log=print) -> dict:
    """Re-chunk the already extracted pages and rebuild the index: for chunking or page
    numbering changes, without the hour of PDF extraction."""
    src = tenant.dir("sources")
    docs, _ = scan_sources(src, allowlist)
    extracted = []
    for doc in docs:
        rel = Path(doc.doc_id)
        pages_path = tenant.dir("extracted") / rel.parent / f"{rel.name}.pages.jsonl"
        if not pages_path.exists():
            log(f"  ! not extracted yet: {doc.doc_id}")
            continue
        extracted.append((doc, fill_printed_pages(read_jsonl(pages_path))))
    fix = _repair_indic(extracted, log)
    for doc, _ in extracted:
        figs_file = figures_path(tenant.dir("figures"), doc.doc_id)
        if figs_file.exists():
            figs = load_figures(tenant.dir("figures"), doc.doc_id)
            for f in figs:
                f["caption"] = fix(f["caption"], doc.book_code)
            write_figures(figs, figs_file)
    all_chunks = _chunk_all(tenant, settings, extracted)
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
