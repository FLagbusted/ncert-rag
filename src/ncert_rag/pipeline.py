"""Glue: sources -> extracted -> chunks -> index, all inside one tenant folder."""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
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


def _pages_path(extracted_dir: Path, doc_id: str) -> Path:
    rel = Path(doc_id)
    return extracted_dir / rel.parent / f"{rel.name}.pages.jsonl"


def _extract_doc(job: tuple) -> tuple:
    """One chapter to disk: pages and figures, both before the corpus-wide Indic repair
    (that needs every book, so `reindex` applies it afterwards). Runs in a worker process,
    so it takes plain paths rather than the tenant."""
    src, doc, extracted_dir, figures_dir = job
    try:
        pages = extract_pdf(src / doc.rel_path, doc)
        write_jsonl(pages, _pages_path(extracted_dir, doc.doc_id))
        figs = extract_figures(src / doc.rel_path, doc)
        write_figures(figs, figures_path(figures_dir, doc.doc_id))
        bad = sum(1 for p in pages if p["needs_ocr"])
        return doc.doc_id, len(pages), len(figs), bad, None
    except Exception as e:      # one unreadable PDF must not stop a 1250-chapter run
        return doc.doc_id, 0, 0, 0, f"{type(e).__name__}: {e}"


def _figures_doc(job: tuple) -> tuple:
    """One chapter's figure index alone, for `rag figures` (no pages, no re-embedding)."""
    src, doc, _, figures_dir = job
    try:
        figs = extract_figures(src / doc.rel_path, doc)
        write_figures(figs, figures_path(figures_dir, doc.doc_id))
        return doc.doc_id, 0, len(figs), 0, None
    except Exception as e:
        return doc.doc_id, 0, 0, 0, f"{type(e).__name__}: {e}"


def _extractor_mtime() -> float:
    """Extraction output depends on the extractor as much as on the PDF, so a change to
    the font or figure code makes every chapter stale."""
    here = Path(__file__).parent
    return max((here / f).stat().st_mtime for f in ("extract.py", "figures.py", "krutidev.py"))


def _up_to_date(tenant: Tenant, src: Path, doc, code_mtime: float) -> bool:
    outputs = (_pages_path(tenant.dir("extracted"), doc.doc_id),
               figures_path(tenant.dir("figures"), doc.doc_id))
    try:
        newest_input = max((src / doc.rel_path).stat().st_mtime, code_mtime)
        return all(o.exists() and o.stat().st_mtime >= newest_input for o in outputs)
    except OSError:
        return False


def _extract_all(tenant: Tenant, src: Path, docs: list, jobs: int, log,
                 worker=None) -> tuple[list[str], int]:
    """Run `worker` over the chapters, one process a chapter (they share nothing but the
    filesystem). Returns the failures and the number of figures found."""
    worker = worker or _extract_doc
    if not docs:
        return [], 0
    jobs = max(1, min(jobs, len(docs)))
    joblist = [(src, d, tenant.dir("extracted"), tenant.dir("figures")) for d in docs]
    failed, done, figures = [], 0, 0

    def report(result):
        nonlocal done, figures
        doc_id, n_pages, n_figs, bad, error = result
        done += 1
        figures += n_figs
        if error:
            failed.append(f"{doc_id}: {error}")
            log(f"  ! [{done}/{len(joblist)}] {doc_id}: {error}")
            return
        log(f"  [{done}/{len(joblist)}] {doc_id}: {n_pages} pages, {n_figs} figures"
            + (f", {bad} pages need OCR" if bad else ""))

    if jobs == 1:
        for job in joblist:
            report(worker(job))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for result in pool.map(worker, joblist, chunksize=1):
                report(result)
    return failed, figures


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


def ingest(tenant: Tenant, settings: dict, allowlist: dict, log=print, jobs: int = 0,
           redo: bool = False) -> dict:
    """Extract every chapter (in parallel, one process a chapter), then chunk and index.
    Each chapter is written as it is done, so an interrupted run resumes instead of
    starting over, and chapters already extracted by the current code are skipped."""
    src = tenant.dir("sources")
    docs, problems = scan_sources(src, allowlist)
    for p in problems:
        log(f"  ! {p}")
    record_provenance(tenant, docs)
    code_mtime = _extractor_mtime()
    todo = [d for d in docs if redo or not _up_to_date(tenant, src, d, code_mtime)]
    skipped = len(docs) - len(todo)
    jobs = jobs or os.cpu_count() or 1
    log(f"  {len(todo)} chapter(s) to extract on {max(1, min(jobs, len(todo) or 1))} core(s)"
        + (f", {skipped} already up to date" if skipped else ""))
    failed, _ = _extract_all(tenant, src, todo, jobs, log)
    stats = reindex(tenant, settings, allowlist, log)
    return {"docs": len(docs), "chunks": stats["chunks"], "ocr_pages": stats["ocr_pages"],
            "problems": problems + failed}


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
                # nothing repairs a caption on read, so the raw one has to survive here:
                # repairing over the repaired text loses the evidence a better ligature
                # map would need (same reason the extracted pages are left alone)
                f.setdefault("caption_raw", f["caption"])   # files written before this
                f["caption"] = fix(f["caption_raw"], doc.book_code)
            write_figures(figs, figs_file)
    all_chunks = _chunk_all(tenant, settings, extracted)
    build_index(tenant, settings, all_chunks)
    ocr = sum(1 for _, pages in extracted for p in pages if p.get("needs_ocr"))
    return {"docs": len(docs), "chunks": len(all_chunks), "ocr_pages": ocr}


def build_figures(tenant: Tenant, allowlist: dict, redo: bool = False, log=print,
                  jobs: int = 0) -> int:
    """Figure index alone, for an index built before figures existed (no re-embedding).
    Captions are written as the PDF gave them; `reindex` derives the repaired ones."""
    src = tenant.dir("sources")
    docs, _ = scan_sources(src, allowlist)
    todo = [d for d in docs
            if redo or not figures_path(tenant.dir("figures"), d.doc_id).exists()]
    jobs = jobs or os.cpu_count() or 1
    log(f"  {len(todo)} chapter(s) to index on {max(1, min(jobs, len(todo) or 1))} core(s)")
    failed, figures = _extract_all(tenant, src, todo, jobs, log, worker=_figures_doc)
    for f in failed:
        log(f"  ! {f}")
    return figures


def build_index(tenant: Tenant, settings: dict, chunks: list[dict] | None = None) -> Index:
    if chunks is None:
        chunks = [c for f in sorted(tenant.dir("chunks").rglob("*.chunks.jsonl"))
                  for c in read_jsonl(f)]
    idx = Index.build(chunks, get_embedder(settings),
                      store_text=settings.get("index", {}).get("store_chunk_text", True))
    idx.save(tenant.dir("index"))
    return idx
