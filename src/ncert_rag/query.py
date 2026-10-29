"""One question -> answer, citations and figures.

Shared by `rag ask` and the server so the two cannot drift: the figure rule in particular
was measured on one path and shipped on another, and the product quietly showed half the
figures the index had already found. Retrieval and generation are separate calls because a
server holds a lock around the first (one GPU, one BM25 loop) but not the second.
"""
from __future__ import annotations

from pathlib import Path

from .figures import caption_overlap, figures_for_hits
from .generate import answer, citation_label, normalize_math, search_query


def prepare_query(question: str, medium: str | None, llm) -> str:
    """A Hindi question over English-medium books is searched in both languages; a question
    asked of the Hindi edition itself is not translated."""
    return normalize_math(question) if medium == "hindi" else search_query(question, llm)


def retrieve(question: str, idx, emb, settings: dict, filters: dict | None = None,
             medium: str | None = None, llm=None) -> list[dict]:
    r = settings.get("retrieval", {})
    return idx.search(prepare_query(question, medium, llm), emb,
                      r.get("top_k", 6), r.get("rrf_k", 60), filters or {})


def cited_passages(hits: list[dict], citations: list[str]) -> list[dict]:
    """The retrieved passages the answer actually cited."""
    return [h for h in hits if any(c.endswith(citation_label(h)) for c in citations)]


def figure_hits(hits: list[dict], citations: list[str]) -> list[dict]:
    """Passages whose figures to offer. The figure a reader needs follows the question and
    the chapter, not which source the model happened to cite, so the cited passages come
    first and the rest of the retrieved set backs them up. Offered even when the answer
    cites nothing: half the figure questions ask the reader to draw something, which the
    text cannot answer and the book's own figure can."""
    cited = cited_passages(hits, citations)
    cited_ids = {h["chunk_id"] for h in cited}
    return cited + [h for h in hits if h["chunk_id"] not in cited_ids]


def answer_with_figures(question: str, hits: list[dict], llm, settings: dict,
                        figures_dir: Path | None = None) -> dict:
    guard = settings.get("copy_guard", {})
    out = answer(question, hits, llm, guard.get("max_shared_words", 12),
                 guard.get("max_quote_words", 0))
    figs = []
    if figures_dir is not None:
        cited_ids = {h["chunk_id"] for h in cited_passages(hits, out["citations"])}
        # a figure on a page the answer cited stands on that citation; one from a passage
        # the answer did not cite has to earn its place, or a question about stomata is
        # illustrated with the human eye
        figs = [f for f in figures_for_hits(figures_dir, figure_hits(hits, out["citations"]),
                                            question=question)
                if f["hit"]["chunk_id"] in cited_ids or caption_overlap(f, question)]
    return {**out, "figures": figs, "hits": hits}


def ask(question: str, idx, emb, llm, settings: dict, figures_dir: Path | None = None,
        filters: dict | None = None, medium: str | None = None) -> dict:
    hits = retrieve(question, idx, emb, settings, filters, medium, llm)
    return answer_with_figures(question, hits, llm, settings, figures_dir)
