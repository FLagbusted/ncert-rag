"""One question -> answer, citations and figures.

Shared by `rag ask` and the server so the two cannot drift: the figure rule in particular
was measured on one path and shipped on another, and the product quietly showed half the
figures the index had already found. Retrieval and generation are separate calls because a
server holds a lock around the first (one GPU, one BM25 loop) but not the second.
"""
from __future__ import annotations

from pathlib import Path

from .figures import caption_overlap, figures_for_hits, overlap_needed, render_figure
from .generate import (answer, citation_label, generate_section, normalize_math,
                       search_query)

# What "Board questions" on one topic asks for. `rag paper` builds a whole paper from a
# blueprint; a teacher pressing a button on one lesson wants a handful in the board's
# shape, so this is the blueprint's pattern cut down to one topic: 13 marks over the
# three question types a unit test is mostly made of.
BOARD_SECTIONS = ({"type": "mcq", "count": 2, "marks_each": 1},
                  {"type": "short", "count": 2, "marks_each": 3},
                  {"type": "long", "count": 1, "marks_each": 5})


def board_questions(hits: list[dict], llm, settings: dict,
                    sections=BOARD_SECTIONS) -> list[dict]:
    """Exam questions on this topic, through the generator `rag paper` uses.

    The answer path cannot do this job. Asking `answer()` for questions returns one prose
    blob: the marks are whatever the model felt like, a question it could not support from
    the sources is still printed, and the copy guard judges the whole blob, so one copied
    line costs all four questions. `generate_section` returns them one at a time, drops any
    question whose citations do not resolve and any that repeats the book, carries the
    marks, and gives an MCQ its options. `avoid` is threaded across the sections so the
    long answer is not the short answer again."""
    shared = settings.get("copy_guard", {}).get("max_shared_words", 12)
    out: list[dict] = []
    avoid: list[str] = []
    for spec in sections:
        got = generate_section(dict(spec), hits, llm, shared, avoid=avoid)
        for q in got:
            q["type"] = spec["type"]      # generate_section does not stamp it; the UI labels it
        out.extend(got)
        avoid.extend(q["question"] for q in got)
    return out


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


def offer_figures(question: str, hits: list[dict], citations: list[str],
                  figures_dir: Path) -> list[dict]:
    """The figures to show with this answer. A figure on a page the answer cited stands on
    that citation; one from a passage the answer did not cite has to share two content
    words with the question, because one is nearly free: "Draw a sectional view of the
    human heart" was illustrated with "Endocrine glands in human beings" and "The human
    eye" on the strength of the word human."""
    cited_ids = {h["chunk_id"] for h in cited_passages(hits, citations)}
    need = overlap_needed(question)
    return [f for f in figures_for_hits(figures_dir, figure_hits(hits, citations),
                                        question=question)
            if f["hit"]["chunk_id"] in cited_ids or caption_overlap(f, question) >= need]


def render_figures(figures: list[dict], sources_dir: Path, limit: int = 2) -> list[dict]:
    """The same crops the reader is shown, as PNG bytes, for a model that can see them."""
    shown = []
    for f in figures[:limit]:
        try:
            shown.append({**f, "png": render_figure(sources_dir / f"{f['doc_id']}.pdf", f)})
        except Exception:       # a missing or unreadable PDF must not cost the answer
            continue
    return shown


def answer_with_figures(question: str, hits: list[dict], llm, settings: dict,
                        figures_dir: Path | None = None,
                        sources_dir: Path | None = None,
                        task: str | None = None) -> dict:
    """The text answer, the figures to show with it, and — when the text covers nothing and
    the model can see — a second answer read off those figures. Six of the 218 eval
    questions ask the reader to draw something ("Draw a sectional view of the human
    heart"): the parts are printed only inside the diagram, so the text answer is honestly
    "Not covered" while the figure the reader is shown holds the whole answer."""
    guard = settings.get("copy_guard", {})
    shared, quote = guard.get("max_shared_words", 12), guard.get("max_quote_words", 0)
    out = answer(question, hits, llm, shared, quote, task=task)
    figs = [] if figures_dir is None else offer_figures(question, hits, out["citations"],
                                                        figures_dir)
    read = []
    if (figs and sources_dir is not None and not out["citations"] and not out["guarded"]
            and getattr(llm, "supports_images", False)):
        shown = render_figures(figs, sources_dir)
        second = (answer(question, hits, llm, shared, quote, figures=shown, task=task)
                  if shown else out)
        if second["citations"]:     # the figure answered it; otherwise keep the honest "no"
            out, read = second, [f"Fig. {f['number']}" for f in shown]
            figs = offer_figures(question, hits, out["citations"], figures_dir)
    return {**out, "figures": figs, "hits": hits, "read_figures": read}


def ask(question: str, idx, emb, llm, settings: dict, figures_dir: Path | None = None,
        filters: dict | None = None, medium: str | None = None,
        sources_dir: Path | None = None, task: str | None = None) -> dict:
    hits = retrieve(question, idx, emb, settings, filters, medium, llm)
    return answer_with_figures(question, hits, llm, settings, figures_dir, sources_dir, task)
