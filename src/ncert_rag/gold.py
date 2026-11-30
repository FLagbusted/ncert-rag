"""What counts as a passage that answers a gold question.

A gold line is resolved from `anchors` — short terms the answering passage must contain —
and keeps the pages of the densest chunks only. The books define a concept in more than
one place (enthalpy on p. 29 as well as pp. 19-21; the work-energy theorem on p. 16 as
well as p. 1), so an answer that cites the other place was being counted wrong. The
resolver and the eval therefore share one rule, here, rather than each normalising text
its own way.
"""
from __future__ import annotations

_FOLD = {"’": "'", "‘": "'", "‍": "", "‌": ""}


def norm(text: str) -> str:
    """Case and the typography that differs between a seed and a PDF."""
    text = text.lower()
    for bad, good in _FOLD.items():
        text = text.replace(bad, good)
    return text


def contains_anchors(text: str, anchors) -> bool:
    """True if every anchor term appears in the passage."""
    anchors = list(anchors or ())
    body = norm(text or "")
    return bool(anchors) and all(norm(a) in body for a in anchors)
