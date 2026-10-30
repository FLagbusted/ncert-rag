"""The printable worksheet: structure, page breaks, and the Devanagari shaping it exists for.

No index, no embedder, no model — the builder is a pure function of the spec the browser
posts and whatever the figure loader hands back.
"""
from __future__ import annotations

import pymupdf
import pytest

from ncert_rag import worksheet


def _png(n: int = 0, w: int = 640, h: int = 300) -> bytes:
    """Stands in for a figure crop. The colour varies because a page counts two copies of
    one image as a single object, and the tests count images."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h))
    pix.set_rect(pix.irect, (200, 220 - n, 240))
    return pix.tobytes("png")


def _items(n: int, *, figures: bool = False, answer: str = "The short answer."):
    return [{"question": f"Question {i} about refraction?", "answer": answer,
             "citations": [f"[S1] NCERT Class 10 Science, Ch. 9, p. {i}"],
             "figures": [{"doc_id": "ncert/class10/english/science/jesc1_2026-27/ch09",
                          "number": f"9.{i}"}] if figures else []}
            for i in range(1, n + 1)]


def _build(spec, crop=lambda doc_id, number: None):
    return pymupdf.open("pdf", worksheet.build(spec, crop=crop))


def test_the_questions_print_first_and_the_key_starts_on_its_own_page():
    doc = _build({"title": "Light", "items": _items(2), "lines": 4})
    pages = [doc[i].get_text() for i in range(doc.page_count)]
    assert "Question 1 about refraction?" in pages[0]
    assert "answer key" not in pages[0]              # the key is kept back, not handed out
    key = next(p for p in pages if "answer key" in p)
    assert "The short answer." in key and "Ch. 9, p. 1" in key
    assert "The short answer." not in pages[0]
    assert all(f"page {i + 1} of {doc.page_count}" in p for i, p in enumerate(pages))


def test_no_answer_key_when_the_teacher_does_not_want_one():
    doc = _build({"items": _items(2), "answer_key": False})
    assert doc.page_count == 1
    assert "answer key" not in doc[0].get_text()


def test_writing_lines_are_drawn_and_countable():
    """The ruled space is the whole point of a worksheet: the student writes on it."""
    ruled = _build({"items": _items(1), "lines": 6, "answer_key": False})[0].get_drawings()
    plain = _build({"items": _items(1), "lines": 0, "answer_key": False})[0].get_drawings()
    assert len(ruled) - len(plain) == 6


def test_a_question_is_never_sawn_in_half_by_a_page_break():
    """`Story` flows text without caring where a page ends, so each item is placed on its
    own and moved to the next page whole. One figure per item makes it checkable: the
    figure must land on the page its question did."""
    doc = _build({"items": _items(9, figures=True), "lines": 5, "answer_key": False},
                 crop=lambda doc_id, number: _png(int(number.split(".")[1])))
    assert doc.page_count > 1                        # otherwise the test proves nothing
    for page in doc:
        questions = sum(f"Question {i} " in page.get_text() for i in range(1, 10))
        assert len(page.get_images()) == questions


def test_a_figure_is_never_shrunk_to_squeeze_an_item_onto_the_page_it_does_not_fit():
    """`Story` reports text that overflows, but silently scales a figure down to whatever
    room is left and calls it a fit — which cost a worksheet its diagram and its writing
    lines in one go. Every copy of the same crop must print at the same size."""
    doc = _build({"items": _items(4, figures=True), "lines": 6, "answer_key": False},
                 crop=lambda doc_id, number: _png(int(number.split(".")[1]), 400, 500))
    sizes, rules = [], 0
    for page in doc:
        for xref, *_ in page.get_images():
            r = page.get_image_rects(xref)[0]
            sizes.append((round(r.width), round(r.height)))
        questions = sum(f"Question {i} " in page.get_text() for i in range(1, 5))
        rules += len(page.get_drawings())
        assert len(page.get_images()) == questions
    assert len(sizes) == 4 and len(set(sizes)) == 1
    assert rules == 4 * 6                       # nobody lost their lines to a page break


def test_a_figure_that_cannot_be_cropped_costs_a_picture_not_the_pdf():
    doc = _build({"items": _items(2, figures=True), "answer_key": False})
    assert doc.page_count == 1 and not doc[0].get_images()
    assert "Question 2 about refraction?" in doc[0].get_text()


def test_a_figure_outside_this_tenant_is_never_fetched():
    """The doc id arrives from the browser, so the crop is handed whatever it says."""
    asked = []
    spec = {"items": [{"question": "q", "answer": "a", "citations": [],
                       "figures": [{"doc_id": "../../etc/passwd", "number": "1"}]}]}
    worksheet.build(spec, crop=lambda d, n: asked.append(d))
    assert asked == ["../../etc/passwd"]             # the server's _crop is what refuses it


def test_devanagari_is_shaped_not_written_in_codepoint_order():
    """The reason this builds PDFs through `Story` at all. Written glyph by glyph, विज्ञान
    keeps its pre-base ि in the wrong place and ह्रास loses its ra; shaped, the conjuncts
    become single glyphs, so the page holds fewer glyphs than the string has codepoints."""
    hindi = "विज्ञान ह्रास क्षेत्र"
    doc = _build({"items": [{"question": hindi, "answer": hindi, "citations": []}],
                  "lines": 0, "answer_key": False})
    printed = doc[0].get_text()
    assert hindi not in printed                      # unshaped output would come back whole
    line = next(l for l in printed.splitlines() if l.startswith("1."))
    assert 0 < len(line) - 3 < len(hindi)


def test_an_empty_worksheet_is_refused_and_a_long_one_is_capped():
    with pytest.raises(ValueError):
        worksheet.build({"items": []})
    doc = _build({"items": _items(worksheet.MAX_ITEMS + 5), "lines": 0, "answer_key": False})
    text = "".join(doc[i].get_text() for i in range(doc.page_count))
    assert f"{worksheet.MAX_ITEMS}. Question" in text
    assert f"{worksheet.MAX_ITEMS + 1}. Question" not in text


def test_a_box_with_no_devanagari_font_says_so_instead_of_printing_boxes(monkeypatch):
    monkeypatch.setattr(worksheet, "FONT_CANDIDATES", ("/no/such/font.ttf",))
    with pytest.raises(RuntimeError, match="worksheet.font"):
        worksheet.build({"items": _items(1)})


def test_a_configured_font_wins_over_the_search():
    assert worksheet.find_font({"worksheet": {"font": "/no/such.ttf"}}) is None
    found = worksheet.find_font({})
    assert found is not None and found.suffix == ".ttf"
