"""A citation has to name the book, because class/subject/medium do not.

The numbers these tests encode are the reason the book is in the label at all: in this
corpus most chunks sit in a (class, subject, medium) group holding more than one book, and
hundreds of (class, subject, medium, chapter) labels name more than one book -- so the old
label pointed a teacher at a page without saying which book to open.
"""
import re

import pytest

from ncert_rag.books import BOOK_TITLES, book_title
from ncert_rag.coverage import flag_where
from ncert_rag.generate import citation_label


def hit(**kw):
    base = {"publisher": "ncert", "class": 12, "subject": "political-science",
            "medium": "english", "edition": "2026-27", "chapter": 4, "pages": [3]}
    return {**base, **kw}


def test_two_books_in_one_group_are_told_apart():
    """The defect this fixes: leps1 and leps2 are both Class 12 Political-Science in
    english, both have the chapter the Cold War gold moved between, and the old label was
    identical for the two."""
    a = citation_label(hit(book_code="leps1", chapter=1, pages=[6, 7]))
    b = citation_label(hit(book_code="leps2", chapter=4, pages=[3]))
    assert a != b
    assert "leps1" in a and "Contemporary World Politics" in a
    assert "leps2" in b and "Politics in India since Independence" in b


def test_the_code_is_there_even_with_no_title():
    """A book absent from the table still cites unambiguously, which is why a missing
    title is allowed to stay missing rather than be guessed at.

    The guard below is the point of the test as much as the label is: it fails the day
    this book is given a title, which is how it should be read -- pick another book that
    prints no running head rather than delete the case."""
    assert "lhec1" not in BOOK_TITLES
    label = citation_label(hit(book_code="lhec1", medium="hindi", pages=[56]))
    assert "(lhec1, hindi, 2026-27)" in label
    assert "—" not in label          # no dangling dash where the title would go


def test_a_known_title_reads_before_the_bracket():
    label = citation_label(hit(book_code="leps2"))
    assert label == ("NCERT Class 12 Political-Science — Politics in India since "
                     "Independence (leps2, english, 2026-27), Ch. 4, p. 3")


def test_a_label_with_no_book_at_all_is_unchanged():
    """Hits from before the book code was indexed, and the test fixtures that use them."""
    assert citation_label(hit(subject="science", **{"class": 10}, chapter=1, pages=[])) == \
        "NCERT Class 10 Science (english, 2026-27), Ch. 1"


def test_one_page_and_a_range():
    assert citation_label(hit(book_code="leps2", pages=[3])).endswith("p. 3")
    assert citation_label(hit(book_code="leps2", pages=[3, 4])).endswith("pp. 3–4")


@pytest.mark.parametrize("citation,expected", [
    # the label this change produces, with and without a title
    ("NCERT Class 12 Political-Science — Politics in India since Independence "
     "(leps2, english, 2026-27), Ch. 4, p. 3", "Class 12 Political-Science (english) Ch. 4"),
    ("NCERT Class 12 Political-Science (lhps2, hindi, 2026-27), Ch. 4, p. 56",
     "Class 12 Political-Science (hindi) Ch. 4"),
    # a Devanagari title between the subject and the bracket
    ("NCERT Class 10 Science — विज्ञान (jhsc1, hindi, 2026-27), Ch. 10, pp. 1–2",
     "Class 10 Science (hindi) Ch. 10"),
    # the label the flag log already holds on disk, which must keep parsing
    ("NCERT Class 10 Science (english, 2026-27), Ch. 10, p. 1",
     "Class 10 Science (english) Ch. 10"),
])
def test_flag_where_reads_both_label_shapes(citation, expected):
    """The flag log is written by one version of the box and read by the next, so the
    lesson parser has to accept the old citation as well as the new one."""
    assert flag_where([citation]) == expected


def test_flag_where_still_gives_up_cleanly():
    assert flag_where([]) == "(no citation)"
    assert flag_where(["something that is not a citation"]) == "(no citation)"


def test_the_table_holds_titles_not_headings():
    """Guards the curation: the vote that drafted this table kept picking up recurring
    section headings, and those are what must never reach a teacher's worksheet."""
    banned = {"chapter", "unit", "exercises", "introduction", "summary", "notes",
              "अध्याय", "इकाई", "अभ्यास", "परिचय", "सारांश", "पाठ परिचय"}
    for code, title in BOOK_TITLES.items():
        assert title.strip() == title and title, code
        assert title.lower() not in banned, code
        assert not re.search(r"(?i)\b(class|grade|कक्षा)\b", title), code


def test_book_title_is_total():
    assert book_title(None) == "" and book_title("") == "" and book_title("nope") == ""
    assert book_title("leps1") == "Contemporary World Politics"


@pytest.mark.parametrize("subject,code,shown", [
    # the title restates the subject and is dropped: nothing is lost by leaving it out
    ("science", "jesc1", False),            # Science
    ("maths", "lemh1", False),              # Mathematics -- a subject it abbreviates
    ("business-studies", "kebs1", False),   # Business Studies -- punctuation ignored
    ("biotechnology", "lebt1", False),      # Biotechnology
    # the title says something the line does not
    ("english", "kehb1", True),             # Hornbill
    ("sociology", "lesy1", True),           # Indian Society
    ("political-science", "leps1", True),   # Contemporary World Politics
    # a Devanagari title is never folded away: it is what its own reader needs
    ("science", "jhsc1", True),             # विज्ञान
    ("maths", "lhmh1", True),               # गणित
])
def test_a_title_that_only_restates_the_subject_is_left_out(subject, code, shown):
    title = BOOK_TITLES[code]
    label = citation_label({"publisher": "ncert", "class": 12, "subject": subject,
                            "medium": "english", "edition": "2026-27",
                            "book_code": code, "chapter": 1, "pages": [2]})
    # look for the title in its own slot, not anywhere in the line: the subject is
    # title-cased into the label too, so "Science" is present either way
    assert (f"— {title} (" in label) is shown, label
    assert code in label                     # the code is there either way
    assert ("—" in label) is shown           # and no dash left standing alone


def test_several_words_are_never_folded_away_on_a_shared_prefix():
    """`political-science` and *Politics in India since Independence* share seven letters,
    and that title is the whole reason this table exists."""
    assert book_title("leps2", "political-science") == "Politics in India since Independence"


def test_the_eval_searches_the_same_way_the_product_does():
    """`query.prepare_query` is the one place a question becomes a search, and the eval
    has to go through it or it measures something the box does not do. It used to call
    `idx.search(normalize_math(q))` itself, which skipped the English rendering a Hindi
    question gets over English-medium books -- latent today, because every gold line is
    asked of its own medium, and exactly the drift `query.py` exists to prevent.

    With no model to translate with, which is how a retrieval-only eval runs, the
    question is searched as asked rather than failing."""
    from ncert_rag.query import prepare_query

    assert prepare_query("sin inverse x", "english", None) == "sin–1 x"
    assert prepare_query("प्रकाश संश्लेषण क्या है?", "hindi", None) == "प्रकाश संश्लेषण क्या है?"
    # Devanagari over an English-medium book is the case that wants a model; without one
    # it must still come back searchable rather than raise.
    assert prepare_query("प्रकाश संश्लेषण", "english", None) == "प्रकाश संश्लेषण"


def test_the_eval_command_does_not_build_its_own_search():
    """A grep-level guard: the drift this prevents is invisible in any unit test, because
    both paths return hits either way. If `cmd_eval` ever calls the index directly again,
    this fails."""
    import inspect

    from ncert_rag import cli

    source = inspect.getsource(cli.cmd_eval)
    assert "retrieve(" in source
    assert ".search(" not in source


def test_the_hindi_drawing_words_reach_only_a_hindi_question():
    """Three Devanagari phrases sat in ANSWER_SYSTEM for every question, and that was
    enough to make the model answer ENGLISH questions in Hindi -- 8 of 8 in a direct A/B
    and 16-20 of 193 in every full eval run from 2026-10-31. `Answer in the language of
    the question`, which is also in that prompt, did not hold against them."""
    import re

    from ncert_rag.generate import ANSWER_SYSTEM, HINDI_DRAW_RULE

    assert not re.search(r"[ऀ-ॿ]", ANSWER_SYSTEM)
    assert "चित्र बनाइए" in HINDI_DRAW_RULE      # the capability is kept, not dropped


def test_an_answer_in_the_wrong_script_is_counted():
    """The eval graded citations only, so a Hindi answer to an English question scored as
    correct and the defect above survived five days of measurement. Script is counted,
    not detected: an English answer may carry a Hindi term in brackets and a Hindi answer
    may carry English technical words."""
    from ncert_rag.cli import wrong_script

    assert wrong_script("What controls stomata?",
                        "स्टोमेटा के खुलने और बंद होने की प्रक्रिया गार्ड कोशिकाओं द्वारा होती है")
    assert wrong_script("प्रकाश संश्लेषण क्या है?",
                        "Photosynthesis is the process by which green plants make food.")
    assert not wrong_script("What controls stomata?",
                            "Guard cells control the opening and closing of the pore.")
    assert not wrong_script("प्रकाश संश्लेषण क्या है?",
                            "प्रकाश संश्लेषण एक प्रक्रिया है जिसमें पौधे भोजन बनाते हैं")
    # a borrowed term in brackets is not a change of language
    assert not wrong_script("What are stomata?",
                            "Guard cells (गार्ड कोशिकाएँ) open the pore when they swell.")
    assert not wrong_script("What is x?", "Short.")     # too little text to judge
