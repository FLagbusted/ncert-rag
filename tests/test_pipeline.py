"""End-to-end test on a synthetic, invented chapter (no textbook content)."""
import json
import os
from pathlib import Path

import pymupdf
import pytest

from ncert_rag.config import Tenant
from ncert_rag.embed import HashingEmbedder
from ncert_rag.extract import (_function_word_gain, _unshift_span, collapse_doubled_signs,
                               collapse_overprint, conjunct_repairs, fix_symbol_font, glyph_maps,
                               looks_garbled, repair_conjuncts, repair_glyphs)
from ncert_rag.figures import (extract_figures, figures_for_hits, figures_path,
                               load_figures, render_figure, write_figures)
from ncert_rag.generate import (generate_section, longest_shared_run, normalize_math,
                                 render_paper)
from ncert_rag.index import Index
from ncert_rag.llm import EchoLLM
from ncert_rag.paths import is_allowed, parse_source_path
from ncert_rag.pipeline import build_figures, ingest, reindex
from ncert_rag.query import board_questions

SETTINGS = {"chunking": {"target_words": 60, "overlap_words": 10},
            "embedding": {"backend": "hashing"}, "index": {"store_chunk_text": True}}
ALLOW = {"allow": ["*/class*/english/*/*/ch*.pdf"], "deny": ["*rd-sharma*"],
         "default_bases": ["written_permission", "open_licence"],
         "publishers": {"ncert": {"allowed_bases": ["school_own_copy", "written_permission"]}}}
BASIS_OWN = "basis: school_own_copy\ndeclared_by: Principal\ndate: 2026-10-24\n"

PAGES = [
    ("6.1 Invented Topic: Glow Plants\nGlow plants store light during the day in tiny "
     "lantern cells and release it slowly at night. " * 3, 41),
    ("6.2 Lantern Cells\nLantern cells contain a pigment called lumorin that absorbs "
     "blue light and stores it as chemical energy for later use. " * 3
     + "\nFig. 6.3 Lantern cell under a microscope\n"
     + "EXERCISES\n1. Zorblat quizzle question that must never be indexed.", 42),
]


def make_pdf(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text, printed in PAGES:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 700), text, fontsize=11)
        page.insert_text((300, 800), str(printed), fontsize=10)
    doc.save(path)


@pytest.fixture
def tenant(tmp_path):
    t = Tenant("test-school", tmp_path / "test-school")
    t.init()
    src = t.dir("sources")
    make_pdf(src / "ncert/class10/english/science/xxsc1_2026-27/ch06.pdf")
    (src / "ncert/LICENCE_BASIS.yaml").write_text(BASIS_OWN)
    (src / "ncert/class10/english/maths/rd-sharma_2026-27").mkdir(parents=True)
    (src / "ncert/class10/english/maths/rd-sharma_2026-27/ch01.pdf").write_bytes(b"x")
    # A private publisher's class 6 book, declared as "own copy": must be refused
    make_pdf(src / "privatepub/class06/english/science/sci6_2026-27/ch01.pdf")
    (src / "privatepub/LICENCE_BASIS.yaml").write_text(BASIS_OWN)
    return t



def test_ingest_that_indexes_nothing_exits_nonzero(tenant, capsys, monkeypatch):
    """`setup.sh` ran `rag ingest` and then printed "Done. Try: ./rag ask ...". With the
    licence declaration unsigned, ingest indexed nothing, said so in one line among
    hundreds and exited 0 — so a school could follow the README, wait an hour for the
    books to download and be told it had worked. Found by running the instructions
    against a clean clone rather than by reading them."""
    from ncert_rag import cli

    (tenant.dir("sources") / "ncert/LICENCE_BASIS.yaml").unlink()
    monkeypatch.setattr(cli, "_ctx", lambda args: (SETTINGS, tenant, ALLOW))
    args = type("Args", (), {"jobs": 1, "redo": False})()

    code = cli.cmd_ingest(args)
    out = capsys.readouterr().out
    assert code == 1, "books on disk and nothing indexed must not report success"
    assert "Nothing was indexed" in out and "LICENCE_BASIS" in out


def test_setup_from_local_books_requires_declaration(tmp_path, monkeypatch):
    from ncert_rag import cli

    dataset = tmp_path / "USB books"
    make_pdf(dataset / "jesc105.pdf")
    monkeypatch.setenv("DATASET_DIR", str(dataset))
    settings = {**SETTINGS, "data_root": str(tmp_path / "tenants")}
    monkeypatch.setattr(cli, "load_settings", lambda path: settings)
    args = ["setup-books", "--tenant", "school"]

    assert cli.main(args) == 1
    sources = tmp_path / "tenants" / "school" / "sources"
    basis = sources / "ncert" / "LICENCE_BASIS.yaml"
    assert basis.is_file()
    assert list(sources.rglob("*.pdf")) == []
    assert cli.main(args) == 1  # rerunning with the untouched template still stops

    basis.write_text(BASIS_OWN, encoding="utf-8")
    assert cli.main(args) == 0
    assert len(list(sources.rglob("*.pdf"))) == 1


def test_prepared_setup_restores_the_pinned_release(tmp_path, monkeypatch):
    from zipfile import ZipFile

    import huggingface_hub

    from ncert_rag import cli, prepared

    settings = {**SETTINGS, "data_root": str(tmp_path / "data" / "tenants")}
    docs = tmp_path / "release"
    name = "ncert/class10/english/science/jesc1_2026-27/ch05.pdf"
    source = docs / "sources" / name
    make_pdf(source)
    sources = {name: prepared._sha256(source)}
    index = {"chunks": 1, "docs": [name[:-4]]}

    archive = docs / "prepared.zip"
    with ZipFile(archive, "w") as bundle:
        for member in sorted(prepared.prepared_files(sources)):
            body = json.dumps(index) if member == "index/manifest.json" else ""
            bundle.writestr(member, body)
    manifest = {"schema": 1, "embedding": prepared.embedding_id(settings),
                "chunks": 1, "sources": sources, "archive_sha256": prepared._sha256(archive)}
    (docs / "release.json").write_text(json.dumps(manifest), encoding="utf-8")
    release = {"repo": "test/ready", "revision": "test-commit"}

    def download(filename, **kwargs):
        assert kwargs["repo_id"] == release["repo"] and kwargs["revision"] == release["revision"]
        return docs / filename

    def download_pdfs(local_dir, **kwargs):
        assert kwargs["allow_patterns"] == "sources/**/*.pdf"
        destination = Path(local_dir) / "sources" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())

    monkeypatch.delenv("DATASET_DIR", raising=False)
    monkeypatch.setattr(cli, "load_settings", lambda path: settings)
    monkeypatch.setattr(prepared, "load_yaml", lambda path: release)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download_pdfs)
    args = ["setup-ready", "--tenant", "school"]

    assert cli.main(args) == 1
    root = Path(settings["data_root"]) / "school"
    assert not (root / "index" / "manifest.json").exists()
    basis = root / "sources" / "ncert" / "LICENCE_BASIS.yaml"
    basis.write_text(BASIS_OWN, encoding="utf-8")

    assert cli.main(args) == 0
    assert (root / "sources" / name).read_bytes() == source.read_bytes()
    assert basis.read_text(encoding="utf-8") == BASIS_OWN
    assert json.loads((root / "index" / "manifest.json").read_text()) == index
    assert json.loads((root / "prepared.json").read_text()) == release

    def unexpected_download(*args, **kwargs):
        pytest.fail("A second setup should reuse the installed release")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unexpected_download)
    assert cli.main(args) == 0


def test_path_parsing_and_allowlist():
    d = parse_source_path("ncert/class10/hindi/science/jhsc1_2026-27/ch06.pdf")
    assert (d.cls, d.medium, d.chapter, d.edition) == (10, "hindi", 6, "2026-27")
    with pytest.raises(ValueError):
        parse_source_path("ncert/class10/science/ch6.pdf")
    assert not is_allowed("ncert/class10/english/maths/rd-sharma_2026-27/ch01.pdf", ALLOW)


def test_garbled_hindi_detection():
    assert looks_garbled("Hkkjr ,d fo'kky ns'k gS ftlesa vusd jkT; gSa vkSj lHkh yksx jgrs gSa", "hindi")
    assert not looks_garbled("भारत एक विशाल देश है जिसमें अनेक राज्य हैं और सभी लोग मिलकर रहते हैं", "hindi")


def test_symbol_font_recovery():
    # Symbol math font: scattered glyphs are Greek letters and operators
    assert fix_symbol_font("OP \uf05e AB, \uf071 = 30\uf0b0") == "OP ⊥ AB, θ = 30°"
    # a whole text font shifted into the private-use area is plain ASCII
    shifted = "".join(chr(0xF000 + ord(c)) for c in "the earth attracts")
    assert fix_symbol_font(shifted) == "the earth attracts"
    assert not looks_garbled(fix_symbol_font(shifted * 3), "english")


def test_walkman_ru_and_double_quote():
    from ncert_rag.krutidev import krutidev_to_unicode
    assert krutidev_to_unicode("fujQDra jQi;s") == "निरुक्तं रुपये"
    assert krutidev_to_unicode("^^osn** osQ fiQj") == "‘‘वेद’’ के फिर"


def test_kruti_dev_codes_read_off_the_printed_page():
    """Codes the first mapping missed, each checked against the line the book prints.
    ह्रास (depreciation) and the abbreviation sign are the two that damaged most text;
    ङ was dropped altogether, which also emptied the "(ङ)" label of every fifth exercise."""
    from ncert_rag.krutidev import krutidev_to_unicode as k

    assert k("ewY; ßkl") == "मूल्य ह्रास"
    assert k("izú iqú ,ú oú") == "प्र॰ पु॰ ए॰ व॰"        # प्रथम पुरुष एकवचन
    assert k("bZñiwñ") == "ई॰पू॰" and k("#ñ") == "रु॰"
    assert k("(Ä)") == "(ङ)" and k("vÕ;Ä~xkj") == "अय्यङ्गार"
    assert k("vÄï") == "अङ्क" and k("fujgÄïkj%") == "निरहङ्कारः"
    assert k("lÄõhra") == "सङ्गीतं" and k("vkfyÄõu") == "आलिङ्गन"
    assert k("eÕ;so") == "मय्येव" and k("'kÕ;k") == "शय्या"


def test_multiplication_sign_is_only_a_conjunct_inside_a_word():
    """× is two glyphs in one code: ञ् in the Sanskrit books ("i×pe" = पञ्चम) and the
    multiplication sign the physics books print. Only the first sits between letters."""
    from ncert_rag.krutidev import krutidev_to_unicode as k

    assert k("i×pe") == "पञ्चम" and k("ir×tfy") == "पतञ्जलि"
    assert "×" in k("9.46 × 1012") and "ञ" not in k("9.46 × 1012")


def test_printed_pages_follow_chapter_offset():
    from ncert_rag.extract import fill_printed_pages
    pages = lambda nums: [{"pdf_page": i, "printed_page": n} for i, n in enumerate(nums, 1)]
    got = lambda nums: [r["printed_page"] for r in fill_printed_pages(pages(nums))]
    assert got([None, 82, 83, 3]) == [81, 82, 83, 84]          # gap and stray number fixed
    assert got([None, 1857, None, None]) == [None] * 4          # a lone year is not a page


def test_fake_bold_collapsed():
    assert collapse_overprint("UnitUnitUnit HaloalkanesHaloalkanes andandand") == "Unit Haloalkanes and"
    assert collapse_overprint("QUESTIONS\nQUESTIONS\nQUESTIONS\n1. Why?\n") == "QUESTIONS\n1. Why?\n"
    # ordinary text, numbers and doubled short words are left alone
    keep = "tartar bonbon 18571857 x = 1.111, 2.000000 and 100000"
    assert collapse_overprint(keep) == keep


def test_doubled_devanagari_signs_collapsed():
    assert collapse_doubled_signs("मेें काा हैैं ऊर््जा पढ़़ना") == "में का हैं ऊर्जा पढ़ना"
    # doubled consonants are real words as often as not
    assert collapse_doubled_signs("जानने ततो कक्षा") == "जानने ततो कक्षा"


def test_glyph_index_text_shifted_back():
    assert _unshift_span("iQ WKH SUHYLRXV XQLW") == "in the previous unit"
    assert _unshift_span("tKHQ GUDZ WKH DUURZV") == "then draw the arrows"
    assert _unshift_span("\x15\x18\x1b") == "258"
    for plain in ("First, write the structure", "THE CELL", "catenation", "2026", "0.142857",
                  "12+ 3", "(Why ?)", "-elimination reaction"):
        assert _unshift_span(plain) == plain
    # fonts are judged by the commonest words, which only real shifted text gains
    assert _function_word_gain("iQ WKH SUHYLRXV XQLW DQG WKH QH[W") >= 2
    assert _function_word_gain("1DPH\x03RI\x03DOFRKRO\x03LQ\x03WKH") >= 2
    for plain in ("GDP = NDP + 2026", "WHAT DEVELOPMENT PROMISES TO THE PEOPLE", "What? Can",
                  "side RQ = DQ", "(see questions on page 9)", "in the previous unit"):
        assert _function_word_gain(plain) < 2


def test_dropped_conjunct_halves_filled_from_corpus():
    corpus = ["क्षेत्र द्वारा क्षेत्रों", "क्षेत्र का विद्युत", "द्ारा क्ेत्र क्ेत्ों विद्ुत ब्ाँ"]
    repairs = conjunct_repairs(corpus)
    assert repair_conjuncts(corpus[2], repairs) == "द्वारा क्षेत्र क्षेत्रों विद्युत ब्ाँ"


def test_ligature_codes_mapped_per_book():
    whole = "स्रोत स्रोत स्रोतों स्रोतों मिस्र मिस्र स्राव स्राव ह्रास ह्रास ह्रस्व ह्रस्व"
    books = {"a": [whole, "Ïोत Ïोतों मिÏ Ïाव"], "b": ["ßास ßस्व ßास"], "c": ["Ïोत"]}
    maps = glyph_maps(books)
    assert maps["a"] == {"Ï": "स्र"} and maps["b"] == {}   # two words cannot decide
    assert repair_glyphs("नदी का Ïोत", maps["c"] or maps["a"]) == "नदी का स्रोत"
    assert repair_glyphs("Ïoto naïve", maps["a"]) == "Ïoto naïve"   # Latin words untouched


def test_a_code_read_off_the_printed_page_outranks_the_vote():
    """The vote can only learn a code the corpus prints whole somewhere, and a legacy font
    breaks the same word in every book that uses it, so some codes can only be read off the
    page. lhsy1's eight are in `_BOOK_GLYPHS`; the vote must not be able to overrule them,
    and they must not leak into another book, where the same byte means something else."""
    from ncert_rag.extract import _BOOK_GLYPHS

    assert _BOOK_GLYPHS["lhsy1"]["Ö"] == "स्"
    books = {"lhsy1": ["िहÖसा संÖथाएँ Öवयं मÅय भिवÕय कÐचर"],
             "other": ["िहÖसा संÖथाएँ"]}
    maps = glyph_maps(books)
    assert maps["lhsy1"]["Ö"] == "स्" and maps["lhsy1"]["Å"] == "ध्"
    assert "Ö" not in maps["other"]          # another book's font, another meaning
    # the glyph is repaired; the pre-base ि is NOT reordered, which is this book's other
    # defect and is not what this table is for (िहस्सा, not हिस्सा)
    assert repair_glyphs("िहÖसा और संÖकृित", maps["lhsy1"]) == "िहस्सा और संस्कृित"
    # a vote that disagreed would still lose: the page beats other books' spelling
    loud = {"lhsy1": ["िहÖसा"] * 40, "z": ["हिОसा"] * 40}
    assert glyph_maps(loud)["lhsy1"]["Ö"] == "स्"


def test_an_eval_survives_one_failed_question_and_keeps_the_answers(tenant, capsys,
                                                                     monkeypatch, tmp_path):
    """A 218-question eval is over an hour of the box's life. The first version held every
    answer in memory and wrote the file at the end, so when question 217 timed out against
    Ollama the run died and took 216 finished answers with it."""
    from ncert_rag import cli
    from ncert_rag.llm import EchoLLM

    ingest(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    gold = tmp_path / "gold.jsonl"
    rows = [{"question": "What is lumorin?", "class": 10, "subject": "science",
             "medium": "english", "book_code": "xxsc1", "chapter": 6, "expected_pages": [42]},
            {"question": "BOOM", "class": 10, "subject": "science", "medium": "english",
             "book_code": "xxsc1", "chapter": 6, "expected_pages": [42]},
            {"question": "What are lantern cells?", "class": 10, "subject": "science",
             "medium": "english", "book_code": "xxsc1", "chapter": 6, "expected_pages": [42]}]
    gold.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    real = cli.answer_with_figures

    def flaky(question, *a, **kw):
        if question == "BOOM":
            raise TimeoutError("timed out")       # exactly how the real run died
        return real(question, *a, **kw)

    monkeypatch.setattr(cli, "answer_with_figures", flaky)
    monkeypatch.setattr(cli, "get_llm", lambda settings: EchoLLM())
    monkeypatch.setattr(cli, "_ctx", lambda args: (SETTINGS, tenant, {}))

    assert cli.main(["eval", "--tenant", "test-school", "--gold", str(gold),
                     "-k", "5", "--answers"]) == 0
    out = capsys.readouterr().out
    assert "error" in out and "1 question(s) failed outright" in out

    written = sorted(tenant.dir("outputs").glob("eval-answers-*.jsonl"))
    assert len(written) == 1
    recs = [json.loads(l) for l in written[0].read_text(encoding="utf-8").splitlines() if l]
    # all three are on disk: the two that worked and the one that blew up, with its reason
    assert len(recs) == 3
    assert [r["question"] for r in recs] == [r["question"] for r in rows]
    boom = next(r for r in recs if r["question"] == "BOOM")
    assert boom["outcome"] == "error" and "TimeoutError" in boom["error"]
    assert all(r["outcome"] != "error" for r in recs if r["question"] != "BOOM")


def test_flags_reads_back_what_teachers_reported(tenant, capsys, monkeypatch):
    """The server only ever appends to flagged.jsonl. Until this command there was nothing
    that read it, so a teacher reporting a wrong answer reported it to nobody."""
    from ncert_rag.cli import main

    logs = tenant.dir("logs")
    logs.mkdir(parents=True, exist_ok=True)
    rows = [
        {"at": "2026-10-28T09:12:00+00:00", "question": "What is refraction?",
         "answer": "Light bends.", "task": "explain", "note": "the page number is wrong",
         "citations": ["[S1] NCERT Class 10 Science (english, 2026-27), Ch. 10, p. 1"]},
        {"at": "2026-10-31T06:00:00+00:00", "question": "Draw the heart",
         "answer": "Not covered.", "task": None, "note": "", "citations": []},
        {"at": "2026-10-31T08:00:00+00:00", "question": "What is glycolysis?",
         "answer": "...", "task": "explain", "note": "mixes up the steps",
         "citations": ["[S1] NCERT Class 11 Biology (english, 2026-27), Ch. 12, p. 5"]},
    ]
    (logs / "flagged.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\nnot json at all\n",
        encoding="utf-8")

    def fake_ctx(args):
        return {}, tenant, {}

    monkeypatch.setattr("ncert_rag.cli._ctx", fake_ctx)
    assert main(["flags", "--tenant", "test-school"]) == 0
    out = capsys.readouterr().out
    assert "3 report(s)" in out
    assert "1 line(s) could not be parsed" in out        # a bad line is not fatal
    # a report is only worth reading if it points at a lesson to go and look at
    assert "Class 10 Science (english) Ch. 10" in out
    assert "Class 11 Biology (english) Ch. 12" in out
    assert "(no citation)" in out                        # and says so when it does not
    assert "2 of 3 left a note" in out
    assert "the page number is wrong" in out

    assert main(["flags", "--tenant", "test-school", "--since", "2026-10-31"]) == 0
    out = capsys.readouterr().out
    assert "2 report(s)" in out and "refraction" not in out

    assert main(["flags", "--tenant", "test-school", "--since", "2027-01-01"]) == 0
    assert "none of the 3 report(s)" in capsys.readouterr().out

    (logs / "flagged.jsonl").write_text("", encoding="utf-8")
    assert main(["flags", "--tenant", "test-school"]) == 0
    assert "no reports yet" in capsys.readouterr().out


def test_a_question_whose_whole_content_is_one_word_can_still_get_its_figure():
    """Two shared words, because one is nearly free. But `हृदय का नामांकित चित्र बनाइए।`
    is हृदय and three words asking for a drawing, so it could never reach two and was
    offered no figure at all -- not the sectional view of the heart printed in its own
    chapter. One word out of one asked is the whole question; one out of four is a
    coincidence."""
    from ncert_rag.figures import caption_overlap, overlap_needed

    heart = {"caption": "मानव हृदय का व्यवस्थात्मक काट दृश्य"}
    drawn = "हृदय का नामांकित चित्र बनाइए।"
    assert overlap_needed(drawn) == 1 and caption_overlap(heart, drawn) >= 1

    # a question with more of its own words still has to clear two, which is what keeps
    # "Endocrine glands in human beings" away from a question about the heart
    longer = "मानव हृदय की आंतरिक संरचना का वर्णन कीजिए।"
    assert overlap_needed(longer) == 2
    assert overlap_needed("Draw a sectional view of the human heart") == 2
    glands = {"caption": "Endocrine glands in human beings"}
    assert caption_overlap(glands, "Draw a sectional view of the human heart") < 2

    # a question with no content words of its own must not match everything
    assert overlap_needed("What is it?") == 1
    assert caption_overlap({"caption": "The human eye"}, "What is it?") == 0


def test_the_embedder_turns_off_the_safetensors_conversion_thread(monkeypatch):
    """transformers sees bge-m3's pytorch_model.bin, finds no safetensors beside it, and
    starts a background thread that asks the hub's converter bot for one and downloads it
    from the pull request it opens: 2.27 GB of a second copy of weights already on disk,
    for a file this code never reads (`use_safetensors=False`).

    It came back twice on a box that runs at 90% full and cannot be expanded -- once after
    the cached `refs/refs/pr/130` was deleted, because resolving the PR writes the ref
    back. Only the thread's own off switch stops it, and it is read from the environment.
    """
    import sys, types
    import ncert_rag.embed as embed

    seen = {}

    class FakeST:
        def __init__(self, model, **kw):
            seen["model"], seen["kwargs"] = model, kw
            seen["flag"] = os.environ.get("DISABLE_SAFETENSORS_CONVERSION")
            self.device = types.SimpleNamespace(type="cpu")

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(SentenceTransformer=FakeST))
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    embed.get_embedder({"embedding": {"backend": "bge-m3", "model": "BAAI/bge-m3"}})

    # set before the model is built, because transformers reads it as it loads
    assert seen["flag"] == "1"
    assert seen["kwargs"]["model_kwargs"] == {"use_safetensors": False}
    assert seen["model"] == "BAAI/bge-m3"


def test_inverse_trig_query_uses_book_notation():
    assert normalize_math("derivative of sin inverse x") == "derivative of sin–1 x"
    assert normalize_math("tan^-1 x and arccos x") == "tan–1 x and cos–1 x"
    assert normalize_math("inverse sine of x, sin⁻¹x") == "sin–1 of x, sin–1 x"
    assert normalize_math("Is sine positive? inverse proportion") == "Is sine positive? inverse proportion"


def test_inverse_trig_query_accepts_how_students_write_it():
    """A student types "sin inv x" or "atan x"; NCERT prints "sin–1 x". Each spelling below
    missed Ch. 2 Inverse Trigonometric Functions and landed in Ch. 7 Integrals."""
    assert normalize_math("what is sin inv x") == "what is sin–1 x"
    assert normalize_math("cos inv of x") == "cos–1 of x"
    assert normalize_math("tan inv. x") == "tan–1 x"
    assert normalize_math("value of asin x") == "value of sin–1 x"
    assert normalize_math("atan 1 and acos 0") == "tan–1 1 and cos–1 0"
    assert normalize_math("sin power -1 x") == "sin–1 x"
    assert normalize_math("sin to the power -1") == "sin–1"
    assert normalize_math("cos raised to -1 x") == "cos–1 x"
    assert normalize_math("sin**-1 x") == "sin–1 x"
    assert normalize_math("csc inverse x") == "cosec–1 x"
    assert normalize_math("cosec x and csc x") == "cosec x and cosec x"
    # the argument is the student's, not ours: stripping it measured as a wash
    assert normalize_math("principal value of sin–1 20") == "principal value of sin–1 20"


def test_a_word_that_merely_starts_with_a_is_not_an_inverse_function():
    """"\ba(sin|cos|...)\b" is one typo away from eating ordinary prose."""
    for untouched in ("asinine argument", "the ascent of sap", "a sine wave",
                      "inverse proportion in physics", "arc of a circle",
                      "evaluate sin 30 degrees", "asset turnover ratio"):
        assert normalize_math(untouched) == untouched


def test_figure_box_covers_drawing_not_text(tmp_path):
    pdf = tmp_path / "ncert/class10/english/science/xxsc1_2026-27/ch06.pdf"
    pdf.parent.mkdir(parents=True)
    doc = pymupdf.open()
    page = doc.new_page()   # 595 x 842
    para = ("Lantern cells store light during the day and release it slowly at night "
            "so the plant glows softly in the dark. ") * 2
    page.insert_textbox(pymupdf.Rect(50, 110, 550, 170), para, fontsize=11)
    page.draw_rect(pymupdf.Rect(200, 200, 400, 360), color=(0, 0, 0), fill=(0.2, 0.5, 0.2))
    page.insert_text((230, 380), "Nucleus", fontsize=9)            # a figure label
    page.insert_text((200, 400), "Fig. 6.3 Lantern cell under a microscope", fontsize=10)
    page.insert_textbox(pymupdf.Rect(50, 430, 550, 500), para, fontsize=11)
    page.insert_text((300, 800), "42", fontsize=10)
    doc.save(pdf)

    figs = extract_figures(pdf, parse_source_path(str(pdf.relative_to(tmp_path))))
    assert [(f["number"], f["caption"], f["page"]) for f in figs] == [
        ("6.3", "Lantern cell under a microscope", 42)]
    x0, y0, x1, y1 = figs[0]["bbox"]
    assert x0 <= 200 and y0 <= 200 and x1 >= 400 and y1 >= 395   # drawing + caption
    assert y0 > 165 and y1 < 435                                  # not the paragraphs
    assert render_figure(pdf, figs[0]).startswith(b"\x89PNG")

    fig_dir = tmp_path / "figures"
    from ncert_rag.figures import figures_path, write_figures
    write_figures(figs, figures_path(fig_dir, figs[0]["doc_id"]))
    hit = {"chunk_id": figs[0]["doc_id"] + "#0001", "pages": [41], "text": "as seen in Fig. 6.3"}
    assert [f["number"] for f in figures_for_hits(fig_dir, [hit])] == ["6.3"]


def test_figure_box_keeps_labels_a_wrapped_paragraph_overhangs(tmp_path):
    """A paragraph that wraps around a figure has a block rectangle as wide as its widest
    line, which reaches over the figure. Bounding the figure by that rectangle cut Class 10
    Science Fig. 10.1 (the human eye) in half and left the worksheet without the cornea,
    pupil and iris labels, so the figure is bounded by the paragraph's lines instead."""
    pdf = tmp_path / "ncert/class10/english/science/xxsc1_2026-27/ch07.pdf"
    pdf.parent.mkdir(parents=True)
    doc = pymupdf.open()
    page = doc.new_page()
    para = ("Lantern cells store light during the day and release it slowly at night so "
            "the plant glows softly in the dark. ") * 3
    page.insert_textbox(pymupdf.Rect(50, 300, 330, 400), para, fontsize=11)   # beside it
    page.insert_textbox(pymupdf.Rect(50, 397, 545, 460),                      # under it
                        "The cell wall holds the lantern grains in place along the inner "
                        "rim of the cell.", fontsize=11)
    page.draw_rect(pymupdf.Rect(380, 290, 520, 380), color=(0, 0, 0), fill=(0.2, 0.5, 0.2))
    page.insert_text((335, 330), "Rim", fontsize=9)    # label under the block's overhang
    page.insert_text((380, 425), "Fig. 7.2 Lantern cell rim", fontsize=10)
    page.insert_text((300, 800), "51", fontsize=10)
    doc.save(pdf)

    figs = extract_figures(pdf, parse_source_path(str(pdf.relative_to(tmp_path))))
    x0, y0, x1, y1 = figs[0]["bbox"]
    assert x0 <= 335 and x1 >= 520 and y0 <= 290      # label and drawing, whole width
    assert x0 > 305                                    # but not the column of text


def test_figure_box_survives_two_labels_pymupdf_calls_one_block(tmp_path):
    """Two short labels printed at either end of a figure come back from pymupdf as ONE
    text block, and a block counted by its total words looked like a sentence: the figure
    was denied the column it stands in and the crop collapsed onto its own caption, which
    is what five of twenty sampled crops turned out to be. Each line is three words, so
    counting words by line keeps the figure."""
    pdf = tmp_path / "ncert/class12/english/chemistry/xxch1_2026-27/ch02.pdf"
    pdf.parent.mkdir(parents=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 120, 540, 260),
                        "Two simple designs of the cell are shown below. Each is filled "
                        "with the solution under test and the electrodes are coated. " * 2,
                        fontsize=11)
    page.draw_rect(pymupdf.Rect(170, 300, 300, 400), color=(0, 0, 0), fill=(0.3, 0.6, 0.9))
    page.draw_rect(pymupdf.Rect(314, 300, 470, 400), color=(0, 0, 0), fill=(0.3, 0.6, 0.9))
    # the pair pymupdf merges: same baseline, far apart, three words each
    page.insert_text((170, 412), "Platinized Pt electrode", fontsize=8)
    page.insert_text((330, 411), "Platinized Pt electrode", fontsize=8)
    page.insert_textbox(pymupdf.Rect(42, 432, 165, 510),       # caption in the margin
                        "Fig. 2.4 Two different types of conductivity cells.", fontsize=9)
    page.insert_textbox(pymupdf.Rect(50, 530, 540, 620),
                        "Basically it consists of two platinum electrodes coated with "
                        "platinum black deposited on the electrodes. " * 2, fontsize=11)
    page.insert_text((300, 800), "43", fontsize=10)
    doc.save(pdf)

    figs = extract_figures(pdf, parse_source_path(str(pdf.relative_to(tmp_path))))
    x0, y0, x1, y1 = figs[0]["bbox"]
    assert x1 >= 470 and y0 <= 300        # the drawings, not the caption alone
    assert not figs[0]["whole_page"]


def test_a_caption_printed_clear_of_its_figure_still_finds_it(tmp_path):
    """Class 11 Physics prints `Fig. 6.20 (b)` half an inch below the rod it names, and
    nothing was within reach of the caption, so the box collapsed onto the caption and the
    crop was a strip of type. The second reach is vertical only: a caption stands over or
    under what it names, never across the gutter from it."""
    pdf = tmp_path / "ncert/class11/english/physics/xxph1_2026-27/ch06.pdf"
    pdf.parent.mkdir(parents=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 100, 280, 240),
                        "A rod of negligible mass carries equal and opposite forces at "
                        "its two ends, as the figure beside this paragraph shows. " * 2,
                        fontsize=11)
    page.draw_rect(pymupdf.Rect(390, 120, 540, 128), color=(0, 0, 0), fill=(0.4, 0.4, 0.4))
    page.draw_line(pymupdf.Point(390, 128), pymupdf.Point(390, 160))   # the arrows
    page.draw_line(pymupdf.Point(540, 120), pymupdf.Point(540, 110))
    page.insert_text((382, 115), "A", fontsize=9)
    page.insert_text((542, 138), "B", fontsize=9)
    page.insert_text((390, 215), "Fig. 6.20 (b)", fontsize=9)   # 50 pt clear of the rod
    page.insert_textbox(pymupdf.Rect(330, 300, 560, 420),
                        "The force at B is reversed, so the rod is in translational "
                        "equilibrium but not in rotational equilibrium. " * 2, fontsize=11)
    page.insert_text((300, 800), "110", fontsize=10)
    doc.save(pdf)

    figs = extract_figures(pdf, parse_source_path(str(pdf.relative_to(tmp_path))))
    x0, y0, x1, y1 = figs[0]["bbox"]
    assert y0 <= 122 and x1 >= 540          # the rod 45 pt up, not the caption alone
    assert x0 > 280                          # and not the paragraph in the next column


def test_figures_ranked_by_question(tmp_path):
    from ncert_rag.figures import figures_path, write_figures
    doc = "ncert/class12/english/physics/x_2026-27/ch01"
    fig = lambda n, page, cap: {"doc_id": doc, "number": n, "page": page, "caption": cap}
    write_figures([fig("1.1", 5, "Charges on a rod"), fig("1.2", 5, "Gold leaf electroscope"),
                   fig("1.9", 9, "Electric field of a dipole"), fig("1.8", 8, "Field of a sheet")],
                  figures_path(tmp_path, doc))
    hit = {"chunk_id": doc + "#0003", "pages": [5], "text": "A dipole is a pair of charges."}
    got = figures_for_hits(tmp_path, [hit], question="Draw the electric field of a dipole.")
    # the dipole figure is pages away but its caption answers the question; "Field of a
    # sheet" shares one word only and stays out
    assert [f["number"] for f in got] == ["1.9", "1.1", "1.2"]


def test_hindi_question_matches_its_figure_caption(tmp_path):
    """`\\w` does not match a Devanagari matra, so `\\w+` cut मानव into म and नव and no Hindi
    word survived the length test: caption_overlap was 0 for every question in Hindi, and
    with it the rule that offers a figure from a passage the answer did not cite. The eye
    question came back with no figure at all, while its English twin was illustrated."""
    from ncert_rag.figures import caption_overlap, figures_path, write_figures
    q = "मानव नेत्र का नामांकित चित्र बनाइए।"
    assert caption_overlap({"caption": "मानव नेत्र"}, q) == 2    # the eye: both words
    assert caption_overlap({"caption": "मानव हृदय"}, q) < 2      # the heart: मानव alone

    doc = "ncert/class10/hindi/science/x_2026-27/ch10"
    fig = lambda n, page, cap: {"doc_id": doc, "number": n, "page": page, "caption": cap}
    write_figures([fig("10.1", 1, "मानव नेत्र"), fig("10.5", 7, "मानव हृदय")],
                  figures_path(tmp_path, doc))
    hit = {"chunk_id": doc + "#0009", "pages": [20], "text": "नेत्र लेंस की फोकस दूरी"}
    assert [f["number"] for f in figures_for_hits(tmp_path, [hit], question=q)] == ["10.1"]


def test_bm25_matches_closed_hindi_compound():
    from ncert_rag.index import BM25
    from ncert_rag.embed import tokenize
    bm = BM25([tokenize("शीतयुद्ध का दौर"), tokenize("युद्ध के बाद शांति")])
    s = bm.scores("शीत युद्ध क्या था")
    assert s[0] > s[1]


def test_ingest_search_and_paper(tenant):
    stats = ingest(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    assert stats["docs"] == 1 and stats["chunks"] >= 2
    assert any("rd-sharma" in p for p in stats["problems"])  # blocked
    assert any("privatepub" in p and "not accepted" in p for p in stats["problems"])

    prov = (tenant.dir("logs") / "provenance.jsonl").read_text()
    assert '"sha256"' in prov and "school_own_copy" in prov and "privatepub" not in prov
    chunk_text = " ".join(p.read_text() for p in tenant.dir("chunks").rglob("*.jsonl"))
    assert "Zorblat" not in chunk_text and "microscope" not in chunk_text  # exercises, captions

    idx = Index.load(tenant.dir("index"))
    emb = HashingEmbedder()
    hits = idx.search("What pigment do lantern cells contain?", emb, top_k=3,
                      filters={"class": 10, "subject": "science"})
    assert hits and hits[0]["section"].startswith("6.2")
    assert 42 in hits[0]["pages"]  # printed page number, for citation
    assert idx.search("anything", emb, filters={"class": 12}) == []  # filter respected

    sec = {"id": "C", "title": "Short answer", "type": "short", "count": 2, "marks_each": 3}
    qs = generate_section(sec, hits, EchoLLM())
    assert len(qs) == 2 and all(q["citations"] for q in qs)
    paper, key = render_paper({"name": "T", "class": 10, "subject": "science",
                               "duration_minutes": 30, "sections": [sec]}, {"C": qs})
    assert "Maximum marks: 6" in paper and "p. 4" in key

    # the "Board questions" button: the paper generator, cut down to one topic
    board = board_questions(hits, EchoLLM(), {"copy_guard": {"max_shared_words": 12}})
    assert [q["type"] for q in board] == ["mcq", "mcq", "short", "short", "long"]
    assert [q["marks"] for q in board] == [1, 1, 3, 3, 5]
    assert all(q["citations"] for q in board)        # unsupported questions are dropped
    assert all(len(q["options"]) == 4 for q in board if q["type"] == "mcq")
    assert all(q["options"] is None for q in board if q["type"] != "mcq")


def test_second_ingest_skips_chapters_already_extracted(tenant):
    """An interrupted run, or one new book, must not mean re-reading every PDF."""
    ingest(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    lines = []
    ingest(tenant, SETTINGS, ALLOW, log=lines.append)
    assert any("0 chapter(s) to extract" in l and "1 already up to date" in l for l in lines)

    next(tenant.dir("extracted").rglob("*.pages.jsonl")).unlink()   # as after a crash
    lines = []
    stats = ingest(tenant, SETTINGS, ALLOW, log=lines.append)
    assert any("1 chapter(s) to extract" in l for l in lines)
    assert stats["chunks"] >= 2      # and the index is whole again


def test_server_answers_over_http(tenant):
    """The resident server must answer from the same path as `rag ask`."""
    import json as _json
    import threading
    import urllib.error
    import urllib.request
    from functools import partial
    from http.server import ThreadingHTTPServer

    from ncert_rag.serve import Engine, Handler

    ingest(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, Engine(tenant, SETTINGS)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        health = _json.load(urllib.request.urlopen(base + "/health"))
        assert health["status"] == "ok" and health["chunks"] >= 2 and 10 in health["classes"]

        req = urllib.request.Request(
            base + "/ask", method="POST",
            data=_json.dumps({"question": "What pigment do lantern cells contain?",
                              "class": 10, "subject": "science"}).encode())
        out = _json.load(urllib.request.urlopen(req))
        assert out["citations"] and "p. 42" in out["citations"][0] and out["took_ms"] >= 0

        with pytest.raises(urllib.error.HTTPError) as bad:   # a question is required
            urllib.request.urlopen(urllib.request.Request(base + "/ask", method="POST",
                                                          data=b'{"question": "  "}'))
        assert bad.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as traversal:
            urllib.request.urlopen(base + "/figure?doc=../../../../etc/passwd&number=1.1")
        assert traversal.value.code == 400          # a client cannot name a path
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(
                base + "/figure?doc=ncert/class10/english/science/xxsc1_2026-27/ch99&number=1.1")
        assert missing.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_reindex_leaves_extracted_pages_alone(tenant):
    """Corpus-wide repairs run from the raw extraction every time, never from their own
    output, so a second reindex gives the same text as the first."""
    ingest(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    pages = sorted(tenant.dir("extracted").rglob("*.pages.jsonl"))
    before = [p.read_bytes() for p in pages]
    reindex(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    assert [p.read_bytes() for p in pages] == before


def test_reindex_derives_the_caption_from_the_raw_one(tenant):
    """A caption is repaired from the text the PDF gave, never from the repaired caption:
    nothing repairs a caption on read, so losing the raw one makes a better ligature map
    useless for every figure label."""
    ingest(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    doc_id = "ncert/class10/english/science/xxsc1_2026-27/ch06"
    write_figures([{"doc_id": doc_id, "pdf_page": 2, "page": 42, "number": "6.3",
                    "caption": "a stale repair", "caption_raw": "Lantern cell under glass",
                    "bbox": (0, 0, 10, 10), "whole_page": False}],
                  figures_path(tenant.dir("figures"), doc_id))
    reindex(tenant, SETTINGS, ALLOW, log=lambda *_: None)

    fig = load_figures(tenant.dir("figures"), doc_id)[0]
    assert fig["caption_raw"] == "Lantern cell under glass"      # evidence survives
    assert fig["caption"] == "Lantern cell under glass"          # derived, not "a stale repair"


def test_build_figures_skips_what_it_already_has(tenant):
    """`rag figures` is the cheap path (no re-embedding), so it must not redo chapters."""
    pdf = tenant.dir("sources") / "ncert/class10/english/science/xxsc1_2026-27/ch07.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(200, 200, 400, 360), color=(0, 0, 0), fill=(0.2, 0.5, 0.2))
    page.insert_text((200, 400), "Fig. 7.1 Lantern cell under a microscope", fontsize=10)
    page.insert_text((300, 800), "50", fontsize=10)
    doc.save(pdf)

    first = build_figures(tenant, ALLOW, log=lambda *_: None)
    assert first >= 1
    assert build_figures(tenant, ALLOW, log=lambda *_: None) == 0       # nothing left to do
    assert build_figures(tenant, ALLOW, redo=True, log=lambda *_: None) == first


def test_copy_guard_rejects_copied_question():
    src = "Lantern cells contain a pigment called lumorin that absorbs blue light and stores it"
    assert longest_shared_run("Why do " + src.lower() + "?", src) >= 12
    assert longest_shared_run("Name the pigment in lantern cells.", src) < 12


def test_private_publisher_with_written_permission(tmp_path):
    from ncert_rag.paths import check_basis
    ok = {"basis": "written_permission", "reference": "Letter 12/2026", "declared_by": "P",
          "date": "2026-10-24"}
    assert check_basis("privatepub", ok, ALLOW) is None
    assert "reference" in check_basis("privatepub", {**ok, "reference": ""}, ALLOW)
    assert "missing" in check_basis("ncert", None, ALLOW)


def test_answer_copy_guard():
    from ncert_rag.generate import answer
    hit = {"chunk_id": "ncert/x#0000", "publisher": "ncert", "class": 10, "subject": "science",
           "medium": "english", "edition": "2026-27", "chapter": 6, "pages": [42],
           "text": "Lantern cells contain a pigment called lumorin that absorbs blue light "
                   "and stores it as chemical energy for later use"}

    class Copier:
        def complete(self, system, user):
            return hit["text"] + " [S1]"

    out = answer("What is lumorin?", [hit], Copier())
    assert out["guarded"] and "p. 42" in out["citations"][0]
    assert "lumorin" not in out["answer"]


def test_answer_may_quote_one_cited_statement():
    from ncert_rag.generate import answer
    law = ("the ratio of the sine of the angle of incidence to the sine of the angle of "
           "refraction is a constant for the light of a given colour")
    hit = {"chunk_id": "ncert/x#0000", "publisher": "ncert", "class": 10, "subject": "science",
           "medium": "english", "edition": "2026-27", "chapter": 9, "pages": [148],
           "text": "Snell's law states that " + law + " and the pair of media. Light bends "
                   "towards the normal when it slows down in the second medium entering it"}

    class Says:
        def __init__(self, reply):
            self.reply = reply

        def complete(self, system, user):
            return self.reply

    quote = f'Snell\'s law: "{law}" [S1]. So light bends by a fixed rule.'
    out = answer("State Snell's law.", [hit], Says(quote), 12, 40)
    assert not out["guarded"] and out["quoted"] and out["answer"] == quote   # not re-quoted
    # stated as plain text, the law is found all the same and shown as a quote
    plain = f"According to Snell's law, {law} [S1]. So light bends by a fixed rule."
    out = answer("State Snell's law.", [hit], Says(plain), 12, 40)
    assert out["quoted"] and f"“{law}”" in out["answer"]
    assert answer("State Snell's law.", [hit], Says(quote), 12, 0)["guarded"]   # policy off
    assert answer("x", [hit], Says(f'"{law}" So it bends.'), 12, 40)["guarded"]   # uncited
    assert answer("x", [hit], Says(f'"{law}" [S1]'), 12, 10)["guarded"]          # too long
    # the law is 28 words and the extra sentence 13, so 41 overruns a 40-word budget
    copied = quote + " Light bends towards the normal when it slows down in the second medium"
    assert answer("x", [hit], Says(copied), 12, 40)["guarded"]
    assert not answer("x", [hit], Says(copied), 12, 41)["guarded"]   # exactly the budget


def test_the_verbatim_budget_is_for_the_whole_answer_not_one_phrase():
    """Two short copied runs used to be fatal while one long one was allowed, so an answer
    copying 12 + 12 words was refused where one copying 40 was not. Measured: 10 of 11
    guarded answers over the boundary questions carried two or three runs adding up to
    less than one permitted statement."""
    from ncert_rag.generate import answer
    a = "a nephron is the functional unit of the kidney and filters the blood"      # 13
    b = "the glomerulus is a cluster of capillaries formed by the renal artery"      # 12
    hit = {"chunk_id": "ncert/x#0000", "publisher": "ncert", "class": 10,
           "subject": "science", "medium": "english", "edition": "2026-27", "chapter": 6,
           "pages": [60], "text": f"In the kidney {a}. Also {b} and it sits in a capsule"}

    class Says:
        def __init__(self, reply):
            self.reply = reply

        def complete(self, system, user):
            return self.reply

    both = f"{a} [S1]. {b} [S1]."
    out = answer("Describe a nephron.", [hit], Says(both), 12, 40)
    assert not out["guarded"] and out["quoted"]
    assert out["answer"].count("“") == 2 and out["answer"].count("”") == 2
    assert a in out["answer"] and b in out["answer"]      # both runs survive, both quoted
    # 25 words together: a budget below that refuses them, and refuses them together
    assert answer("x", [hit], Says(both), 12, 24)["guarded"]
    assert not answer("x", [hit], Says(both), 12, 25)["guarded"]
    # the budget still buys nothing without a citation
    assert answer("x", [hit], Says(f"{a}. {b}."), 12, 40)["guarded"]
    # and max_quote_words 0 is still strict mode
    assert answer("x", [hit], Says(both), 12, 0)["guarded"]


def test_the_reword_keeps_the_longest_copied_run_not_the_first():
    """The run to keep is the statement being asked for, which is the longest one. Keeping
    whichever came first told the model to keep an incidental overlap and reword the
    definition -- the one phrase that cannot be reworded without being made wrong."""
    from ncert_rag.generate import _reword_rule
    short_first = ("Lantern cells contain a pigment called lumorin that absorbs "
                   "blue light and stores it as chemical energy for later use")
    incidental = "and that is why the plants are able to glow at night"
    # the runs need their own words between them or shared_spans merges them into one
    draft = f"{incidental}, as a teacher might put it to a class, {short_first}."
    rule = _reword_rule(draft, f"{short_first}. Separately, {incidental}.", 12, 40)
    kept = rule.split("- \"")[1].split("\"")[0]
    assert kept == short_first          # the longest, though it is second in the draft
    assert "FIRST phrase" in rule


def test_text_free_index(tmp_path):
    chunks = [{"chunk_id": "a#0000", "class": 10, "subject": "s", "medium": "english",
               "chapter": 1, "pages": [5], "text": "alpha beta gamma"}]
    idx = Index.build(chunks, HashingEmbedder(), store_text=False)
    idx.save(tmp_path)
    assert "alpha" not in (tmp_path / "meta.jsonl").read_text()
    assert Index.load(tmp_path).search("alpha", HashingEmbedder())[0]["pages"] == [5]


def test_bm25_zero_scores_get_no_rank():
    # query shares no words with any chunk: ranking must come from the dense side alone
    chunks = [{"chunk_id": f"a#{i:04d}", "class": 10, "pages": [i], "text": t}
              for i, t in enumerate(["alpha beta", "gamma delta", "epsilon zeta"])]
    idx = Index.build(chunks, HashingEmbedder())

    class Fixed:
        def encode(self, texts):
            return idx.vectors[[2]]
    assert idx.search("कुछ भी", Fixed(), top_k=1)[0]["chunk_id"] == "a#0002"


def test_answer_collects_grouped_citations():
    from ncert_rag.generate import answer
    hits = [{"chunk_id": f"ncert/x#000{i}", "publisher": "ncert", "class": 10, "chapter": 6,
             "pages": [40 + i], "text": "short"} for i in range(2)]

    class Grouped:
        def complete(self, system, user):
            return "A claim [S1, S2]. Slits S3 and S1 outside brackets are not citations."
    assert len(answer("q", hits, Grouped())["citations"]) == 2


def test_krutidev_conversion():
    from ncert_rag.krutidev import krutidev_to_unicode, looks_like_krutidev
    src = ("Hkk\"kk dks dksbZ x<+rk ugha] og rks gok&ikuh dh rjg lgt Hkko ls cg ldrh gSA "
           "osQ fiQj fo|kFkhZ dk;ZØe vkn'kks± ¯gnqLrku")
    assert looks_like_krutidev(src) and not looks_like_krutidev("Reprint 2026-27 plain English text here ok")
    assert krutidev_to_unicode(src) == ("भाषा को कोई गढ़ता नहीं, वह तो हवा-पानी की तरह सहज भाव से "
                                        "बह सकती है। के फिर विद्यार्थी कार्यक्रम आदर्शों हिंदुस्तान")
    assert krutidev_to_unicode("Reprint 2026-27") == "Reprint 2026-27"


def test_an_answer_may_cite_the_other_page_that_answers_it():
    """The gold keeps the densest chunks only, but a book defines a concept in more than
    one place: an answer citing the other place answers the question and must not be
    scored with answers about something else."""
    from ncert_rag.cli import _answers_it, _gold_hit
    from ncert_rag.gold import contains_anchors

    gold = {"book_code": "kech1", "chapter": 5, "expected_pages": [19, 20, 21],
            "anchors": ["enthalpy", "constant pressure"]}
    other_page = {"book_code": "kech1", "chapter": 5, "pages": [29],
                  "text": "Enthalpy H is the heat change at constant pressure."}
    assert not _gold_hit(other_page, gold)      # not a page the gold names
    assert _answers_it(other_page, gold)        # but it does answer the question

    off_topic = {"book_code": "kech1", "chapter": 5, "pages": [31],
                 "text": "Entropy is a measure of disorder."}
    assert not _answers_it(off_topic, gold)

    # typography differs between a seed and a PDF, and an anchor missing is a miss
    assert contains_anchors("Hund’s rule of maximum multiplicity",
                            ["hund's rule", "maximum multiplicity"])
    assert not contains_anchors("Hund's rule", ["hund's rule", "maximum multiplicity"])


def _resolver():
    """resolve_gold.py is a script, not part of the package; load it by path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "resolve_gold", Path(__file__).parent.parent / "scripts" / "resolve_gold.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gold_resolves_to_the_chapter_that_explains_the_term():
    """Four rules the gold depends on, each learned from a gold that was wrong: a section
    heading naming the term beats raw frequency; otherwise the passage that repeats it
    most decides the chapter; a seed naming a figure must land in a chapter that HAS that
    figure; and a tie nothing can settle is reported, not decided by book order."""
    rg = _resolver()
    chunk = lambda book, ch, pages, text, section=None: {
        "book_code": book, "chapter": ch, "pages": pages, "text": text, "section": section}

    # the chapter with the heading wins over the chapter that uses the term far more often
    chunks = [chunk("leph1", 5, [2], "an electric dipole, like an electric dipole, "
                                     "behaves as an electric dipole does"),
              chunk("leph1", 1, [21], "an electric dipole is", section="1.10 ELECTRIC DIPOLE")]
    seed = {"question": "What is an electric dipole?", "class": 12, "subject": "physics",
            "medium": "english", "anchors": ["electric dipole"]}
    assert rg.resolve(seed, chunks)["chapter"] == 1

    # the explaining passage wins even though another chapter mentions it in more places
    chunks = [chunk("kegy1", 2, [1], "the plate tectonics theory is noted here"),
              chunk("kegy2", 4, [5], "plate tectonics. plate tectonics explained at length"),
              chunk("kegy2", 9, [3], "plate tectonics again"),
              chunk("kegy2", 9, [4], "plate tectonics once more")]
    seed = {"question": "What are plate tectonics?", "class": 11, "subject": "geography",
            "medium": "english", "anchors": ["plate tectonics"]}
    g = rg.resolve(seed, chunks)
    assert (g["book_code"], g["chapter"], g["expected_pages"]) == ("kegy2", 4, [5])
    assert g["anchors"] == ["plate tectonics"]      # the eval needs them to grade citations

    # a figure seed is pinned to the chapter holding the figure, however dense the rest
    chunks = [chunk("kebo1", 7, [4], "ureters urinary bladder nephron ureters nephron"),
              chunk("kebo1", 16, [2], "ureters, urinary bladder and nephron")]
    figures = {("kebo1", 16): [{"number": "16.1", "caption": "Human Urinary system"}]}
    seed = {"question": "Draw a diagram of the human urinary system.", "class": 11,
            "subject": "biology", "medium": "english",
            "anchors": ["ureters", "urinary bladder", "nephron"],
            "figure": "Human Urinary system"}
    g = rg.resolve(seed, chunks, figures)
    assert (g["chapter"], g["expected_figure"]) == (16, "16.1")

    # nothing separates these two, so the seed is reported rather than silently resolved
    ambiguous = []
    chunks = [chunk("lebo1", 5, [28], "polymerase chain reaction"),
              chunk("lebo1", 9, [12], "polymerase chain reaction")]
    seed = {"question": "What is PCR?", "class": 12, "subject": "biology",
            "medium": "english", "anchors": ["polymerase chain reaction"]}
    rg.resolve(seed, chunks, None, ambiguous)
    assert ambiguous and ambiguous[0][1] == [("lebo1", 5), ("lebo1", 9)]


def test_the_retry_names_the_copied_phrases():
    """A draft that states the law twice, in two sources' words, used to cost the reader
    the whole answer ("Please read the pages cited below"): a generic "stop copying" left
    the model guessing which words were the problem. The retry quotes the runs back and
    asks for one to stay."""
    from ncert_rag.generate import _reword_rule, answer

    source = ("The potential difference across the ends of a given metallic wire is "
              "directly proportional to the current through it. "
              "the potential difference across a resistor is directly proportional to "
              "the current through it, at a constant temperature")
    draft = ("The potential difference across the ends of a given metallic wire is "
             "directly proportional to the current through it [S1]. In other words, "
             "the potential difference across a resistor is directly proportional to "
             "the current through it, at a constant temperature [S2].")
    rule = _reword_rule(draft, source, 12, 40)
    assert rule.count("\n- \"") == 2                  # both runs named
    assert "FIRST phrase exactly as it is" in rule    # one may stay: it is the statement
    # with quoting switched off, nothing may stay
    assert "own words" in _reword_rule(draft, source, 12, 0)

    # the second draft is what the reader gets, so a model that fixes it is not guarded
    class Fixed:
        def __init__(self):
            self.calls = 0

        def complete(self, system, user):
            self.calls += 1
            if self.calls == 1:
                return draft
            return ("The potential difference across the ends of a given metallic wire is "
                    "directly proportional to the current through it [S1]. Resistance is "
                    "the ratio of the two [S2].")
    hits = [{"chunk_id": f"x#000{i}", "publisher": "ncert", "class": 10, "chapter": 11,
             "pages": [5 + i], "text": source} for i in range(2)]
    out = answer("State Ohm's law.", hits, Fixed(), 12, 40)
    assert not out["guarded"] and out["quoted"] and out["answer"].startswith("“The potential")


def _with_a_figure(tenant):
    """The invented chapter indexed, with one figure on its printed page 42. The figure is
    written here rather than extracted: the synthetic PDF prints a caption but draws
    nothing, and these tests are about what happens to a figure once it is found."""
    ingest(tenant, SETTINGS, ALLOW, log=lambda *_: None)
    doc_id = "ncert/class10/english/science/xxsc1_2026-27/ch06"
    write_figures([{"doc_id": doc_id, "pdf_page": 2, "page": 42, "number": "6.3",
                    "caption": "Lantern cell under a microscope",
                    "caption_raw": "Lantern cell under a microscope",
                    "bbox": [50, 50, 550, 400], "whole_page": False}],
                  figures_path(tenant.dir("figures"), doc_id))
    hits = Index.load(tenant.dir("index")).search(
        "lantern cell", HashingEmbedder(), top_k=3,
        filters={"class": 10, "subject": "science"})
    assert 42 in hits[0]["pages"]       # the page the figure is printed on
    return hits


def test_the_model_reads_the_figure_when_the_text_cannot(tenant):
    """"Draw a labelled diagram of X" is answered by the diagram's own labels, which are
    pixels inside the figure, not text on the page: the text answer is honestly "Not
    covered" while the figure the reader is shown holds the whole answer. A model that can
    see is asked again with that crop attached."""
    from ncert_rag.query import answer_with_figures

    hits = _with_a_figure(tenant)

    class Seeing:
        """Text alone covers nothing; with the crop it answers and cites the page."""

        supports_images = True

        def __init__(self):
            self.calls = []

        def complete(self, system, user, images=None):
            self.calls.append({"images": len(images or []), "user": user, "system": system})
            if not images:
                return "Not covered in the indexed books."
            return "Label the lantern wall and the lumorin granules [S1]."

    llm = Seeing()
    out = answer_with_figures("Draw a labelled diagram of a lantern cell.", hits, llm,
                              SETTINGS, tenant.dir("figures"), tenant.dir("sources"))
    assert len(llm.calls) == 2 and llm.calls[0]["images"] == 0
    assert llm.calls[1]["images"] == 1                  # the crop the reader is shown
    assert "FIGURES (attached as images" in llm.calls[1]["user"]
    assert "Fig. 6.3" in llm.calls[1]["user"] and "source S" in llm.calls[1]["user"]
    assert out["read_figures"] == ["Fig. 6.3"] and out["citations"]
    assert out["answer"].startswith("Label the lantern wall")
    assert [f["number"] for f in out["figures"]] == ["6.3"]


def test_a_refusal_the_figure_cannot_mend_stays_a_refusal(tenant):
    """The second answer is kept only when it cites a page. A model that cannot see is
    never asked twice: the text answer is the honest one."""
    from ncert_rag.query import answer_with_figures

    hits = _with_a_figure(tenant)

    class Blind:
        supports_images = False

        def __init__(self):
            self.calls = 0

        def complete(self, system, user, images=None):
            self.calls += 1
            return "Not covered in the indexed books."

    blind = Blind()
    out = answer_with_figures("Draw a labelled diagram of a lantern cell.", hits, blind,
                              SETTINGS, tenant.dir("figures"), tenant.dir("sources"))
    assert blind.calls == 1 and out["read_figures"] == [] and not out["citations"]

    class SeesNothingUseful(Blind):
        supports_images = True

    seeing = SeesNothingUseful()
    out = answer_with_figures("Draw a labelled diagram of a lantern cell.", hits, seeing,
                              SETTINGS, tenant.dir("figures"), tenant.dir("sources"))
    assert seeing.calls == 2 and out["read_figures"] == []
    assert out["answer"] == "Not covered in the indexed books."


def test_images_go_to_ollama_with_the_cpu_options():
    """The Jetson CUDA build cannot encode an image on the GPU (ggml VMM pool OOM), so the
    figure-reading call carries num_gpu 0 and is not kept loaded afterwards."""
    import base64
    import json as _json

    from ncert_rag.llm import OllamaLLM

    llm = OllamaLLM("http://localhost:11434", "gemma4:12b", num_ctx=4096)
    sent = {}

    class Response:
        def read(self):
            return b'{"message": {"content": "ok"}}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        sent.clear()
        sent.update(_json.loads(req.data))
        return Response()

    import ncert_rag.llm as llm_mod
    real = llm_mod.urllib.request.urlopen
    llm_mod.urllib.request.urlopen = fake_urlopen
    try:
        llm.complete("system", "user", [b"\x89PNG-pretend"])
        assert sent["options"]["num_gpu"] == 0 and sent["options"]["num_ctx"] == 4096
        assert sent["keep_alive"] == 0
        assert sent["messages"][1]["images"] == [base64.b64encode(b"\x89PNG-pretend").decode()]
        llm.complete("system", "user")
        assert "num_gpu" not in sent["options"] and "keep_alive" not in sent
        assert "images" not in sent["messages"][1]
    finally:
        llm_mod.urllib.request.urlopen = real


def test_figure_box_keeps_the_first_column_of_a_table_printed_as_a_figure(tmp_path):
    """A table printed as a figure is made of text, and text is what bounds a figure, so
    the blob search blanked the whole first column: Class 11 Accountancy Fig. 7.3 cropped
    `Basis of Difference` to `f Difference` and the worksheet printed that. The border is
    the one part of a table that is drawn rather than typed, so the rules say where it
    ends -- together with the heading standing on them, which carries the ledger's title
    and its `Dr.`/`Cr.`, and which a crop starting at the top rule throws away."""
    pdf = tmp_path / "ncert/class11/english/accountancy/xxac1_2026-27/ch07.pdf"
    pdf.parent.mkdir(parents=True)
    doc = pymupdf.open()
    page = doc.new_page()                                   # 595 x 842
    page.insert_text((60, 60), "290   Accountancy", fontsize=10)      # running head
    page.insert_text((190, 150), "Trading Account of Ankit", fontsize=11)
    page.insert_text((100, 166), "for the year ended March 31, 2026", fontsize=10)
    top, bottom, left, right = 180, 340, 100, 500
    page.draw_rect(pymupdf.Rect(left, top, right, bottom), color=(0, 0, 0), width=1.5)
    page.draw_line(pymupdf.Point(300, top), pymupdf.Point(300, bottom), width=1.5)
    page.draw_line(pymupdf.Point(left, 210), pymupdf.Point(right, 210), width=1.5)
    page.insert_text((110, 200), "Basis of Difference", fontsize=10)  # the column headings
    page.insert_text((310, 200), "Straight Line Method", fontsize=10)
    # Each column as ONE textbox, which is what pymupdf hands back for a real table: the
    # cells of a column come as a single multi-line block, long enough to read as running
    # text -- which is exactly why the search blanked the first column and lost it.
    page.insert_textbox(pymupdf.Rect(106, 225, 296, 335),
                        "1. Basis of charging depreciation\n"
                        "2. Annual depreciation charge\n"
                        "3. Total charge against profit and loss", fontsize=10)
    page.insert_textbox(pymupdf.Rect(306, 225, 496, 335),
                        "Original cost of the asset\n"
                        "Fixed amount every single year\n"
                        "Unequal, and it rises in later years", fontsize=10)
    page.insert_text((150, 358), "Fig. 7.3 : Comparison of the two methods", fontsize=10)
    page.insert_textbox(pymupdf.Rect(60, 380, 540, 460),
                        "Depreciation is charged on fixed assets over their useful life "
                        "and the method chosen must be applied consistently. " * 2,
                        fontsize=11)
    page.insert_text((300, 800), "240", fontsize=10)
    doc.save(pdf)

    figs = extract_figures(pdf, parse_source_path(str(pdf.relative_to(tmp_path))))
    assert [f["number"] for f in figs] == ["7.3"]
    x0, y0, x1, y1 = figs[0]["bbox"]
    assert x0 <= left and x1 >= right          # the whole table, first column included
    # 150 is the heading's BASELINE, so the box has to start above its glyphs, not at
    # them: a crop whose top edge lands inside a line of type reads as a mistake, and
    # the padding is what put it there before the straddle test was measured against
    # the padded edge.
    assert y0 < 139 and y1 >= 358              # its own heading, whole, and the caption
    assert y0 > 65                             # but not the running head above it
    assert y1 < 380                            # nor the paragraph below the caption
    assert not figs[0]["whole_page"]


def test_a_ruled_note_under_the_caption_is_not_the_figure(tmp_path):
    """The ruled-frame rule only looks above a caption. NCERT prints a caption under what
    it names, so the box below one is the next thing on the page: on Class 12 History
    p. 12 it is a tinted `Matrilocal residence` note, which is ruled and full of text and
    would otherwise be served as Fig. 6.8 in place of the manuscript above it."""
    pdf = tmp_path / "ncert/class12/english/history/xxhs2_2026-27/ch06.pdf"
    pdf.parent.mkdir(parents=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(180, 250, 420, 400), color=(0, 0, 0), fill=(0.9, 0.6, 0.2))
    page.insert_text((180, 420), "Fig. 6.8 A Khojaki manuscript", fontsize=10)
    # the tinted note: ruled, below the caption, and made of text
    page.draw_rect(pymupdf.Rect(100, 450, 500, 560), color=(0, 0, 0), width=1.5)
    page.insert_textbox(pymupdf.Rect(110, 460, 490, 555),
                        "Matrilocal residence is a practice where women after marriage "
                        "remain in their natal home with their children and the husbands "
                        "may come to stay with them.", fontsize=11)
    page.insert_text((300, 800), "12", fontsize=10)
    doc.save(pdf)

    figs = extract_figures(pdf, parse_source_path(str(pdf.relative_to(tmp_path))))
    assert [f["number"] for f in figs] == ["6.8"]
    x0, y0, x1, y1 = figs[0]["bbox"]
    assert y0 <= 250 and x0 <= 180 and x1 >= 420    # the manuscript above the caption
    assert y1 < 450                                  # and not the note under it
