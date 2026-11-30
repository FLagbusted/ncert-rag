"""Cited answers and CBSE-pattern question papers, with a copy guard."""
from __future__ import annotations

import json
import re

from .books import book_title
from .embed import _TOKEN as _WORD, tokenize

ANSWER_SYSTEM = (
    "You help CBSE teachers and students. Answer ONLY from the numbered sources. "
    "If the question asks for a drawing or a labelled diagram, do not refuse: name the "
    "parts to label and what each one does, from the sources; the book's own figure is "
    "shown to the reader separately. "
    "Write in your own words; do not copy sentences. After each claim add the source tag in "
    "square brackets, e.g. [S3]. If the sources do not cover the question, reply "
    "exactly: Not covered in the indexed books. Answer in the language of the question."
)

# The Hindi wordings of "draw a labelled diagram", added ONLY for a question that is
# itself in Devanagari.
#
# These used to sit in ANSWER_SYSTEM unconditionally, and three Devanagari phrases in the
# system prompt were enough to make gemma4:12b answer ENGLISH questions in Hindi: 8 of 8
# in a direct A/B (four questions, two repeats, with and against the same prompt stripped
# of them) and 16-20 of 193 English questions in every full eval run from 2026-10-31 on,
# against 0 in every run before. `Answer in the language of the question` above did not
# hold against them.
#
# Nothing caught it for five days because the eval grades citations and has no notion of
# what language an answer is in, so those answers scored as correct and the phrases were
# written up (open item 7) as costing "nothing measurable". They cost 8% of English
# answers. `rag eval --answers` now reports `wrong_script` for exactly this reason.
HINDI_DRAW_RULE = ("A drawing is asked for in Hindi as चित्र बनाइए, नामांकित चित्र or "
                   "आरेख खींचिए; answer those the same way.")

# Definitions, laws and theorem statements are worded exactly in the book and a paraphrase
# can make them wrong, so an answer may carry one short quoted statement; the rest of it
# still passes the copy guard.
QUOTE_RULE = ("If the question asks to state or define something (a definition, law, theorem "
              "or principle), you may give the book's exact statement once, "
              "at most {n} words, with its source tag; explain everything else in your own "
              "words.")

# Six of the 218 eval questions ask the reader to draw something whose parts are printed
# only inside the figure ("Draw a labelled diagram of the human alimentary canal"), so the
# text alone cannot answer them and the model honestly said "Not covered". The figure is
# part of the page it is printed on, so what it shows is cited with that page's source tag.
FIGURE_RULE = ("The book's own figures are attached as images, in the order listed under "
               "FIGURES. Read the labels printed in them: a figure belongs to the source it "
               "is listed with, so name the labelled parts, say what each one does, and cite "
               "them with that source tag. Say nothing the sources and the figures do not "
               "show.")

# What a teacher came to do, rather than a question they had to phrase themselves. These
# shape the ANSWER only and never the search query: "explain this simply for class 8" in a
# query sends BM25 after the words simply and class, and the lesson is retrieved worse than
# if the teacher had typed nothing at all.
TASK_RULES = {
    "explain": ("Explain it step by step in plain language a school student can follow: what "
                "it is first, then how it works, then one example from the sources."),
    "simplify": ("Say it in the simplest words you can, in short sentences, as if to a "
                 "younger class. Keep every fact and every source tag."),
    "points": ("Answer as a numbered list of short key points, one fact per line, each with "
               "its source tag — the shape a teacher copies onto a blackboard."),
    "questions": ("Write four exam-pattern questions on this topic from the sources — a mix "
                  "of one-mark and three-mark — each followed by its model answer and its "
                  "source tag. Set questions that test understanding, never copied sentences."),
}

PAPER_SYSTEM = (
    "You write ORIGINAL exam questions for CBSE schools from the numbered sources. "
    "Never copy sentences from the sources; test understanding and application. "
    'Return JSON only: {"questions": [{"question": str, "options": [str]|null, '
    '"answer": str, "citations": [source_tag]}]}. Every question must cite at least one '
    "source tag from the list, e.g. \"S2\". Write formulas in plain text with Unicode symbols "
    "(ρ, ×, ½, v², Δx), never LaTeX or backslashes."
)

# What each blueprint `type` means; without this a small model writes MCQs for every section
TYPE_SPECS = {
    "mcq": "Multiple choice: exactly 4 options in `options`; `answer` is the correct option text.",
    "assertion_reason": (
        'Put both lines in `question`: "Assertion (A): ...\\nReason (R): ...". `options` is '
        "null (the paper prints the standard four CBSE options); `answer` is a, b, c or d."),
    "short": ("Short answer, no options (`options` null). Ask something answerable in 3-5 "
              "lines; `answer` is a model answer with the marking points."),
    "long": ("Long answer, no options (`options` null). Ask for an explanation, derivation or "
             "comparison; `answer` lists the marking points, one per mark."),
    "case_based": (
        "Case-based, no options (`options` null). `question` is your own short real-life "
        "scenario followed by sub-questions (i), (ii), (iii) with their marks adding up to "
        "MARKS_EACH; `answer` answers each sub-question."),
}
AR_OPTIONS = [
    "Both A and R are true and R is the correct explanation of A.",
    "Both A and R are true but R is not the correct explanation of A.",
    "A is true but R is false.",
    "A is false but R is true.",
]


QUERY_TRANSLATE_SYSTEM = (
    "Translate this school student's question into English for a textbook search. "
    "Use the standard English science/maths terms. Output only the translation.")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_TRIG = "sin|cos|tan|cot|sec|cosec|csc"
_TRIG_NAMES = {"sine": "sin", "cosine": "cos", "tangent": "tan", "cotangent": "cot",
               "secant": "sec", "cosecant": "cosec"}
_MINUS = r"[-–−]"
# "sin inverse", "sin inv", "sin inv."
_INV = r"(?:inverse|inv)\.?"
# "sin^-1", "sin^(-1)", "sin**-1", "sin⁻¹", "sin -1", "sin to the power -1"
_POW1 = (rf"(?:\^|\*\*)\s*(?:\(\s*{_MINUS}\s*1\s*\)|{_MINUS}\s*1)|⁻¹"
         rf"|\s+(?:raised\s+to|to\s+the\s+power(?:\s+of)?|power(?:\s+of)?)\s*{_MINUS}?\s*1\b"
         rf"|\s*{_MINUS}1\b")


def normalize_math(question: str) -> str:
    """Write inverse trig functions the way NCERT prints them ("sin–1 x"), so keyword search
    matches: "sin inverse x", "sin inv x", "inverse sine", "sin^-1", "sin**-1",
    "sin to the power -1", "arcsin", "asin", "sin⁻¹" -> "sin–1"; "csc" -> "cosec".

    Measured on 16 student phrasings of one inverse-trig question, class 12 maths: the
    chapter reaches rank 1 for 11 of them against 6 before, and all 16 now retrieve it at
    all against 12 before. A student who types "cos inv of x" or "atan x" previously
    missed Ch. 2 entirely and landed in Integrals.

    Deliberately NOT done: stripping the function's numeric argument. It reads better in
    theory ("sin–1 20" is undefined, and the chapter is the same whatever the argument) but
    measured as a wash that also throws away what the student asked — one phrasing gained
    rank 1 and another stopped retrieving the chapter at all."""
    q = re.sub(rf"\binverse\s+(?:of\s+)?({'|'.join(_TRIG_NAMES)})\b",
               lambda m: _TRIG_NAMES[m[1].lower()] + "–1", question, flags=re.I)
    q = re.sub(rf"\barc\s*({_TRIG})\b", r"\1–1", q, flags=re.I)
    q = re.sub(rf"\ba({_TRIG})\b", r"\1–1", q, flags=re.I)        # asin, atan, acos
    q = re.sub(rf"\b({_TRIG})\s*(?:{_INV}|{_POW1})", r"\1–1", q, flags=re.I)
    q = re.sub(r"\bcsc(–1)?\b", lambda m: "cosec" + (m[1] or ""), q, flags=re.I)
    return re.sub(r"–1(?=\w)", "–1 ", q)


def search_query(question: str, llm) -> str:
    """Hindi questions over English-medium books: multilingual embeddings miss technical
    terms (प्रकाश संश्लेषण lands on 'light'), so search with an English rendering of the
    question too. Only the question is translated, never book text.

    `llm` may be None, which is how a retrieval-only eval calls this: the translation is
    an enhancement to the query, not a requirement of it, so without a model to do it the
    question is searched as asked. Returning the question here is what lets the eval go
    through the same `prepare_query` the product uses instead of building its own."""
    question = normalize_math(question)
    if llm is None or not _DEVANAGARI.search(question):
        return question
    return f"{llm.complete(QUERY_TRANSLATE_SYSTEM, question).strip()} {question}"


def source_tags(hits: list[dict]) -> dict[str, dict]:
    """Short tags S1..Sn stand in for chunk ids in prompts: small local models mangle long
    ids like ncert/class11/.../keph2_2026-27/ch08#0005 when copying them back."""
    return {f"S{i}": h for i, h in enumerate(hits, 1)}


def cited_tags(text: str, by_tag: dict) -> list[str]:
    """Tags cited in square brackets, in order, e.g. "[S1]" or "[S2, S5]"."""
    found = (t for group in re.findall(r"\[([^\]]*)\]", text)
             for t in re.findall(r"\bS\d+\b", group))
    return list(dict.fromkeys(t for t in found if t in by_tag))


def format_sources(hits: list[dict]) -> str:
    lines = []
    for tag, h in source_tags(hits).items():
        where = f"{h.get('book_code')} ch{h.get('chapter')} p{','.join(map(str, h.get('pages', [])))}"
        body = h.get("text") or "(text not stored; cite by page only)"
        lines.append(f"[{tag}] ({where}) {body}")
    return "\n".join(lines)


def citation_label(hit: dict) -> str:
    """Where a passage came from, in words a teacher can act on.

    The book is named, by title where `books.py` has one and by its code either way.
    Class, subject and medium do not identify a book in this corpus -- 52 of the 81
    (class, subject, medium) groups hold more than one, and 254 (class, subject, medium,
    chapter) labels name more than one -- so a citation without the book cannot be
    followed back to a page off-screen, which is where a worksheet is read."""
    pages = hit.get("pages", [])
    pg = f"p. {pages[0]}" if len(pages) == 1 else f"pp. {pages[0]}–{pages[-1]}" if pages else ""
    code = hit.get("book_code")
    title = book_title(code, hit.get("subject"))
    inside = ", ".join(str(x) for x in (code, hit.get("medium"), hit.get("edition")) if x)
    return (f"{hit.get('publisher', '').upper()} Class {hit.get('class')} "
            f"{str(hit.get('subject', '')).title()}"
            + (f" — {title}" if title else "")
            + (f" ({inside})" if inside else "")
            + f", Ch. {hit.get('chapter')}, {pg}").strip(", ")


def longest_shared_run(candidate: str, source: str) -> int:
    """Length of the longest run of consecutive words shared by candidate and source."""
    a, b = tokenize(candidate), tokenize(source)
    if not a or not b:
        return 0
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def _parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0) if m else raw)


STRICT_RETRY = ("Your previous draft copied a long passage from the sources. Rewrite the "
                "answer fully in your own words, shorter, keeping the source ids.")

# A generic "stop copying" leaves the model guessing which words were the problem, and a
# second draft that copies anywhere costs the reader the whole answer. Naming the runs
# turns the retry into an edit: "State Ohm's law" came back with the law stated twice, in
# two sources' words, and both had to go for one to stay.
REWORD_THESE = ("These phrases in your draft repeat the sources word for word:\n{runs}\n"
                "Write the answer again, keeping its facts and source tags, with {keep}")
KEEP_ONE = ("the FIRST phrase exactly as it is -- it is the statement being asked for -- "
            "and every other phrase above said in your own words.")
KEEP_NONE = "every phrase above said in your own words."


def shared_spans(candidate: str, source: str, min_words: int) -> list[tuple[int, int]]:
    """Character spans of the candidate that repeat the source word for word, at least
    min_words long (overlapping runs merged). Punctuation and quote marks do not matter,
    so a statement is found however the model sets it off."""
    words = list(_WORD.finditer(candidate))
    a, b = [w[0].lower() for w in words], tokenize(source)
    runs, prev = [], [0] * (len(b) + 1)
    for i, x in enumerate(a):
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
        n = max(cur)
        if n >= min_words:
            if runs and runs[-1][1] >= i - n:   # touches the run before: extend it
                runs[-1][1] = i
            else:
                runs.append([i - n + 1, i])
        prev = cur
    return [(words[s].start(), words[e].end()) for s, e in runs]


def _as_quote(text: str, spans: list[tuple[int, int]]) -> str:
    """Mark each allowed verbatim run as a quote, unless the model already did. Marked back
    to front so an earlier insertion does not move a later span's offsets."""
    for s, e in sorted(spans, reverse=True):
        if re.search(r'["“]\W*$', text[:s]):
            continue
        text = f"{text[:s]}“{text[s:e]}”{text[e:]}"
    return text


def _reword_rule(draft: str, source_text: str, max_shared_words: int,
                 max_quote_words: int) -> str:
    """The retry, with the copied runs quoted back. One run may stay when the policy allows
    a quote and it fits the budget on its own.

    The run that stays is the LONGEST, and it is listed first so "the FIRST phrase" names
    it. It used to be whichever came first in the draft, which is the statement being asked
    for only by luck: an answer that opened with an incidental 12-word overlap and stated
    the definition second was told to keep the overlap and reword the definition -- the one
    phrase that cannot be reworded without being made wrong."""
    runs = [draft[s:e] for s, e in shared_spans(draft, source_text, max_shared_words)]
    if not runs:
        return STRICT_RETRY
    runs.sort(key=lambda r: -len(tokenize(r)))
    keep_first = max_quote_words and len(tokenize(runs[0])) <= max_quote_words
    listed = "\n".join(f'- "{" ".join(r.split())}"' for r in runs[:5])
    return REWORD_THESE.format(runs=listed, keep=KEEP_ONE if keep_first else KEEP_NONE)


def figure_block(figures: list[dict], by_tag: dict) -> str:
    """The FIGURES list that tells the model which attached image is which, and which
    source each one belongs to (so a part read off a diagram is still cited to a page)."""
    lines = []
    for i, f in enumerate(figures, 1):
        tag = next((t for t, h in by_tag.items() if h["chunk_id"] == f["hit"]["chunk_id"]), None)
        lines.append(f"  Image {i}: Fig. {f['number']} “{f['caption']}”, printed on "
                     f"p. {f['page']}" + (f" of source {tag}." if tag else "."))
    return "FIGURES (attached as images, in this order):\n" + "\n".join(lines)


def answer(question: str, hits: list[dict], llm, max_shared_words: int = 12,
           max_quote_words: int = 0, figures: list[dict] | None = None,
           task: str | None = None) -> dict:
    """An answer may repeat the book word for word up to a budget: max_quote_words in
    total, across however many runs, each cited and shown in quotes. Copy more than the
    budget and it is copying: one rewrite, then page pointers instead.

    `figures`: figures from `figures_for_hits` carrying a `png`, attached as images for a
    model that can see them. Their labels are the only answer to a "draw this" question.

    `task`: a key of TASK_RULES — what the teacher pressed rather than typed. It changes
    the shape of the answer, never which passages were retrieved."""
    if not hits:
        return {"answer": "Not covered in the indexed books.", "citations": [], "guarded": False,
                "quoted": False}
    by_tag = source_tags(hits)
    labels_all = [citation_label(h) for h in hits[:3]]
    source_text = " ".join(h.get("text", "") for h in hits)
    figures = [f for f in (figures or []) if f.get("png")]
    prompt = (f"SOURCES:\n{format_sources(hits)}\n\n"
              + (figure_block(figures, by_tag) + "\n\n" if figures else "")
              + f"QUESTION: {question}")
    system = (ANSWER_SYSTEM
              + (" " + HINDI_DRAW_RULE if _DEVANAGARI.search(question) else "")
              + (" " + QUOTE_RULE.format(n=max_quote_words) if max_quote_words else "")
              + (" " + FIGURE_RULE if figures else "")
              + (" " + TASK_RULES[task] if task in TASK_RULES else ""))

    def check(text: str) -> tuple[bool, list[tuple[int, int]]]:
        """(copies, the spans to show in quotes)

        max_quote_words is a budget for the whole answer, not one span's size. The older
        rule allowed exactly one run of up to 40 words and nothing else, which let an
        answer copy 40 words in one place but killed one that copied 12 and 12 -- 24 words,
        less text, refused. Spending the same budget across however many runs is therefore
        no more permissive in total, and it is what the measured failures needed: of 11
        guarded answers sampled over the boundary questions, 10 carried two or three runs
        adding up to less than one allowed statement (SN1 16+14, शीत युद्ध 12+12+12).

        A copied run is still only allowed when the answer says where it came from, and
        every run is shown in quotes."""
        spans = shared_spans(text, source_text, max_shared_words) if source_text else []
        if not spans:
            return False, []
        verbatim = sum(len(tokenize(text[s:e])) for s, e in spans)
        if verbatim <= max_quote_words and cited_tags(text, by_tag):
            return False, spans
        return True, []

    # joiners would shift the word offsets of the quote
    pngs = [f["png"] for f in figures]
    complete = lambda rules: (llm.complete(rules, prompt, pngs) if pngs
                              else llm.complete(rules, prompt)
                              ).replace("\u200d", "").replace("\u200c", "")
    text = complete(system)
    copied, quotes = check(text)
    if copied:
        text = complete(system + " " + _reword_rule(text, source_text, max_shared_words,
                                                    max_quote_words))
        copied, quotes = check(text)
        if copied:
            # still copying: give pointers instead of text
            return {"answer": "Please read the pages cited below.",
                    "citations": labels_all, "guarded": True, "quoted": False}
    labels = [f"[{t}] {citation_label(by_tag[t])}" for t in cited_tags(text, by_tag)]
    if quotes:
        text = _as_quote(text, quotes)
    return {"answer": text, "citations": labels, "guarded": False, "quoted": bool(quotes)}


def generate_section(section: dict, hits: list[dict], llm, max_shared_words: int = 12,
                     retries: int = 2, avoid: list[str] | None = None) -> list[dict]:
    """`avoid`: questions already set in earlier sections, so topics are not repeated."""
    by_tag = source_tags(hits)
    source_text = " ".join(h.get("text", "") for h in hits)
    accepted: list[dict] = []
    for _ in range(retries + 1):
        need = section["count"] - len(accepted)
        if need <= 0:
            break
        done = (avoid or []) + [q["question"] for q in accepted]
        prompt = (f"SECTION TYPE={section['type']} COUNT={need} MARKS_EACH={section['marks_each']}\n"
                  f"{TYPE_SPECS.get(section['type'], '')}\n"
                  + ("DO NOT REPEAT THESE TOPICS:\n" + "\n".join(f"- {d[:120]}" for d in done)
                     + "\n" if done else "")
                  + f"SOURCES:\n{format_sources(hits)}")
        try:
            items = _parse_json(llm.complete(PAPER_SYSTEM, prompt)).get("questions", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        for q in items:
            cites = [t for t in dict.fromkeys(str(c).strip("[] ") for c in q.get("citations") or [])
                     if t in by_tag]
            if not cites:
                continue  # unsupported question: drop
            if source_text and longest_shared_run(q["question"], source_text) >= max_shared_words:
                continue  # copied from the book: drop
            if section["type"] == "mcq":
                opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
                # TYPE_SPECS asks for exactly four; nothing checked, so a model that
                # returned none printed a multiple-choice question with nothing to choose
                if len(set(opts)) != 4:
                    continue
                q["options"] = opts
            elif section["type"] == "assertion_reason":
                q["options"] = AR_OPTIONS
            else:
                q["options"] = None
            q["citations"] = [citation_label(by_tag[t]) for t in cites]
            q["marks"] = section["marks_each"]
            accepted.append(q)
    return accepted[: section["count"]]


def render_paper(blueprint: dict, sections: dict[str, list[dict]]) -> tuple[str, str]:
    total = sum(q["marks"] for qs in sections.values() for q in qs)
    head = (f"# {blueprint['name']}\n\nClass {blueprint['class']} · "
            f"{blueprint['subject'].title()} · Time: {blueprint['duration_minutes']} min · "
            f"Maximum marks: {total}\n")
    paper, key, n = [head], [f"# Answer key — {blueprint['name']}\n"], 0
    for sec in blueprint["sections"]:
        qs = sections.get(sec["id"], [])
        paper.append(f"\n## Section {sec['id']}: {sec['title']}\n")
        key.append(f"\n## Section {sec['id']}\n")
        if len(qs) < sec["count"]:
            paper.append(f"_Only {len(qs)} of {sec['count']} questions passed checks; "
                         "add the rest manually._\n")
        for q in qs:
            n += 1
            paper.append(f"{n}. {q['question']} ({q['marks']})")
            for letter, opt in zip("abcd", q.get("options") or []):
                paper.append(f"   ({letter}) {opt}")
            ans = q["answer"]
            if isinstance(ans, list):  # marking points
                ans = "\n" + "\n".join(f"   - {a}" for a in ans)
            key.append(f"{n}. {ans}\n   _Source: {'; '.join(q['citations'])}_")
    return "\n".join(paper) + "\n", "\n".join(key) + "\n"
