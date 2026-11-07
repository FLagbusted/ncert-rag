"""The HTTP layer on its own: no index, no embedder, no model.

These are the limits an open LAN service needs and `BaseHTTPRequestHandler` does not have.
"""
from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from functools import partial

import pytest

from ncert_rag.serve import (FLAGS_MAX_BYTES, MAX_BODY, Handler, Server, _CONTROL)


class FakeTenant:
    name = "test"

    def dir(self, kind):
        raise AssertionError(f"the HTTP tests must not touch {kind}")


class FakeEngine:
    """Everything the handler reads off an Engine, and nothing that needs a GPU."""

    tenant = FakeTenant()
    classes, subjects = [10], ["science"]
    settings: dict = {}

    def __init__(self):
        self.index = type("Idx", (), {"meta": [{"class": 10, "subject": "science"}]})()
        self.asked, self.tasks, self.filters = [], [], []

    def ask(self, question, filters, medium, task=None):
        self.asked.append(question)
        self.tasks.append(task)
        self.filters.append(filters)
        return {"answer": "Light bends.", "citations": ["Class 10 Science, Ch. 10, p. 1"],
                "guarded": False, "quoted": 0, "read_figures": [], "figures": [],
                "hits": []}

    def chapters(self, cls, subject, medium):
        self.last_chapters = (cls, subject, medium)
        return [{"book_code": "jesc1", "chapter": 10}]

    def board_questions(self, question, filters, medium):
        self.board = (question, filters, medium)
        hit = {"chunk_id": "ncert/class10/english/science/jesc1_2026-27/ch10#0001",
               "publisher": "ncert", "class": 10, "subject": "science",
               "medium": "english", "edition": "2026-27", "chapter": 10, "pages": [1],
               "doc_id": "ncert/class10/english/science/jesc1_2026-27/ch10", "text": "t"}
        label = "NCERT Class 10 Science (english, 2026-27), Ch. 10, p. 1"
        return {"hits": [hit], "questions": [
            {"question": "Which lens is used?", "answer": "Convex.", "marks": 1,
             "type": "mcq", "options": ["a", "b", "c", "d"], "citations": [label]},
            {"question": "Explain refraction.", "answer": "Light bends.", "marks": 3,
             "type": "short", "options": None, "citations": [label]}]}


@pytest.fixture
def server():
    engine = FakeEngine()
    httpd = Server(("127.0.0.1", 0), partial(Handler, engine))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd, engine
    httpd.shutdown()
    httpd.server_close()


def _conn(httpd):
    return http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)


def _post(httpd, body: bytes, headers: dict | None = None, path: str = "/ask"):
    """A POST whose headers may lie about the body, which http.client would not allow."""
    c = _conn(httpd)
    c.putrequest("POST", path, skip_accept_encoding=True)
    for k, v in (headers if headers is not None else {"Content-Length": str(len(body))}).items():
        c.putheader(k, v)
    c.endheaders()
    if body:
        c.send(body)
    r = c.getresponse()
    out = (r.status, json.loads(r.read() or b"{}"))
    c.close()
    return out


def _page_calls(name: str) -> set[tuple[str, str]]:
    """(method, path) for every endpoint a page asks for: fetch() calls and the two
    image sources. The teacher page uses paths relative to `/`, so they are made
    absolute here the way a browser would."""
    import re
    from ncert_rag.serve import _web

    html = _web(name)
    calls = set()
    for m in re.finditer(r'fetch\(\s*"([^"?]+)', html):
        tail = html[m.end():m.end() + 120]
        calls.add(("POST" if '"POST"' in tail.split("fetch(")[0] else "GET", m.group(1)))
    for m in re.finditer(r'src\s*=\s*"([a-z.]+)\?', html):
        calls.add(("GET", m.group(1)))
    return {(meth, path if path.startswith("/") else "/" + path) for meth, path in calls}


def _routes() -> set[str]:
    """Every path literal the handler dispatches on, read off its own source."""
    import inspect
    import re
    from ncert_rag.serve import Handler

    src = inspect.getsource(Handler.do_GET) + inspect.getsource(Handler.do_POST)
    found = set(re.findall(r'"(/[a-z./]*)"', src))
    assert {"/health", "/ask", "/admin"} <= found, "route extraction stopped working"
    return found


def test_every_endpoint_the_teacher_page_calls_is_one_the_server_serves():
    """The page and the handler are the two halves of one contract and nothing checked
    they still agreed: the JS was 453 lines inside a Python string, so renaming a route
    broke the teacher's page silently while every endpoint test went on passing."""
    calls = _page_calls("teacher.html")
    assert {("GET", "/health"), ("POST", "/ask"), ("POST", "/worksheet.pdf"),
            ("GET", "/figure"), ("GET", "/page")} <= calls      # the page really asks
    routes = _routes()
    assert {path for _, path in calls} <= routes


def test_the_pages_are_files_on_disk_and_are_served_whole(server):
    """They are files now, not string constants (change 69). A page that fails to load
    must fail at import, where it is seen, not on the first teacher to open the box."""
    from ncert_rag.serve import PAGE, _web

    assert (Path(__file__).resolve().parent.parent
            / "src/ncert_rag/web/teacher.html").read_text(encoding="utf-8") == PAGE
    httpd, _ = server
    c = _conn(httpd)
    c.request("GET", "/")
    body = c.getresponse().read().decode()
    c.close()
    assert body == _web("teacher.html")


def test_page_and_health(server):
    httpd, _ = server
    c = _conn(httpd)
    c.request("GET", "/")
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/html")
    assert b"<form id=\"f\">" in r.read()
    c.request("GET", "/health")
    health = json.loads(c.getresponse().read())
    assert health == {"status": "ok", "tenant": "test", "chunks": 1,
                      "classes": [10], "subjects": ["science"]}
    c.close()


def test_ask_answers_and_rejects_an_empty_question(server):
    httpd, engine = server
    status, out = _post(httpd, json.dumps({"question": "How does light bend?"}).encode())
    assert status == 200 and out["answer"] == "Light bends."
    assert out["citations"] == ["Class 10 Science, Ch. 10, p. 1"] and out["took_ms"] >= 0
    assert engine.asked == ["How does light bend?"]
    assert _post(httpd, b'{"question": "  "}')[0] == 400
    assert _post(httpd, b'{"question": ')[0] == 400          # not JSON


def test_a_lying_content_length_cannot_allocate_the_box(server):
    """`rfile.read(Content-Length)` would otherwise believe a 4 GB claim."""
    httpd, engine = server
    status, out = _post(httpd, b'{"question": "hi"}',
                        {"Content-Length": str(4 * 1024 ** 3), "Content-Type": "application/json"})
    assert status == 413 and str(MAX_BODY) in out["error"]
    assert engine.asked == []


def test_a_body_without_a_length_or_in_chunks_is_refused_not_guessed(server):
    httpd, _ = server
    assert _post(httpd, b"", {})[0] == 411
    assert _post(httpd, b"", {"Content-Length": "-1"})[0] == 411
    assert _post(httpd, b"", {"Content-Length": "lots"})[0] == 411
    assert _post(httpd, b"", {"Transfer-Encoding": "chunked"})[0] == 501


def test_an_unread_body_closes_the_connection(server):
    """A refusal leaves the body in the socket, where it would be read as the next request."""
    httpd, _ = server
    c = _conn(httpd)
    c.putrequest("POST", "/ask", skip_accept_encoding=True)
    c.putheader("Content-Length", str(MAX_BODY + 1))
    c.endheaders()
    r = c.getresponse()
    assert r.status == 413 and r.getheader("Connection") == "close"
    assert r.will_close
    c.close()


def _pdf(httpd, spec: dict):
    body = json.dumps(spec).encode()
    c = _conn(httpd)
    c.request("POST", "/worksheet.pdf", body, {"Content-Length": str(len(body))})
    r = c.getresponse()
    out = (r.status, r.getheader("Content-Type"), r.getheader("Content-Disposition"), r.read())
    c.close()
    return out


def test_a_worksheet_downloads_as_a_pdf_named_after_itself(server):
    httpd, _ = server
    status, ctype, disposition, body = _pdf(httpd, {
        "title": "Class 10 Science: Light", "lines": 4, "answer_key": True,
        "items": [{"question": "How does light bend?", "answer": "Towards the normal.",
                   "citations": ["[S1] NCERT Class 10 Science, Ch. 9, p. 14"], "figures": []}]})
    assert status == 200 and ctype == "application/pdf"
    assert body.startswith(b"%PDF") and len(body) > 1000
    assert "Class%2010%20Science%20Light.pdf" in disposition   # a colon is not a path here


def test_a_worksheet_with_nothing_in_it_is_refused(server):
    httpd, _ = server
    assert _pdf(httpd, {"title": "Empty", "items": []})[0] == 400


def test_a_worksheet_figure_outside_this_tenant_is_refused_before_any_file_is_opened(server):
    """`FakeTenant.dir` raises: reaching the figure store at all would fail this test."""
    httpd, _ = server
    status, ctype, _, body = _pdf(httpd, {
        "items": [{"question": "q", "answer": "a", "citations": [],
                   "figures": [{"doc_id": "../../../etc/passwd", "number": "1"}]}]})
    assert status == 200 and ctype == "application/pdf" and body.startswith(b"%PDF")


def test_unknown_paths(server):
    httpd, _ = server
    c = _conn(httpd)
    c.request("GET", "/secrets")
    assert c.getresponse().status == 404
    c.close()
    assert _post(httpd, b"{}", path="/admin")[0] == 404


def test_connections_beyond_the_ceiling_are_turned_away_not_queued(server):
    """A keep-alive connection holds its thread between requests, so an unbounded server
    hands out a thread per socket to anyone who opens them."""
    engine = FakeEngine()
    one = type("One", (Server,), {"max_connections": 1})(("127.0.0.1", 0), partial(Handler, engine))
    threading.Thread(target=one.serve_forever, daemon=True).start()
    try:
        held = _conn(one)
        held.request("POST", "/ask", b'{"question": "hi"}',
                     {"Content-Type": "application/json"})
        assert held.getresponse().status == 200      # the slot is now held by that thread
        turned_away = _conn(one)
        turned_away.request("GET", "/health")
        r = turned_away.getresponse()
        assert r.status == 503 and r.will_close
        turned_away.close()
        held.close()
    finally:
        one.shutdown()
        one.server_close()


def test_a_question_cannot_write_its_own_log_line(server):
    assert _CONTROL.sub("?", 'GET /x\r\n  1.2.3.4 "GET / HTTP/1.1" 200') == (
        'GET /x??  1.2.3.4 "GET / HTTP/1.1" 200')


def test_the_handler_does_not_wait_for_ever(server):
    assert Handler.timeout == 15 and Handler.protocol_version == "HTTP/1.1"


class FlagTenant(FakeTenant):
    """Only the logs directory, so a flag test cannot touch an index or a PDF."""

    def __init__(self, logs):
        self._logs = logs

    def dir(self, kind):
        if kind == "logs":
            return self._logs
        raise AssertionError(f"the flag tests must not touch {kind}")


@pytest.fixture
def flag_server(tmp_path):
    engine = FakeEngine()
    engine.tenant = FlagTenant(tmp_path / "logs")
    httpd = Server(("127.0.0.1", 0), partial(Handler, engine))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd, tmp_path / "logs" / "flagged.jsonl"
    httpd.shutdown()
    httpd.server_close()


def test_chapters_come_from_the_index(server):
    httpd, engine = server
    c = _conn(httpd)
    c.request("GET", "/chapters?class=10&subject=science&medium=english")
    r = c.getresponse()
    assert r.status == 200
    assert json.loads(r.read()) == {"chapters": [{"book_code": "jesc1", "chapter": 10}]}
    assert engine.last_chapters == (10, "science", "english")
    c.request("GET", "/chapters?class=ten")      # a class is a number or it is nothing
    assert c.getresponse().status == 400
    c.close()


def test_page_holds_the_doc_id_to_the_naming_convention(server):
    httpd, _ = server
    c = _conn(httpd)
    for query in ("doc=../../../etc/passwd&page=1", "doc=&page=1",
                  "doc=ncert/class10/english/science/jesc1_2026-27/ch10&page=notanumber"):
        c.request("GET", "/page?" + query)
        r = c.getresponse()
        assert r.status == 400, query
        r.read()
    c.close()


def test_an_unknown_task_is_dropped_and_a_known_one_is_passed_on(server):
    httpd, engine = server
    for sent, expected in ((None, None), ("explain", "explain"), ("simplify", "simplify"),
                           ("../../etc/passwd", None), ("", None), (123, None)):
        status, out = _post(httpd, json.dumps({"question": "q", "task": sent}).encode())
        assert status == 200 and out["task"] == expected, sent
    assert engine.tasks == [None, "explain", "simplify", None, None, None]


def test_the_chapter_filter_reaches_the_engine(server):
    httpd, engine = server
    _post(httpd, json.dumps({"question": "q", "class": 10, "chapters": [10]}).encode())
    assert engine.filters[-1]["chapter"] == [10]
    _post(httpd, json.dumps({"question": "q", "class": 10}).encode())
    assert "chapter" not in engine.filters[-1]


def test_a_flagged_answer_is_recorded_without_anything_about_who_sent_it(flag_server):
    httpd, path = flag_server
    status, out = _post(httpd, json.dumps({
        "question": "What is refraction?", "answer": "Light bends.",
        "citations": ["Class 10 Science, Ch. 10, p. 1"], "task": "explain",
        "note": "wrong page\r\nsecond line"}).encode(), path="/flag")
    assert status == 200 and out == {"status": "recorded"}
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["question"] == "What is refraction?"
    assert record["answer"] == "Light bends." and record["task"] == "explain"
    assert not _CONTROL.search(record["note"])        # one report is one line in the log
    assert set(record) == {"at", "question", "answer", "citations", "task", "note"}
    assert _post(httpd, b'{"note": "no question"}', path="/flag")[0] == 400


def test_board_questions_go_through_the_paper_generator_not_the_answer(server):
    """The button used to ask `answer()` for four questions as prose: no marks, no options,
    and one copied line cost all four. It reaches `generate_section` now, so each question
    arrives on its own with its marks and its citation."""
    httpd, engine = server
    status, out = _post(httpd, json.dumps({
        "question": "refraction", "class": 10, "task": "questions"}).encode())
    assert status == 200 and out["task"] == "questions"
    assert engine.asked == []                 # the answer path was not used at all
    assert out["answer"] == "" and len(out["questions"]) == 2
    first, second = out["questions"]
    assert first["marks"] == 1 and first["type"] == "mcq" and len(first["options"]) == 4
    assert second["marks"] == 3 and second["options"] is None
    assert all(q["citations"] for q in out["questions"])
    # the source cards are the pages those questions cite, so "See page N" still works
    assert len(out["sources"]) == 1 and out["sources"][0]["pages"] == [1]
    assert out["sources"][0]["doc_id"].endswith("ch10")
    assert out["took_ms"] >= 0 and out["guarded"] is False


def test_the_flag_log_stops_growing_at_its_cap(flag_server):
    httpd, path = flag_server
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * FLAGS_MAX_BYTES)
    status, out = _post(httpd, json.dumps({"question": "q"}).encode(), path="/flag")
    assert status == 507 and "full" in out["error"]
    assert path.stat().st_size == FLAGS_MAX_BYTES     # nothing was appended
