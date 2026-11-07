"""The admin gate: the hash, the sessions, the lockout, and the HTTP surface in front.

Every limit in `reports/Offline school server auth design.md` that can be asserted is
asserted here, because the whole point of the surface is that it refuses. Most tests run
scrypt at a deliberately tiny `n` — the lockout tests make fifty attempts, and fifty real
hashes is thirty seconds — but `test_shipped_parameters` runs the real thing once, so the
cost and the record format a box actually writes are both measured rather than assumed.
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from functools import partial

import pytest

from ncert_rag import admin as adm
from ncert_rag import coverage
from ncert_rag.admin import (Admin, DEAD_AFTER, DELAY_LADDER, LOCK_AFTER, REFUSED,
                             SECRET_MAX, hash_secret, origin_ok, verify_secret)
from ncert_rag.serve import Handler, Server


class DirTenant:
    """A real directory tree, because this module's whole job is files with modes."""

    name = "test"

    def __init__(self, root):
        self.root = root
        for sub in ("auth", "logs", "outputs", "index", "figures"):
            (root / sub).mkdir(parents=True, exist_ok=True)

    def dir(self, kind):
        return self.root / kind


@pytest.fixture
def fast_kdf(monkeypatch):
    """scrypt at n=1024 instead of 131072. The record carries its own parameters, so this
    exercises exactly the code path a real box takes, 128x faster."""
    monkeypatch.setattr(adm, "SCRYPT_N", 1024)
    yield


@pytest.fixture
def gate(tmp_path, fast_kdf):
    return Admin(DirTenant(tmp_path))


# --- the stored hash -------------------------------------------------------------------

def test_hash_round_trip(fast_kdf):
    record = hash_secret("open sesame")
    ok, stale = verify_secret("open sesame", record)
    assert ok and not stale
    assert verify_secret("open sesam", record) == (False, False)
    assert verify_secret("", record) == (False, False)


def test_hash_is_salted(fast_kdf):
    assert hash_secret("same") != hash_secret("same")


@pytest.mark.parametrize("record", [
    "", "scrypt", "scrypt$$$$$", "bcrypt$12$x$y", "scrypt$a$8$1$c2FsdA$ZGs",
    "pbkdf2_sha256$600000$only-three-fields", "scrypt$1024$8$1$!!!$!!!",
])
def test_a_broken_record_refuses_rather_than_raises(record):
    assert verify_secret("anything", record) == (False, False)


def test_weaker_parameters_ask_for_a_rehash(fast_kdf):
    weak = hash_secret("s")                     # written at n=1024 by the fixture
    assert verify_secret("s", weak) == (True, False)
    adm.SCRYPT_N = 2048                         # the box is upgraded under the record
    ok, stale = verify_secret("s", weak)
    assert ok and stale, "a record below current parameters must ask to be rewritten"


def test_pbkdf2_record_is_read_by_prefix():
    """The fallback for a board whose Python lacks scrypt. Low rounds here on purpose:
    the format is what matters, not the cost."""
    import base64
    import hashlib
    salt = b"0123456789abcdef"
    dk = hashlib.pbkdf2_hmac("sha256", b"s", salt, 1000, dklen=32)
    b64 = lambda raw: base64.urlsafe_b64encode(raw).decode().rstrip("=")
    record = f"pbkdf2_sha256$1000${b64(salt)}${b64(dk)}"
    ok, stale = verify_secret("s", record)
    assert ok
    assert stale, "1000 rounds is far below the floor, and scrypt is available here"
    assert verify_secret("t", record)[0] is False


def test_shipped_parameters():
    """One real hash at the parameters a box writes, so the cost is measured and the
    record format is the documented one."""
    started = time.monotonic()
    record = hash_secret("a-real-secret")
    took = time.monotonic() - started
    assert record.startswith(f"scrypt${adm.SCRYPT_N}${adm.SCRYPT_R}${adm.SCRYPT_P}$")
    assert verify_secret("a-real-secret", record) == (True, False)
    assert took < 3.0, f"the KDF took {took:.2f}s; OWASP's budget is one second"


# --- the origin check ------------------------------------------------------------------

@pytest.mark.parametrize("origin,allowed,expect", [
    (None, {"http://box:8000"}, True),              # an old same-origin form POST
    ("", {"http://box:8000"}, True),
    ("null", {"http://box:8000"}, True),            # a sandboxed iframe, not a bypass
    ("http://box:8000", {"http://box:8000"}, True),
    ("http://box:8000", {"http://box:8000/"}, True),
    ("HTTP://BOX:8000", {"http://box:8000"}, True),
    ("http://box:8001", {"http://box:8000"}, False),
    ("https://box:8000", {"http://box:8000"}, False),
    ("http://evil.example", {"http://box:8000"}, False),
    ("http://box:8000.evil.example", {"http://box:8000"}, False),
    ("http://box:8000", set(), False),
])
def test_origin_ok(origin, allowed, expect):
    assert origin_ok(origin, allowed) is expect


# --- logging in ------------------------------------------------------------------------

def test_login_needs_a_secret_to_exist(gate):
    assert not gate.configured()
    out = gate.login("anything")
    assert out["ok"] is False and out["error"] == REFUSED
    assert out["delay"] == DELAY_LADDER[0], "an unset box must look like a wrong guess"


def test_login_and_session(gate):
    secret = gate.new_secret()
    assert gate.configured()
    out = gate.login(secret)
    assert out["ok"] and out["delay"] == 0
    session = gate.session(out["token"])
    assert session is not None and session.csrf == out["csrf"]
    assert gate.session("not-a-token") is None
    assert gate.session(None) is None


def test_the_secret_is_never_stored(gate):
    secret = gate.new_secret()
    stored = (gate.path).read_text()
    assert secret not in stored
    assert json.loads(stored)["record"].startswith("scrypt$")


def test_record_and_keys_are_0600(gate):
    gate.new_secret()
    gate.handle_key()
    assert oct(os.stat(gate.path).st_mode & 0o777) == "0o600"
    assert oct(os.stat(gate.keys_path).st_mode & 0o777) == "0o600"


def test_a_long_secret_never_reaches_the_kdf(gate, monkeypatch):
    gate.new_secret()
    monkeypatch.setattr(adm, "verify_secret",
                        lambda *a: pytest.fail("the KDF ran on an oversized secret"))
    out = gate.login("x" * (SECRET_MAX + 1))
    assert out["ok"] is False


def test_the_delay_ladder_climbs_and_stops(gate):
    gate.new_secret()
    delays = [gate.login("wrong")["delay"] for _ in range(6)]
    assert delays[:4] == list(DELAY_LADDER)
    assert delays[4:] == [DELAY_LADDER[-1], DELAY_LADDER[-1]], "the ladder has a top"


def test_lockout_holds_a_right_secret_out(gate):
    secret = gate.new_secret()
    for _ in range(LOCK_AFTER):
        assert gate.login("wrong")["ok"] is False
    out = gate.login(secret)
    assert out["ok"] is False, "the correct secret must be refused while locked"
    assert out["error"] == REFUSED, "and refused in the same words as a wrong one"


def test_a_good_login_clears_the_window(gate):
    secret = gate.new_secret()
    for _ in range(LOCK_AFTER - 1):
        gate.login("wrong")
    assert gate.login(secret)["ok"] is True
    assert gate.login("wrong")["delay"] == DELAY_LADDER[0], "the window was not cleared"


def test_the_window_slides(gate, monkeypatch):
    secret = gate.new_secret()
    now = [1000.0]
    monkeypatch.setattr(adm.time, "monotonic", lambda: now[0])
    for _ in range(LOCK_AFTER - 1):
        gate.login("wrong")
    now[0] += adm.LOCK_WINDOW + 1
    assert gate.login(secret)["ok"] is True, "failures older than the window must lapse"


def test_the_lock_lifts(gate, monkeypatch):
    secret = gate.new_secret()
    now = [1000.0]
    monkeypatch.setattr(adm.time, "monotonic", lambda: now[0])
    for _ in range(LOCK_AFTER):
        gate.login("wrong")
    assert gate.login(secret)["ok"] is False
    now[0] += adm.LOCK_SECONDS + 1
    assert gate.login(secret)["ok"] is True


def test_the_permanent_lock_survives_a_restart(tmp_path, fast_kdf, monkeypatch):
    tenant = DirTenant(tmp_path)
    gate = Admin(tenant)
    secret = gate.new_secret()
    now = [1000.0]
    monkeypatch.setattr(adm.time, "monotonic", lambda: now[0])
    for _ in range(DEAD_AFTER):
        gate.login("wrong")
        now[0] += adm.LOCK_WINDOW + 1       # never tripping the 15-minute lock
    assert json.loads(gate.path.read_text())["dead"] is True

    restarted = Admin(tenant)               # a new process, a cleared memory window
    assert restarted.login(secret)["ok"] is False, "50 failures must outlive a restart"
    restarted.unlock()
    assert restarted.login(secret)["ok"] is True


def test_rotating_ends_every_session(gate):
    first = gate.new_secret()
    token = gate.login(first)["token"]
    assert gate.session(token) is not None
    second = gate.new_secret()
    assert gate.session(token) is None
    assert gate.login(first)["ok"] is False
    assert gate.login(second)["ok"] is True


# --- sessions --------------------------------------------------------------------------

def test_idle_timeout(gate, monkeypatch):
    secret = gate.new_secret()
    now = [1000.0]
    monkeypatch.setattr(adm.time, "monotonic", lambda: now[0])
    token = gate.login(secret)["token"]
    now[0] += adm.IDLE_SECONDS - 1
    assert gate.session(token) is not None, "a request inside the window must be served"
    now[0] += adm.IDLE_SECONDS - 1          # and must have reset the window
    assert gate.session(token) is not None
    now[0] += adm.IDLE_SECONDS + 1
    assert gate.session(token) is None


def test_absolute_timeout_is_not_reset_by_use(gate, monkeypatch):
    secret = gate.new_secret()
    now = [1000.0]
    monkeypatch.setattr(adm.time, "monotonic", lambda: now[0])
    token = gate.login(secret)["token"]
    for _ in range(20):                     # busy all day, never idle
        now[0] += adm.IDLE_SECONDS - 1
        gate.session(token)
    assert now[0] - 1000.0 > adm.ABSOLUTE_SECONDS
    assert gate.session(token) is None, "eight hours is a ceiling, not a window"


def test_logout_invalidates_server_side(gate):
    secret = gate.new_secret()
    token = gate.login(secret)["token"]
    gate.logout(token)
    assert gate.session(token) is None
    gate.logout(token)                      # twice is not an error
    gate.logout(None)


def test_a_new_login_does_not_disturb_the_old_session(gate):
    secret = gate.new_secret()
    first = gate.login(secret)["token"]
    second = gate.login(secret)["token"]
    assert first != second
    assert gate.session(first) is not None and gate.session(second) is not None
    assert gate.count() == 2


def test_expired_sessions_are_swept(gate, monkeypatch):
    secret = gate.new_secret()
    now = [1000.0]
    monkeypatch.setattr(adm.time, "monotonic", lambda: now[0])
    gate.login(secret)
    now[0] += adm.ABSOLUTE_SECONDS + 1
    gate.login(secret)
    assert gate.count() == 1, "the dead session should not still be in the table"


def test_csrf_tokens_are_per_session(gate):
    secret = gate.new_secret()
    a, b = gate.login(secret), gate.login(secret)
    sa = gate.session(a["token"])
    assert gate.check_csrf(sa, a["csrf"]) is True
    assert gate.check_csrf(sa, b["csrf"]) is False
    assert gate.check_csrf(sa, None) is False
    assert gate.check_csrf(sa, "") is False


# --- the audit log ---------------------------------------------------------------------

def test_audit_log_records_outcomes_and_no_credentials(gate):
    secret = gate.new_secret()
    gate.login("wrong")
    out = gate.login(secret)
    gate.logout(out["token"])
    text = gate.audit_path.read_text()
    events = [json.loads(line)["event"] for line in text.splitlines()]
    assert events == ["secret-set", "login-failed", "login-ok", "logout"]
    assert secret not in text
    assert out["token"] not in text, "a log holding live tokens is a credential store"
    assert out["csrf"] not in text
    assert oct(os.stat(gate.audit_path).st_mode & 0o777) == "0o600"


def test_the_audit_handle_correlates_two_lines(gate):
    secret = gate.new_secret()
    out = gate.login(secret)
    gate.logout(out["token"])
    lines = [json.loads(l) for l in gate.audit_path.read_text().splitlines()]
    handles = {l["session"] for l in lines if "session" in l}
    assert len(handles) == 1 and len(handles.pop()) == 10


def test_the_audit_log_is_capped(gate, monkeypatch):
    monkeypatch.setattr(adm, "AUDIT_MAX_BYTES", 200)
    for _ in range(50):
        gate.audit("login-failed", reason="x" * 20)
    assert gate.audit_path.stat().st_size < 500


# --- the HTTP surface ------------------------------------------------------------------

class AdminEngine:
    """Everything the admin handler reads, and nothing that needs a GPU."""

    classes, subjects = [10], ["science"]
    settings: dict = {}

    def __init__(self, tenant):
        self.tenant = tenant
        self.index = type("Idx", (), {"meta": [{"class": 10, "subject": "science"}]})()


def _open(httpd):
    return http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)


@pytest.fixture
def box(tmp_path, fast_kdf):
    """A server with the admin surface mounted and one known secret."""
    tenant = DirTenant(tmp_path)
    gate = Admin(tenant)
    secret = gate.new_secret()
    httpd = Server(("127.0.0.1", 0), partial(Handler, AdminEngine(tenant), admin=gate,
                                             origins=("http://box:8000",)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd, gate, secret, tenant
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def unmounted(tmp_path):
    """The state the box ships in: `rag serve` with no --admin."""
    tenant = DirTenant(tmp_path)
    httpd = Server(("127.0.0.1", 0), partial(Handler, AdminEngine(tenant)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _request(httpd, method, path, body=None, headers=None):
    c = _open(httpd)
    try:
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        return r.status, r.read(), dict(r.getheaders())
    finally:
        c.close()


@pytest.mark.parametrize("method,path", [
    ("GET", "/admin"), ("GET", "/admin/report"), ("POST", "/admin/login"),
    ("POST", "/admin/reports/clear"), ("POST", "/admin/logout"),
])
def test_nothing_is_mounted_without_the_flag(unmounted, method, path):
    status, _, _ = _request(unmounted, method, path, body="{}" if method == "POST" else None,
                            headers={"Content-Length": "2"} if method == "POST" else None)
    assert status == 404


def test_the_login_page_is_served_and_discloses_nothing(box):
    httpd, _, secret, _ = box
    status, body, headers = _request(httpd, "GET", "/admin")
    assert status == 200
    assert b"Admin secret for this box" in body
    assert secret.encode() not in body
    assert headers["Cache-Control"] == "no-store"


def test_the_report_needs_a_session(box):
    httpd, _, _, _ = box
    status, body, headers = _request(httpd, "GET", "/admin/report")
    assert status == 401
    assert json.loads(body)["error"] == "sign in"
    assert headers["Cache-Control"] == "no-store"
    assert "Max-Age=0" in headers["Set-Cookie"], "a dead cookie should be cleared"


def _login(httpd, secret):
    body = json.dumps({"secret": secret})
    status, payload, headers = _request(
        httpd, "POST", "/admin/login", body=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
    return status, json.loads(payload or b"{}"), headers


def test_login_sets_an_httponly_samesite_cookie(box):
    httpd, _, secret, _ = box
    status, payload, headers = _login(httpd, secret)
    assert status == 200 and payload["csrf"]
    cookie = headers["Set-Cookie"]
    assert cookie.startswith("id=")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert "Path=/admin" in cookie, "the cookie must not ride on teacher requests"
    assert "Secure" not in cookie, "a Secure cookie is never returned over plain HTTP"


def test_a_wrong_secret_is_refused_in_the_same_words(box):
    httpd, _, _, _ = box
    status, payload, headers = _login(httpd, "wrong")
    assert status == 403 and payload["error"] == REFUSED
    assert "Set-Cookie" not in headers


def test_the_report_reads_the_logs(box):
    httpd, _, secret, tenant = box
    coverage.log_abstention(tenant.dir("logs"), "What is a quark?",
                            {"class": 10, "subject": "science"}, "english", None)
    (tenant.dir("logs") / coverage.FLAGGED).write_text(json.dumps({
        "at": "2026-11-05T00:00:00+00:00", "question": "Explain refraction.",
        "answer": "x", "citations": ["NCERT Class 10 Science (english, 2026-27), Ch. 10, p. 1"],
        "note": "the lens is wrong"}) + "\n", encoding="utf-8")
    _, payload, headers = _login(httpd, secret)
    cookie = headers["Set-Cookie"].split(";")[0]
    status, body, _ = _request(httpd, "GET", "/admin/report", headers={"Cookie": cookie})
    assert status == 200
    data = json.loads(body)
    assert data["csrf"] == payload["csrf"]
    assert data["report"]["abstentions"] == 1 and data["report"]["flagged"] == 1
    assert data["report"]["topics"][0]["question"] == "What is a quark?"
    assert data["report"]["recent_flags"][0]["lesson"] == "Class 10 Science (english) Ch. 10"
    assert data["box"]["tenant"] == "test" and data["box"]["sessions"] == 1


def _post(httpd, path, cookie, csrf, origin="http://box:8000"):
    headers = {"Content-Type": "application/json", "Content-Length": "2"}
    if cookie:
        headers["Cookie"] = cookie
    if csrf is not None:
        headers["X-CSRF-Token"] = csrf
    if origin is not None:
        headers["Origin"] = origin
    return _request(httpd, "POST", path, body="{}", headers=headers)


def test_clearing_needs_session_origin_and_csrf(box):
    httpd, _, secret, tenant = box
    log = tenant.dir("logs") / coverage.FLAGGED
    log.write_text('{"at":"2026-11-05T00:00:00+00:00","question":"q"}\n', encoding="utf-8")
    _, payload, headers = _login(httpd, secret)
    cookie, csrf = headers["Set-Cookie"].split(";")[0], payload["csrf"]

    assert _post(httpd, "/admin/reports/clear", None, csrf)[0] == 401
    assert _post(httpd, "/admin/reports/clear", cookie, None)[0] == 403
    assert _post(httpd, "/admin/reports/clear", cookie, "wrong")[0] == 403
    assert _post(httpd, "/admin/reports/clear", cookie, csrf,
                 origin="http://evil.example")[0] == 403
    assert log.read_text(), "nothing should have been cleared by a refused request"

    status, body, _ = _post(httpd, "/admin/reports/clear", cookie, csrf)
    assert status == 200
    archived = json.loads(body)["archived"]
    assert len(archived) == 1 and archived[0].startswith("flagged-")
    assert log.read_text() == "", "the live log should be empty"
    kept = (tenant.dir("outputs") / archived[0]).read_text()
    assert "2026-11-05" in kept, "the archive must hold what was cleared"


def test_logout_ends_the_session(box):
    httpd, _, secret, _ = box
    _, payload, headers = _login(httpd, secret)
    cookie = headers["Set-Cookie"].split(";")[0]
    status, _, out_headers = _post(httpd, "/admin/logout", cookie, payload["csrf"])
    assert status == 200 and "Max-Age=0" in out_headers["Set-Cookie"]
    assert _request(httpd, "GET", "/admin/report", headers={"Cookie": cookie})[0] == 401


def test_an_unknown_admin_path_is_a_404_not_a_hint(box):
    httpd, _, secret, _ = box
    _, payload, headers = _login(httpd, secret)
    cookie = headers["Set-Cookie"].split(";")[0]
    assert _request(httpd, "GET", "/admin/settings", headers={"Cookie": cookie})[0] == 404
    assert _post(httpd, "/admin/rebuild", cookie, payload["csrf"])[0] == 404


def test_the_teacher_page_still_works_with_admin_mounted(box):
    httpd, _, _, _ = box
    status, body, headers = _request(httpd, "GET", "/")
    assert status == 200 and b"<!doctype html>" in body
    assert "Cache-Control" not in headers, "only /admin is no-store"


@pytest.mark.parametrize("path,csrf", [
    ("/admin/logout", True),            # succeeds, and ignores the body it was sent
    ("/admin/rebuild", True),           # 404 after the checks pass
    ("/admin/reports/clear", False),    # 403 before them
])
def test_a_refused_admin_post_leaves_nothing_in_the_socket(box, path, csrf):
    """One connection, two requests. A handler that answers without reading the body
    leaves those bytes to be parsed as the next request line, which is how a refusal
    turns into a 400 on the request after it."""
    httpd, _, secret, _ = box
    _, payload, headers = _login(httpd, secret)
    cookie = headers["Set-Cookie"].split(";")[0]
    c = _open(httpd)
    try:
        body = json.dumps({"ignored": "x" * 40})
        c.request("POST", path, body=body, headers={
            "Cookie": cookie, "Origin": "http://box:8000",
            "Content-Type": "application/json", "Content-Length": str(len(body)),
            **({"X-CSRF-Token": payload["csrf"]} if csrf else {})})
        first = c.getresponse()
        first.read()
        assert first.status in (200, 403, 404)
        if first.will_close:
            return      # a refusal is allowed to close the connection instead
        c.request("GET", "/health")
        second = c.getresponse()
        second.read()
        assert second.status == 200, "the body of the first request was parsed as this one"
    finally:
        c.close()


def test_a_body_without_content_length_is_refused(box):
    """The admin surface inherits the hardening rather than bypassing it."""
    httpd, _, _, _ = box
    c = _open(httpd)
    try:
        c.putrequest("POST", "/admin/login")
        c.putheader("Content-Type", "application/json")
        c.endheaders()
        assert c.getresponse().status == 411
    finally:
        c.close()


# --- the coverage report ---------------------------------------------------------------

def test_abstentions_are_recorded_without_identity(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    coverage.log_abstention(logs, "What is a quark?\n\u0007",
                            {"class": 12, "subject": "physics", "chapter": [1, 2]},
                            "english", None)
    record = json.loads((logs / coverage.ABSTENTIONS).read_text().splitlines()[0])
    assert record["question"] == "What is a quark?"       # control characters stripped
    assert record["class"] == 12 and record["chapters"] == [1, 2]
    assert set(record) == {"at", "question", "class", "subject", "medium", "chapters", "task"}


def test_an_empty_question_is_not_recorded(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    coverage.log_abstention(logs, "   ", {}, None, None)
    assert not (logs / coverage.ABSTENTIONS).exists()


def test_the_abstention_log_is_capped(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(coverage, "ABSTENTIONS_MAX_BYTES", 300)
    for i in range(100):
        coverage.log_abstention(logs, f"question {i}", {"class": 10}, None, None)
    assert (logs / coverage.ABSTENTIONS).stat().st_size < 700


def test_repeated_questions_are_counted_once(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    for q in ("What is a quark?", "what is a quark", "What is a quark?!",
              "Explain the nephron."):
        coverage.log_abstention(logs, q, {"class": 12, "subject": "physics"}, None, None)
    rep = coverage.report(logs)
    assert rep["abstentions"] == 4
    assert rep["topics"][0] == {"question": "What is a quark?", "asked": 3}
    assert rep["by_lesson"] == [{"lesson": "Class 12 Physics", "count": 4}]


def test_a_half_written_line_does_not_break_the_report(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / coverage.ABSTENTIONS).write_text(
        '{"at":"2026-11-05T00:00:00+00:00","question":"good"}\n{"at":"2026-11',
        encoding="utf-8")
    rep = coverage.report(logs)
    assert rep["abstentions"] == 1 and rep["unreadable_lines"] == 1


def test_since_filters_both_logs(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / coverage.ABSTENTIONS).write_text(
        '{"at":"2026-10-01T00:00:00+00:00","question":"old"}\n'
        '{"at":"2026-11-01T00:00:00+00:00","question":"new"}\n', encoding="utf-8")
    rep = coverage.report(logs, since="2026-10-15")
    assert rep["abstentions"] == 1 and rep["topics"][0]["question"] == "new"


def test_a_lesson_nobody_set_says_so(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    coverage.log_abstention(logs, "anything", {}, None, None)
    assert coverage.report(logs)["by_lesson"] == [{"lesson": "(no lesson set)", "count": 1}]


def test_every_endpoint_the_admin_page_calls_is_one_the_server_mounts():
    """The admin page's JavaScript lives in `web/admin.html` (change 69) and the routes
    live in `serve.py`; nothing but this checks they still name the same paths. The page
    is the only client these four endpoints have."""
    import inspect
    import re

    from ncert_rag.serve import Handler, _web

    html = _web("admin.html")
    asked = set(re.findall(r'fetch\(\s*"(/admin[a-z/]*)"', html))
    assert {"/admin/login", "/admin/logout", "/admin/report",
            "/admin/reports/clear"} == asked
    src = inspect.getsource(Handler._admin_get) + inspect.getsource(Handler._admin_post)
    served = set(re.findall(r'"(/admin[a-z/]*)"', src))
    assert "/admin/login" in served, "route extraction stopped working"
    assert asked <= served
