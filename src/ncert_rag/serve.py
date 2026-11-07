"""One resident process behind a small JSON API, so the index and the models are loaded
once instead of per question: a cold `rag ask` spends ~9 s loading the index and ~15 s
loading the embedder before the model is even asked.

Standard library only — a school box needs nothing installed beyond the engine itself.

Teachers are not asked to sign in, and that is a decision rather than an omission (DECISIONS
37): holding no accounts and storing no personal data is what keeps a school box outside the
DPDP Act altogether, and it is where every comparable offline school box (RACHEL,
Internet-in-a-Box, SolarSPELL) landed. It binds to localhost unless --host says otherwise,
and it is meant for a staffroom LAN, never the open internet — plain HTTP on a LAN address
is readable by anything on the segment.

An open service still has to survive a careless or hostile client, and
`BaseHTTPRequestHandler` survives none of it unaided: it never reads a request body, so
`rfile.read(Content-Length)` reads whatever the client claims; its `timeout` is None, so one
silent socket holds a thread for ever; and it starts a thread per connection without limit.
The three limits below are all there is between that and the box.
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from . import coverage
from .admin import Admin, origin_ok
from .config import Tenant
from .embed import get_embedder
from .extract import pdf_page_for
from .figures import load_figures, render_figure, render_page
from .generate import TASK_RULES, citation_label
from .index import Index
from .llm import get_llm
from .paths import parse_source_path
from .query import (answer_with_figures, board_questions, cited_passages,
                    retrieve)
from .worksheet import build as build_worksheet

MAX_BODY = 64 * 1024      # a question is a few hundred bytes; this leaves room for a hundred
IDLE_TIMEOUT = 15         # seconds a connection may sit silent before its thread is taken back
MAX_CONNECTIONS = 128     # one thread each, and a browser opens about six for the page's figures
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")   # log sanitising arrived in 3.12; this box runs 3.10

# A flagged answer is the only thing a teacher writes to this box, and the box has no
# accounts, so the file holds the question and the answer and nothing about who sent it.
# Both caps exist because the endpoint is unauthenticated on a LAN: without them a loop
# fills a school box's remaining disk, which is the one failure that takes the index with it.
FLAG_NOTE_MAX = 500
FLAGS_MAX_BYTES = 4 * 1024 * 1024


def _web(name: str) -> str:
    """A page off disk. The teacher page and the admin page used to be 629 lines of
    HTML, CSS and JavaScript inside Python string literals -- half this file -- where no
    editor highlighted them, no linter read them and no test could open them. They are
    read once at import, as the constants were, so serving costs no disk."""
    return (Path(__file__).parent / "web" / name).read_text(encoding="utf-8")


PAGE = _web("teacher.html")

# The admin page holds no data of its own: it is a login form until `/admin/report`
# answers, and the report is fetched rather than rendered into the HTML, so an
# unauthenticated GET of this page discloses nothing but its own shape. The CSRF token
# lives in a variable and not in `localStorage` on purpose — it should die with the tab,
# and a token in storage outlives the session it belongs to.
ADMIN_PAGE = _web("admin.html")


class Engine:
    """The loaded index, embedder and LLM, shared by every request."""

    def __init__(self, tenant: Tenant, settings: dict):
        self.tenant, self.settings = tenant, settings
        self.index = Index.load(tenant.dir("index"))
        self.embedder = get_embedder(settings)
        self.llm = get_llm(settings)
        # bge-m3 on one GPU and the BM25 loop are not worth running concurrently; the LLM
        # call is left outside the lock so Ollama can queue two questions itself
        self.retrieval_lock = threading.Lock()
        self.classes = sorted({m["class"] for m in self.index.meta})
        self.subjects = sorted({m["subject"] for m in self.index.meta})

    def ask(self, question: str, filters: dict, medium: str | None,
            task: str | None = None) -> dict:
        with self.retrieval_lock:
            hits = retrieve(question, self.index, self.embedder, self.settings,
                            filters, medium, self.llm)
        return answer_with_figures(question, hits, self.llm, self.settings,
                                   self.tenant.dir("figures"), self.tenant.dir("sources"),
                                   task)

    def board_questions(self, question: str, filters: dict, medium: str | None) -> dict:
        """The "Board questions" button, through `rag paper`'s generator rather than the
        answer path. Three generator calls, so it is slower than a question."""
        with self.retrieval_lock:
            hits = retrieve(question, self.index, self.embedder, self.settings,
                            filters, medium, self.llm)
        return {"questions": board_questions(hits, self.llm, self.settings), "hits": hits}

    def chapters(self, cls: int | None, subject: str | None, medium: str | None) -> list[dict]:
        """The chapters a teacher can pick from once they have said which lesson they are
        on. Read off the index, so a chapter that was never ingested is never offered."""
        seen = {}
        for m in self.index.meta:
            if ((cls is None or m.get("class") == cls)
                    and (subject is None or m.get("subject") == subject)
                    and (medium is None or m.get("medium") == medium)):
                seen.setdefault((m.get("book_code"), m.get("chapter")),
                                {"book_code": m.get("book_code"), "chapter": m.get("chapter")})
        return sorted(seen.values(), key=lambda c: (c["book_code"] or "", c["chapter"] or 0))


def _filename(spec: dict) -> str:
    """A download name from the worksheet's own title, so a teacher who makes three in a
    morning can tell them apart in the Downloads folder."""
    title = _CONTROL.sub(" ", str(spec.get("title") or "")).strip()
    name = re.sub(r"\s+", " ", re.sub(r"[\\/:*?\"<>|]+", " ", title)).strip()[:60]
    return name or "worksheet"


def _figure_counts(figures: Path) -> dict:
    """Chapters indexed and figures in them. The figure count is the lines of 1,250 small
    files rather than the file count — 107 ms measured on the dev tenant, which is worth
    paying on an admin page nobody loads in a loop, because "1250" is the number of
    chapters and would read as a broken figure index."""
    chapters = figures_total = 0
    try:
        for path in figures.glob("**/*.figures.jsonl"):
            chapters += 1
            with open(path, encoding="utf-8") as f:
                figures_total += sum(1 for line in f if line.strip())
    except OSError:
        pass
    return {"figure_chapters": chapters, "figures": figures_total}


def _source_payload(hit: dict) -> dict:
    """A citation the page can act on, not just print: the doc id and printed pages are
    what turn "Ch. 10, pp. 1-2" into a button that opens the page in the book."""
    return {"label": citation_label(hit), "doc_id": hit["chunk_id"].split("#")[0],
            "pages": hit.get("pages", []), "class": hit.get("class"),
            "subject": hit.get("subject"), "medium": hit.get("medium"),
            "chapter": hit.get("chapter"), "book_code": hit.get("book_code")}


def _figure_payload(fig: dict) -> dict:
    h = fig["hit"]
    return {"number": fig["number"], "caption": fig["caption"], "page": fig["page"],
            "doc_id": fig["doc_id"],
            "where": f"Class {h['class']} {str(h['subject']).title()}, "
                     f"Ch. {h['chapter']}, p. {fig['page']}"}


class Handler(BaseHTTPRequestHandler):
    server_version = "ncert-rag"
    protocol_version = "HTTP/1.1"
    timeout = IDLE_TIMEOUT          # StreamRequestHandler leaves this None

    def __init__(self, engine: Engine, *a, admin: Admin | None = None,
                 origins: tuple[str, ...] = (), **kw):
        self.engine = engine
        # None means the admin surface is not mounted at all: `rag serve` without --admin
        # leaves every /admin path a 404, which is the state the box ships in.
        self.admin = admin
        self.origins = set(origins)
        super().__init__(*a, **kw)

    def log_message(self, fmt, *args):      # one line a request, not three
        # the request line reaches here verbatim, so a client could otherwise write its own
        # log lines with a newline in a URL
        print(f"  {self.address_string()} {_CONTROL.sub('?', fmt % args)}", flush=True)

    def _send(self, code: int, body: bytes, ctype: str, *,
              cookie: str | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # Read off the request path rather than passed in by each admin handler, so a new
        # admin route cannot be added without it: a cached report is a disclosed report.
        if self.path.startswith("/admin"):
            self.send_header("Cache-Control", "no-store")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        if self.close_connection:       # HTTP/1.1 keeps the socket open unless we say otherwise
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict, *, cookie: str | None = None) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8", cookie=cookie)

    def _refuse(self, code: int, message: str) -> None:
        """Answer without having read the body, so the connection cannot be reused:
        the bytes still in the socket would be read as the next request."""
        self.close_connection = True
        self._json(code, {"error": message})

    def _body(self) -> bytes | None:
        """The POST body, or None once the request has been answered."""
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self._refuse(501, "chunked request bodies are not supported")
            return None
        try:
            length = int(self.headers.get("Content-Length"))
            if length < 0:
                raise ValueError(length)
        except (TypeError, ValueError):
            self._refuse(411, "Content-Length is required")
            return None
        if length > MAX_BODY:
            self._refuse(413, f"the body may be at most {MAX_BODY} bytes")
            return None
        body = self.rfile.read(length)
        if len(body) < length:          # the client went away mid-body
            self.close_connection = True
            return None
        return body

    # --- the admin surface -------------------------------------------------------------
    # Mounted only when `rag serve --admin` says so, and nothing here is reachable until
    # the box's one secret has been through scrypt. The spec is
    # reports/Offline school server auth design.md; `admin.py` holds the parts that are
    # not HTTP.

    COOKIE = "id"

    def _cookie_token(self) -> str | None:
        """The session token out of the Cookie header. `http.cookies` is avoided here: it
        is lenient about malformed input in ways that have been CVEs, and one name read
        with a split is the whole requirement."""
        for crumb in (self.headers.get("Cookie") or "").split(";"):
            name, _, value = crumb.strip().partition("=")
            if name == self.COOKIE and value:
                return value[:200]
        return None

    def _cookie(self, token: str | None) -> str:
        """`Secure` is deliberately absent: a browser will not send a Secure cookie back
        over plain HTTP, and plain HTTP on a LAN address is the documented deployment. The
        `__Host-` prefix is invalid without it for the same reason. `Path=/admin` keeps the
        cookie off every teacher-facing request."""
        if token is None:
            return f"{self.COOKIE}=; Path=/admin; HttpOnly; SameSite=Strict; Max-Age=0"
        return f"{self.COOKIE}={token}; Path=/admin; HttpOnly; SameSite=Strict"

    def _admin_session(self):
        """The live session, or None after clearing a cookie that names a dead one."""
        token = self._cookie_token()
        session = self.admin.session(token)
        if session is None and token:
            self.log_message("admin: unknown or expired session token presented")
        return session

    def _admin_get(self, path: str) -> None:
        if path == "/admin":
            return self._send(200, ADMIN_PAGE.encode(), "text/html; charset=utf-8")
        if path != "/admin/report":
            return self._json(404, {"error": "not found"})
        session = self._admin_session()
        if session is None:
            return self._json(401, {"error": "sign in"}, cookie=self._cookie(None))
        logs, figures = self.engine.tenant.dir("logs"), self.engine.tenant.dir("figures")
        index_dir = self.engine.tenant.dir("index")
        kib = lambda p: int(p.stat().st_size / 1024) if p.exists() else 0
        built = None
        for name in ("index.npy", "meta.jsonl", "bm25.json"):
            if (index_dir / name).exists():
                built = datetime.fromtimestamp((index_dir / name).stat().st_mtime,
                                               timezone.utc).isoformat(timespec="seconds")
                break
        return self._json(200, {
            "csrf": session.csrf,
            "report": coverage.report(logs),
            "box": {"tenant": self.engine.tenant.name,
                    "chunks": len(self.engine.index.meta),
                    "index_built": built,
                    **_figure_counts(figures),
                    "abstentions_kib": kib(logs / coverage.ABSTENTIONS),
                    "abstentions_max_kib": coverage.ABSTENTIONS_MAX_BYTES // 1024,
                    "flags_kib": kib(logs / coverage.FLAGGED),
                    "flags_max_kib": FLAGS_MAX_BYTES // 1024,
                    "sessions": self.admin.count()}})

    def _admin_post(self, path: str) -> None:
        # The body is read first, on every path and before every check, because a refusal
        # that leaves bytes in the socket is worse than the request it refused: this
        # connection is keep-alive, so those bytes are read as the next request line.
        raw = self._body()
        if raw is None:
            return
        if path == "/admin/login":
            try:
                secret = json.loads(raw or b"{}").get("secret") or ""
            except (json.JSONDecodeError, AttributeError):
                return self._json(400, {"error": "body must be JSON"})
            out = self.admin.login(secret if isinstance(secret, str) else "")
            if out["delay"]:        # the ladder, waited outside every lock
                time.sleep(out["delay"])
            if not out["ok"]:
                return self._json(403, {"error": out["error"]})
            return self._json(200, {"csrf": out["csrf"]}, cookie=self._cookie(out["token"]))

        # Everything past here mutates or ends something, so it needs the session, the
        # Origin and the per-session header, and it must never be a GET.
        session = self._admin_session()
        if session is None:
            return self._json(401, {"error": "sign in"}, cookie=self._cookie(None))
        if not origin_ok(self.headers.get("Origin"), self.origins):
            self.admin.audit("origin-refused", session=self.admin.handle(session.token))
            return self._json(403, {"error": "this request did not come from this box"})
        if not self.admin.check_csrf(session, self.headers.get("X-CSRF-Token")):
            self.admin.audit("csrf-refused", session=self.admin.handle(session.token))
            return self._json(403, {"error": "missing or wrong CSRF token"})

        if path == "/admin/logout":
            self.admin.logout(session.token)
            return self._json(200, {"status": "signed out"}, cookie=self._cookie(None))
        if path == "/admin/reports/clear":
            return self._admin_clear(session)
        return self._json(404, {"error": "not found"})

    def _admin_clear(self, session) -> None:
        """Archive the two logs into `outputs/` and truncate them. This is the one
        mutating action the surface exposes, and it exists because the flag endpoint
        already refuses writes with "a teacher should export and clear it" once the log is
        full — a message with nothing behind it until now. Nothing is deleted: the archive
        is written first and the live file is only then emptied."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        logs, out_dir = self.engine.tenant.dir("logs"), self.engine.tenant.dir("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        archived = []
        try:
            for name in (coverage.FLAGGED, coverage.ABSTENTIONS):
                src = logs / name
                if not src.exists() or src.stat().st_size == 0:
                    continue
                dest = out_dir / f"{src.stem}-{stamp}{src.suffix}"
                dest.write_bytes(src.read_bytes())
                src.write_text("", encoding="utf-8")
                archived.append(dest.name)
        except OSError as e:
            self.admin.audit("reports-clear-failed", error=type(e).__name__)
            return self._json(500, {"error": f"could not archive: {type(e).__name__}"})
        self.admin.audit("reports-cleared", files=archived,
                         session=self.admin.handle(session.token))
        return self._json(200, {"status": "archived", "archived": archived})

    def do_GET(self):
        url = urlparse(self.path)
        if url.path.startswith("/admin"):
            if self.admin is None:
                return self._json(404, {"error": "not found"})
            return self._admin_get(url.path)
        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if url.path == "/health":
            m = self.engine.index.meta
            return self._json(200, {"status": "ok", "tenant": self.engine.tenant.name,
                                    "chunks": len(m), "classes": self.engine.classes,
                                    "subjects": self.engine.subjects})
        if url.path == "/figure":
            return self._figure(parse_qs(url.query))
        if url.path == "/page":
            return self._page(parse_qs(url.query))
        if url.path == "/chapters":
            return self._chapters(parse_qs(url.query))
        return self._json(404, {"error": "not found"})

    def _chapters(self, q: dict) -> None:
        one = lambda k: (q.get(k) or [""])[0] or None
        cls = one("class")
        try:
            cls = int(cls) if cls else None
        except ValueError:
            return self._json(400, {"error": "class must be a number"})
        return self._json(200, {"chapters": self.engine.chapters(cls, one("subject"),
                                                                 one("medium"))})

    def _page(self, q: dict) -> None:
        """One whole printed page as PNG, so a citation can be checked against the book."""
        doc_id, raw = (q.get("doc") or [""])[0], (q.get("page") or [""])[0]
        try:
            parse_source_path(f"{doc_id}.pdf")      # rejects traversal and anything odd
        except ValueError:
            return self._json(400, {"error": "bad doc id"})
        try:
            printed = int(raw)
        except ValueError:
            return self._json(400, {"error": "page must be a number"})
        pdf_page = pdf_page_for(self.engine.tenant.dir("extracted"), doc_id, printed)
        if pdf_page is None:
            return self._json(404, {"error": f"this chapter does not print page {printed}"})
        try:
            png = render_page(self.engine.tenant.dir("sources") / f"{doc_id}.pdf", pdf_page)
        except Exception as e:
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(200, png, "image/png")

    def _figure(self, q: dict) -> None:
        doc_id, number = (q.get("doc") or [""])[0], (q.get("number") or [""])[0]
        try:        # the client names the chapter, so hold it to the naming convention
            parse_source_path(f"{doc_id}.pdf")   # rejects traversal and anything else odd
        except ValueError:
            return self._json(400, {"error": "bad doc id"})
        figs = [f for f in load_figures(self.engine.tenant.dir("figures"), doc_id)
                if f["number"] == number]
        if not figs:
            return self._json(404, {"error": "no such figure"})
        pdf = self.engine.tenant.dir("sources") / f"{doc_id}.pdf"
        try:
            png = render_figure(pdf, figs[0])
        except Exception as e:
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(200, png, "image/png")

    def _crop(self, doc_id, number) -> bytes | None:
        """One figure as PNG for the worksheet builder. A figure that cannot be rendered
        costs the worksheet a picture, never the whole PDF, so this returns None instead
        of raising — but it refuses a doc id that is not a chapter of this tenant."""
        try:
            parse_source_path(f"{doc_id}.pdf")
        except (ValueError, TypeError):
            return None
        figs = [f for f in load_figures(self.engine.tenant.dir("figures"), str(doc_id))
                if f["number"] == number]
        if not figs:
            return None
        try:
            return render_figure(self.engine.tenant.dir("sources") / f"{doc_id}.pdf", figs[0])
        except Exception as e:
            self.log_message("figure %s %s could not be cropped: %s", doc_id, number, e)
            return None

    def _worksheet(self, body: dict) -> None:
        try:
            pdf = build_worksheet(body, self._crop, self.engine.settings)
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except RuntimeError as e:               # no Devanagari font on this box
            return self._json(501, {"error": str(e)})
        self.send_response(200)
        self.send_header("Content-Type", "application/pdf")
        self.send_header("Content-Length", str(len(pdf)))
        # a name the teacher can find again in Downloads, ASCII only: the header is latin-1
        self.send_header("Content-Disposition",
                         'attachment; filename="worksheet.pdf"; '
                         "filename*=UTF-8''" + quote(f"{_filename(body)}.pdf"))
        self.end_headers()
        self.wfile.write(pdf)

    def _flag(self, body: dict) -> None:
        """A teacher's report that an answer is wrong. It is the one thing written to this
        box, so it is capped at both ends and carries nothing about who sent it."""
        question = _CONTROL.sub(" ", str(body.get("question") or "")).strip()
        if not question:
            return self._json(400, {"error": "question is required"})
        path = self.engine.tenant.dir("logs") / "flagged.jsonl"
        if path.exists() and path.stat().st_size >= FLAGS_MAX_BYTES:
            return self._json(507, {"error": "the flag log is full; a teacher should export "
                                             "and clear it"})
        record = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": question[:2000],
            "answer": str(body.get("answer") or "")[:4000],
            "citations": [str(c)[:300] for c in (body.get("citations") or [])[:10]],
            "task": body.get("task") if body.get("task") in TASK_RULES else None,
            "note": _CONTROL.sub(" ", str(body.get("note") or "")).strip()[:FLAG_NOTE_MAX],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._json(200, {"status": "recorded"})

    def _board(self, question: str, filters: dict, medium: str | None, t0: float) -> None:
        """Exam questions on a topic. The payload is a question list, not an answer: each
        one carries its own marks and its own citation, because a teacher puts them on a
        paper one at a time."""
        out = self.engine.board_questions(question, filters, medium)
        items = [{"question": str(q.get("question") or ""),
                  "answer": str(q.get("answer") or ""),
                  "marks": q.get("marks"),
                  "type": q.get("type"),
                  "options": [str(o) for o in (q.get("options") or [])] or None,
                  "citations": [str(c) for c in (q.get("citations") or [])]}
                 for q in out["questions"]]
        cited = {c for q in items for c in q["citations"]}
        self._json(200, {
            "answer": "", "questions": items, "task": "questions",
            "citations": sorted(cited),
            "sources": [_source_payload(h) for h in out["hits"]
                        if citation_label(h) in cited],
            "guarded": False, "quoted": False, "read_figures": [], "figures": [],
            "took_ms": int((time.time() - t0) * 1000)})

    def do_POST(self):
        path = urlparse(self.path).path
        if path.startswith("/admin"):
            if self.admin is None:
                return self._refuse(404, "not found")
            try:
                return self._admin_post(path)
            except Exception as e:      # a failed admin call must not kill the server
                self.admin.audit("error", where=path, error=type(e).__name__)
                return self._json(500, {"error": f"{type(e).__name__}"})
        if path not in ("/ask", "/worksheet.pdf", "/flag"):
            return self._refuse(404, "not found")
        raw = self._body()
        if raw is None:
            return
        try:
            body = json.loads(raw or b"{}")
            if path == "/worksheet.pdf":
                return self._worksheet(body)
            if path == "/flag":
                return self._flag(body)
            question = (body.get("question") or "").strip()
            if not question:
                return self._json(400, {"error": "question is required"})
            filters = {k: body.get(k) for k in ("class", "subject", "medium")}
            if body.get("chapters"):
                filters["chapter"] = body["chapters"]
            task = body.get("task") if body.get("task") in TASK_RULES else None
            t0 = time.time()
            if task == "questions":
                return self._board(question, filters, body.get("medium"), t0)
            out = self.engine.ask(question, filters, body.get("medium"), task)
            if not out["citations"]:
                # An answer that cites nothing is the raw material of the "what the book
                # doesn't cover" report. Recorded with the lesson and without anything
                # about who asked, which is what keeps this box out of DPDP scope.
                coverage.log_abstention(self.engine.tenant.dir("logs"), question, filters,
                                        body.get("medium"), task)
            self._json(200, {"answer": out["answer"], "citations": out["citations"],
                             "sources": [_source_payload(h) for h in
                                         cited_passages(out["hits"], out["citations"])],
                             "guarded": out["guarded"], "quoted": out["quoted"],
                             "task": task, "read_figures": out["read_figures"],
                             "figures": [_figure_payload(f) for f in out["figures"]],
                             "took_ms": int((time.time() - t0) * 1000)})
        except json.JSONDecodeError:
            self._json(400, {"error": "body must be JSON"})
        except Exception as e:                  # one bad question must not kill the server
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


class Server(ThreadingHTTPServer):
    """A ceiling on live connections. `timeout` bounds how long each silent one lasts, but
    without a ceiling a client that opens sockets and says nothing still gets a thread each."""

    daemon_threads = True
    request_queue_size = 64
    max_connections = MAX_CONNECTIONS

    def __init__(self, *a, **kw):
        self._slots = threading.BoundedSemaphore(self.max_connections)
        super().__init__(*a, **kw)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\n"
                                b"Content-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except Exception:               # the thread never started, so nothing will release
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def serve(tenant: Tenant, settings: dict, host: str = "127.0.0.1", port: int = 8000,
          log=print, admin: bool = False, origins: tuple[str, ...] = ()) -> None:
    gate = None
    if admin:
        gate = Admin(tenant, log=lambda line: log(f"  {line}"))
        if not gate.configured():
            # Refusing to start is the only safe answer: mounting the surface with no
            # secret would leave a path whose only defence is that every login fails.
            raise SystemExit(f"tenant {tenant.name} has no admin secret yet - run "
                             f"`rag admin-secret --tenant {tenant.name}` first, "
                             f"or start without --admin")
        if not origins:
            # Without an allowlist the Origin check cannot refuse anything, so the CSRF
            # header is carrying the whole defence. Said out loud rather than assumed.
            log("  --admin without --origin: cross-origin POSTs are refused by the CSRF "
                "header and SameSite alone")
    log(f"  loading the index and models for tenant {tenant.name}...")
    engine = Engine(tenant, settings)
    httpd = Server((host, port), partial(Handler, engine, admin=gate, origins=origins))
    log(f"  {len(engine.index.meta)} chunks ready - http://{host}:{httpd.server_port}")
    if gate is not None:
        log(f"  admin surface mounted at http://{host}:{httpd.server_port}/admin")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("  stopped")
    finally:
        httpd.server_close()
