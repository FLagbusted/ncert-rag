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
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from .config import Tenant
from .embed import get_embedder
from .figures import load_figures, render_figure
from .index import Index
from .llm import get_llm
from .paths import parse_source_path
from .query import answer_with_figures, retrieve
from .worksheet import build as build_worksheet

MAX_BODY = 64 * 1024      # a question is a few hundred bytes; this leaves room for a hundred
IDLE_TIMEOUT = 15         # seconds a connection may sit silent before its thread is taken back
MAX_CONNECTIONS = 128     # one thread each, and a browser opens about six for the page's figures
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")   # log sanitising arrived in 3.12; this box runs 3.10

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NCERT answers</title>
<style>
 :root { color-scheme: light dark; --fg:#111; --bg:#fff; --mut:#666; --line:#ddd; --accent:#1a4f8a }
 @media (prefers-color-scheme: dark) {
   :root { --fg:#e8e8e8; --bg:#161718; --mut:#9a9a9a; --line:#333; --accent:#8ab4f8 } }
 * { box-sizing: border-box }
 body { margin:0 auto; padding:24px 16px; max-width:52rem; background:var(--bg); color:var(--fg);
        font:16px/1.55 system-ui, sans-serif }
 h1 { font-size:1.15rem; margin:0 0 1rem; font-weight:600 }
 form { display:grid; gap:8px; grid-template-columns:repeat(auto-fit,minmax(7rem,1fr)) }
 textarea { grid-column:1/-1; min-height:4.5rem; font:inherit; padding:8px;
            border:1px solid var(--line); border-radius:6px; background:var(--bg); color:var(--fg) }
 select, button { font:inherit; padding:7px; border:1px solid var(--line); border-radius:6px;
                  background:var(--bg); color:var(--fg) }
 button { grid-column:1/-1; background:var(--accent); color:#fff; border:0; font-weight:600;
          cursor:pointer; padding:10px }
 button[disabled] { opacity:.6; cursor:progress }
 #out { margin-top:20px; white-space:pre-wrap }
 .cite { color:var(--mut); font-size:.85rem; margin-top:10px }
 .cite div { margin:2px 0 }
 figure { margin:16px 0 0; border-top:1px solid var(--line); padding-top:12px }
 figure img { max-width:100%; border:1px solid var(--line); border-radius:4px; background:#fff }
 figcaption { color:var(--mut); font-size:.85rem; margin-top:4px }
 .took { color:var(--mut); font-size:.78rem; margin-top:14px }
 .bar { display:flex; justify-content:space-between; align-items:baseline; gap:12px }
 .plain { background:none; color:var(--accent); border:1px solid var(--line); font-weight:600;
          padding:7px 12px; grid-column:auto; width:auto; cursor:pointer; border-radius:6px }
 .plain:hover { border-color:var(--accent) }
 #add { margin-top:14px }
 #ws[hidden] { display:none }
 #ws { margin-top:22px; border-top:2px solid var(--line); padding-top:14px }
 #ws h2 { font-size:1rem; margin:0 0 10px }
 #ws .opts { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:12px }
 #ws input[type=text] { flex:1 1 14rem; font:inherit; padding:7px; border-radius:6px;
                        border:1px solid var(--line); background:var(--bg); color:var(--fg) }
 #ws label { color:var(--mut); font-size:.85rem; display:flex; gap:5px; align-items:center }
 .item { border:1px solid var(--line); border-radius:6px; padding:10px; margin-bottom:10px }
 .item textarea { width:100%; min-height:3rem; font:inherit; padding:6px; border-radius:4px;
                  border:1px solid var(--line); background:var(--bg); color:var(--fg) }
 .item .row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-top:6px }
 .item .row button { padding:4px 9px; font-size:.85rem; background:none; color:var(--fg);
                     border:1px solid var(--line); border-radius:4px; cursor:pointer }
 .chip { font-size:.78rem; color:var(--mut); border:1px solid var(--line); border-radius:999px;
         padding:3px 9px }
 .ans { color:var(--mut); font-size:.85rem; margin-top:6px; white-space:pre-wrap }
</style>
<div class="bar">
  <h1>NCERT answers <span style="font-weight:400;color:var(--mut)">— cited to book, chapter and page</span></h1>
  <button type="button" class="plain" id="toggle">Worksheet (0)</button>
</div>
<form id="f">
  <textarea id="q" placeholder="Ask a question, or: Draw a labelled diagram of the human eye" required></textarea>
  <select id="cls"><option value="">Any class</option></select>
  <select id="subject"><option value="">Any subject</option></select>
  <select id="medium"><option value="">Any medium</option>
    <option>english</option><option>hindi</option><option>sanskrit</option></select>
  <button id="go">Ask</button>
</form>
<div id="out"></div>
<section id="ws" hidden>
  <h2>Worksheet</h2>
  <div class="opts">
    <input type="text" id="title" placeholder="Worksheet title — e.g. Class 10 Science: Light">
    <label>writing lines <select id="lines">
      <option>0</option><option>2</option><option selected>4</option>
      <option>6</option><option>8</option></select></label>
    <label><input type="checkbox" id="key" checked> answer key</label>
  </div>
  <div id="items"></div>
  <div class="opts">
    <button type="button" class="plain" id="pdf">Download PDF</button>
    <button type="button" class="plain" id="clear">Remove all</button>
    <span class="chip" id="wsnote">questions print first; the key starts on its own page</span>
  </div>
</section>
<script>
const $ = id => document.getElementById(id);
fetch("health").then(r => r.json()).then(h => {
  for (const c of h.classes) $("cls").add(new Option("Class " + c, c));
  for (const s of h.subjects) $("subject").add(new Option(s, s));
});
$("f").onsubmit = async e => {
  e.preventDefault();
  $("go").disabled = true; $("go").textContent = "Reading the books…"; $("out").textContent = "";
  try {
    const body = { question: $("q").value, medium: $("medium").value || null,
                   subject: $("subject").value || null,
                   class: $("cls").value ? Number($("cls").value) : null };
    const r = await fetch("ask", { method: "POST", body: JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    const out = $("out");
    out.textContent = d.answer;
    if (d.citations.length) {
      const c = document.createElement("div"); c.className = "cite";
      for (const line of d.citations) c.insertAdjacentHTML("beforeend",
        "<div>" + line.replace(/[&<>]/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[m])) + "</div>");
      out.append(c);
    }
    for (const f of d.figures) {
      const fig = document.createElement("figure");
      const img = document.createElement("img");
      img.loading = "lazy"; img.alt = f.caption;
      img.src = "figure?doc=" + encodeURIComponent(f.doc_id) + "&number=" + encodeURIComponent(f.number);
      const cap = document.createElement("figcaption");
      cap.textContent = "Fig. " + f.number + " " + f.caption + " — " + f.where;
      fig.append(img, cap); out.append(fig);
    }
    const t = document.createElement("div"); t.className = "took";
    t.textContent = (d.read_figures && d.read_figures.length
                     ? "Read from " + d.read_figures.join(", ") + " \u2014 " : "") + d.took_ms + " ms";
    out.append(t);
    const add = document.createElement("button");
    add.type = "button"; add.className = "plain"; add.id = "add";
    add.textContent = "Add to worksheet";
    add.onclick = () => {
      sheet.push({ question: body.question.trim(), answer: d.answer, citations: d.citations,
                   figures: d.figures.map(f => ({ doc_id: f.doc_id, number: f.number,
                                                  caption: f.caption })) });
      save(); draw(); $("ws").hidden = false;
      add.textContent = "Added \u2713"; add.disabled = true;
    };
    out.append(add);
  } catch (err) {
    $("out").textContent = "Error: " + err.message;
  } finally {
    $("go").disabled = false; $("go").textContent = "Ask";
  }
};

/* The worksheet lives in this browser and never on the server: it is the teacher's
   working copy, and keeping it here is what lets the server hold nothing personal. */
const KEY = "ncert-worksheet";
let sheet = [];
try { sheet = JSON.parse(localStorage.getItem(KEY) || "[]"); } catch (e) { sheet = []; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(sheet)); } catch (e) {} };

function draw() {
  $("toggle").textContent = "Worksheet (" + sheet.length + ")";
  const list = $("items"); list.textContent = "";
  sheet.forEach((item, i) => {
    const el = document.createElement("div"); el.className = "item";
    const q = document.createElement("textarea");
    q.value = item.question;                       // the teacher rewrites it before printing
    q.oninput = () => { item.question = q.value; save(); };
    const row = document.createElement("div"); row.className = "row";
    const button = (label, fn) => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = label; b.onclick = fn; return b;
    };
    const move = d => { sheet.splice(i + d, 0, sheet.splice(i, 1)[0]); save(); draw(); };
    row.append(button("↑", () => i && move(-1)),
               button("↓", () => i < sheet.length - 1 && move(1)),
               button("Remove", () => { sheet.splice(i, 1); save(); draw(); }));
    (item.figures || []).forEach((f, j) => {
      row.append(button("Fig. " + f.number + " ×",
                        () => { item.figures.splice(j, 1); save(); draw(); }));
    });
    el.append(q, row);
    if (item.answer) {
      const a = document.createElement("div"); a.className = "ans";
      a.textContent = item.answer;
      el.append(a);
    }
    list.append(el);
  });
  $("pdf").disabled = !sheet.length;
}

$("toggle").onclick = () => { $("ws").hidden = !$("ws").hidden; };
$("clear").onclick = () => { sheet = []; save(); draw(); };
$("pdf").onclick = async () => {
  const b = $("pdf");
  b.disabled = true; b.textContent = "Building…";
  try {
    const spec = { title: $("title").value.trim() || "Worksheet",
                   subtitle: new Date().toLocaleDateString(),
                   lines: Number($("lines").value), answer_key: $("key").checked,
                   items: sheet };
    const r = await fetch("worksheet.pdf", { method: "POST", body: JSON.stringify(spec) });
    if (!r.ok) throw new Error((await r.json()).error || r.statusText);
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement("a");
    a.href = url; a.download = (spec.title || "worksheet") + ".pdf";
    a.click(); URL.revokeObjectURL(url);
    $("wsnote").textContent = "Downloaded — check it before copying";
  } catch (err) {
    $("wsnote").textContent = "Could not build the PDF: " + err.message;
  } finally {
    b.disabled = false; b.textContent = "Download PDF";
  }
};
draw();
if (sheet.length) $("ws").hidden = false;
</script>
"""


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

    def ask(self, question: str, filters: dict, medium: str | None) -> dict:
        with self.retrieval_lock:
            hits = retrieve(question, self.index, self.embedder, self.settings,
                            filters, medium, self.llm)
        return answer_with_figures(question, hits, self.llm, self.settings,
                                   self.tenant.dir("figures"), self.tenant.dir("sources"))


def _filename(spec: dict) -> str:
    """A download name from the worksheet's own title, so a teacher who makes three in a
    morning can tell them apart in the Downloads folder."""
    title = _CONTROL.sub(" ", str(spec.get("title") or "")).strip()
    name = re.sub(r"\s+", " ", re.sub(r"[\\/:*?\"<>|]+", " ", title)).strip()[:60]
    return name or "worksheet"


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

    def __init__(self, engine: Engine, *a, **kw):
        self.engine = engine
        super().__init__(*a, **kw)

    def log_message(self, fmt, *args):      # one line a request, not three
        # the request line reaches here verbatim, so a client could otherwise write its own
        # log lines with a newline in a URL
        print(f"  {self.address_string()} {_CONTROL.sub('?', fmt % args)}", flush=True)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:       # HTTP/1.1 keeps the socket open unless we say otherwise
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8")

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

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        if url.path == "/health":
            m = self.engine.index.meta
            return self._json(200, {"status": "ok", "tenant": self.engine.tenant.name,
                                    "chunks": len(m), "classes": self.engine.classes,
                                    "subjects": self.engine.subjects})
        if url.path == "/figure":
            return self._figure(parse_qs(url.query))
        return self._json(404, {"error": "not found"})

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

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/ask", "/worksheet.pdf"):
            return self._refuse(404, "not found")
        raw = self._body()
        if raw is None:
            return
        try:
            body = json.loads(raw or b"{}")
            if path == "/worksheet.pdf":
                return self._worksheet(body)
            question = (body.get("question") or "").strip()
            if not question:
                return self._json(400, {"error": "question is required"})
            filters = {k: body.get(k) for k in ("class", "subject", "medium")}
            if body.get("chapters"):
                filters["chapter"] = body["chapters"]
            t0 = time.time()
            out = self.engine.ask(question, filters, body.get("medium"))
            self._json(200, {"answer": out["answer"], "citations": out["citations"],
                             "guarded": out["guarded"], "quoted": out["quoted"],
                             "read_figures": out["read_figures"],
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
          log=print) -> None:
    log(f"  loading the index and models for tenant {tenant.name}...")
    engine = Engine(tenant, settings)
    httpd = Server((host, port), partial(Handler, engine))
    log(f"  {len(engine.index.meta)} chunks ready - http://{host}:{httpd.server_port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("  stopped")
    finally:
        httpd.server_close()
