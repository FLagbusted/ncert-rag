"""One resident process behind a small JSON API, so the index and the models are loaded
once instead of per question: a cold `rag ask` spends ~9 s loading the index and ~15 s
loading the embedder before the model is even asked.

Standard library only — a school box needs nothing installed beyond the engine itself.
There is no authentication: it binds to localhost unless --host says otherwise, and it is
meant for a staffroom LAN, never the open internet.
"""
from __future__ import annotations

import json
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .config import Tenant
from .embed import get_embedder
from .figures import load_figures, render_figure
from .index import Index
from .llm import get_llm
from .paths import parse_source_path
from .query import answer_with_figures, retrieve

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
</style>
<h1>NCERT answers <span style="font-weight:400;color:var(--mut)">— cited to book, chapter and page</span></h1>
<form id="f">
  <textarea id="q" placeholder="Ask a question, or: Draw a labelled diagram of the human eye" required></textarea>
  <select id="cls"><option value="">Any class</option></select>
  <select id="subject"><option value="">Any subject</option></select>
  <select id="medium"><option value="">Any medium</option>
    <option>english</option><option>hindi</option><option>sanskrit</option></select>
  <button id="go">Ask</button>
</form>
<div id="out"></div>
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
  } catch (err) {
    $("out").textContent = "Error: " + err.message;
  } finally {
    $("go").disabled = false; $("go").textContent = "Ask";
  }
};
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


def _figure_payload(fig: dict) -> dict:
    h = fig["hit"]
    return {"number": fig["number"], "caption": fig["caption"], "page": fig["page"],
            "doc_id": fig["doc_id"],
            "where": f"Class {h['class']} {str(h['subject']).title()}, "
                     f"Ch. {h['chapter']}, p. {fig['page']}"}


class Handler(BaseHTTPRequestHandler):
    server_version = "ncert-rag"
    protocol_version = "HTTP/1.1"

    def __init__(self, engine: Engine, *a, **kw):
        self.engine = engine
        super().__init__(*a, **kw)

    def log_message(self, fmt, *args):      # one line a request, not three
        print(f"  {self.address_string()} {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8")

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

    def do_POST(self):
        if urlparse(self.path).path != "/ask":
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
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


def serve(tenant: Tenant, settings: dict, host: str = "127.0.0.1", port: int = 8000,
          log=print) -> None:
    log(f"  loading the index and models for tenant {tenant.name}...")
    engine = Engine(tenant, settings)
    httpd = ThreadingHTTPServer((host, port), partial(Handler, engine))
    log(f"  {len(engine.index.meta)} chunks ready - http://{host}:{httpd.server_port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("  stopped")
    finally:
        httpd.server_close()
