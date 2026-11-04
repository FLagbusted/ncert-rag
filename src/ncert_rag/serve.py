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
 /* The citation is the product: a teacher who cannot reach the page cannot use the answer
    in front of a class, so the sources sit above the text and carry the page buttons. */
 .src { border:1px solid var(--accent); border-left-width:4px; border-radius:6px;
        padding:10px 12px; margin-bottom:6px }
 .src .lbl { font-weight:600; font-size:.92rem }
 .src .row { display:flex; flex-wrap:wrap; gap:6px; margin-top:7px; align-items:center }
 .src button { font:inherit; font-size:.82rem; padding:3px 10px; cursor:pointer;
               border:1px solid var(--line); border-radius:999px; background:none;
               color:var(--accent); font-weight:600 }
 .src button:hover { border-color:var(--accent) }
 .src button[aria-pressed=true] { background:var(--accent); color:#fff; border-color:var(--accent) }
 /* The page is opened to be read, so it keeps its full size and scrolls inside its own
    box: left to grow, one page pushes the answer and the figures off the screen. */
 .pagebox { margin-top:10px; max-height:72vh; overflow:auto }
 .pagebox img { max-width:100%; border:1px solid var(--line); border-radius:4px; background:#fff }
 .verify { font-size:.85rem; color:var(--mut); margin:10px 0 16px; padding-left:10px;
           border-left:3px solid var(--line) }
 .qshead { font-size:.85rem; color:var(--mut); margin:4px 0 10px }
 .qcard { border:1px solid var(--line); border-radius:6px; padding:12px 14px; margin:0 0 12px }
 .qtop { font-size:.78rem; color:var(--mut); text-transform:uppercase;
         letter-spacing:.04em; margin-bottom:6px }
 .qbody { white-space:pre-wrap; margin-bottom:8px }
 .qopts { margin:0 0 8px; padding-left:1.6em; list-style-type:lower-alpha }
 .qopts li { margin:3px 0 }
 .qans { white-space:pre-wrap; margin:6px 0; font-size:.94rem }
 .qcite { color:var(--mut); font-size:.82rem; margin-top:6px }
 .qcard summary { cursor:pointer; font-size:.85rem; color:var(--accent) }
 .qcard button { width:auto; margin-top:10px; padding:5px 10px; font-size:.82rem }
 .tasks { grid-column:1/-1; display:flex; flex-wrap:wrap; gap:8px }
 .tasks button { flex:0 0 auto; width:auto; grid-column:auto; background:none;
                 color:var(--accent); border:1px solid var(--line); font-weight:600;
                 padding:7px 12px; font-size:.88rem }
 .tasks button:hover { border-color:var(--accent) }
 .ctx { grid-column:1/-1; display:flex; flex-wrap:wrap; gap:8px; align-items:center }
 .ctx select { flex:1 1 7rem }
 .ctx .note { font-size:.78rem; color:var(--mut); flex:1 1 100% }
 .acts { display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; align-items:center }
 .acts button { width:auto; grid-column:auto }
 #flagnote { font:inherit; padding:7px; border:1px solid var(--line); border-radius:6px;
             background:var(--bg); color:var(--fg); flex:1 1 16rem }
 .said { font-size:.85rem; color:var(--mut) }
</style>
<div class="bar">
  <h1>NCERT answers <span style="font-weight:400;color:var(--mut)">— cited to book, chapter and page</span></h1>
  <button type="button" class="plain" id="toggle">Worksheet (0)</button>
</div>
<form id="f">
  <div class="ctx">
    <select id="cls"><option value="">Any class</option></select>
    <select id="subject"><option value="">Any subject</option></select>
    <select id="medium"><option value="">Any medium</option>
      <option>english</option><option>hindi</option><option>sanskrit</option></select>
    <select id="chapter"><option value="">Any chapter</option></select>
    <span class="note" id="ctxnote">The lesson is remembered on this device — set it once a period.</span>
  </div>
  <textarea id="q" placeholder="Ask a question, or: Draw a labelled diagram of the human eye" required></textarea>
  <button id="go">Ask</button>
  <div class="tasks">
    <button type="button" data-task="explain">Explain</button>
    <button type="button" data-task="simplify">Simplify</button>
    <button type="button" data-task="points">Key points</button>
    <button type="button" data-task="questions">Board questions</button>
  </div>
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

/* The lesson the teacher is on, kept on this device. Retyping the class and the subject
   for every question was ranked above every security concern as the thing that makes a
   teacher stop using a tool like this, and the server still learns nothing about them. */
const CTX = "ncert-context";
let ctx = {};
try { ctx = JSON.parse(localStorage.getItem(CTX) || "{}"); } catch (e) { ctx = {}; }
const saveCtx = () => { try { localStorage.setItem(CTX, JSON.stringify(ctx)); } catch (e) {} };

fetch("health").then(r => r.json()).then(h => {
  for (const c of h.classes) $("cls").add(new Option("Class " + c, c));
  for (const s of h.subjects) $("subject").add(new Option(s, s));
  for (const k of ["cls", "subject", "medium"]) if (ctx[k]) $(k).value = ctx[k];
  loadChapters();
});

for (const k of ["cls", "subject", "medium"]) {
  $(k).onchange = () => { ctx[k] = $(k).value; ctx.chapter = ""; saveCtx(); loadChapters(); };
}
$("chapter").onchange = () => { ctx.chapter = $("chapter").value; saveCtx(); };

/* Chapters come from the index, so one that was never ingested is never offered.
   Picking a class and then a subject starts two of these a moment apart, and both clear
   the list and then append to it: without the sequence number the slower reply wins and
   the teacher is offered the chapters of the lesson they just moved off. */
let chapterSeq = 0;
async function loadChapters() {
  const sel = $("chapter"), mine = ++chapterSeq;
  sel.textContent = ""; sel.add(new Option("Any chapter", ""));
  if (!$("cls").value || !$("subject").value) { sel.disabled = true; return; }
  sel.disabled = false;
  const p = new URLSearchParams({ class: $("cls").value, subject: $("subject").value });
  if ($("medium").value) p.set("medium", $("medium").value);
  try {
    const d = await (await fetch("chapters?" + p)).json();
    if (mine !== chapterSeq) return;      // a newer lesson was chosen while this was away
    for (const c of d.chapters || [])
      sel.add(new Option("Ch. " + c.chapter + " (" + c.book_code + ")", c.chapter));
    if (ctx.chapter) sel.value = ctx.chapter;
  } catch (e) { /* the lesson picker is a convenience; asking works without it */ }
}

/* Buttons that open a printed page of the book, and a box to put it in. Shared by the
   citation and by a figure: a crop answers "which diagram", and the page it was cut from
   answers "what does the book say about it", which is the question a teacher is really
   checking before standing in front of a class. */
function pageToggle(docId, pages, label) {
  const row = document.createElement("div"); row.className = "row";
  const shown = document.createElement("div"); shown.className = "pagebox";
  for (const p of pages || []) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = "See page " + p;
    b.setAttribute("aria-pressed", "false");
    b.onclick = () => {
      const was = b.getAttribute("aria-pressed") === "true";
      for (const other of row.querySelectorAll("button"))
        other.setAttribute("aria-pressed", "false");
      shown.textContent = "";
      if (was) return;                      // pressing it again puts the page away
      b.setAttribute("aria-pressed", "true");
      const img = document.createElement("img");
      img.loading = "lazy"; img.alt = "Page " + p + " of " + label;
      img.src = "page?doc=" + encodeURIComponent(docId) + "&page=" + encodeURIComponent(p);
      img.onerror = () => { shown.textContent = "That page could not be opened."; };
      shown.append(img);
    };
    row.append(b);
  }
  return { row, shown };
}

/* The citation, with the page behind it one press away. */
function sourceCard(s, out) {
  const box = document.createElement("div"); box.className = "src";
  const lbl = document.createElement("div"); lbl.className = "lbl"; lbl.textContent = s.label;
  const { row, shown } = pageToggle(s.doc_id, s.pages, s.label);
  box.append(lbl, row, shown); out.append(box);
}

let busy = false;
async function run(task) {
  if (busy) return;
  busy = true;
  $("go").disabled = true; $("go").textContent = "Reading the books…";
  $("out").textContent = "";
  try {
    const body = { question: $("q").value, medium: $("medium").value || null,
                   subject: $("subject").value || null,
                   class: $("cls").value ? Number($("cls").value) : null,
                   chapters: $("chapter").value ? [Number($("chapter").value)] : null,
                   task: task };
    const r = await fetch("ask", { method: "POST", body: JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    const out = $("out");

    /* Sources first, carrying the page buttons: an answer a teacher cannot check against
       the book is one they cannot stand behind in front of a class. */
    for (const s of d.sources || []) sourceCard(s, out);
    if (!(d.sources || []).length && d.citations.length) {
      const c = document.createElement("div"); c.className = "cite";
      for (const line of d.citations) {
        const one = document.createElement("div"); one.textContent = line; c.append(one);
      }
      out.append(c);
    }
    if (d.citations.length) {
      const v = document.createElement("div"); v.className = "verify";
      v.textContent = "Open the page and read it before you use this with a class — the "
                    + "answer is written by a model from these pages, not copied from them.";
      out.append(v);
    }

    /* Board questions arrive as a list, each with its own marks and citation, so they
       render as cards a teacher can read one at a time -- not as one wall of prose. */
    if (d.questions && d.questions.length) {
      const wrap = document.createElement("div"); wrap.className = "qs";
      const total = d.questions.reduce((n, q) => n + (q.marks || 0), 0);
      const head = document.createElement("div"); head.className = "qshead";
      head.textContent = d.questions.length + " questions, " + total + " marks";
      wrap.append(head);
      for (const q of d.questions) {
        const card = document.createElement("div"); card.className = "qcard";
        const top = document.createElement("div"); top.className = "qtop";
        top.textContent = (q.type || "") + " · " + (q.marks || 0)
                        + (q.marks === 1 ? " mark" : " marks");
        const body = document.createElement("div"); body.className = "qbody";
        body.textContent = q.question;
        card.append(top, body);
        if (q.options && q.options.length) {
          const ol = document.createElement("ol"); ol.className = "qopts";
          for (const o of q.options) {
            const li = document.createElement("li"); li.textContent = o; ol.append(li);
          }
          card.append(ol);
        }
        /* The model answer is the marking scheme; it is folded away so the question can be
           shown to a class without the answer on the same screen. */
        const det = document.createElement("details");
        const sum = document.createElement("summary"); sum.textContent = "Model answer";
        const ansd = document.createElement("div"); ansd.className = "qans";
        ansd.textContent = q.answer;
        det.append(sum, ansd);
        if (q.citations && q.citations.length) {
          const c = document.createElement("div"); c.className = "qcite";
          c.textContent = q.citations.join(" · ");
          det.append(c);
        }
        card.append(det);
        const one = document.createElement("button");
        one.type = "button"; one.className = "plain";
        one.textContent = "Add to worksheet";
        one.onclick = () => {
          put({ question: q.question, answer: q.answer,
                citations: q.citations || [], figures: [] });
          save(); draw(); $("ws").hidden = false;
          one.textContent = "Added \u2713"; one.disabled = true;
        };
        card.append(one);
        wrap.append(card);
      }
      out.append(wrap);
    } else {
      const ans = document.createElement("div"); ans.textContent = d.answer; out.append(ans);
    }

    for (const f of d.figures) {
      const fig = document.createElement("figure");
      const img = document.createElement("img");
      img.loading = "lazy"; img.alt = f.caption;
      img.src = "figure?doc=" + encodeURIComponent(f.doc_id) + "&number=" + encodeURIComponent(f.number);
      const cap = document.createElement("figcaption");
      cap.textContent = "Fig. " + f.number + " " + f.caption + " — " + f.where;
      fig.append(img, cap);
      /* the page the figure was cut from: a crop loses the paragraph beside it, which is
         where the book explains the thing the diagram shows */
      if (f.doc_id && f.page) {
        const { row, shown } = pageToggle(f.doc_id, [f.page], "Fig. " + f.number);
        fig.append(row, shown);
      }
      out.append(fig);
    }

    const acts = document.createElement("div"); acts.className = "acts";
    const add = document.createElement("button");
    add.type = "button"; add.className = "plain"; add.id = "add";
    const many = (d.questions || []).length;
    add.textContent = many ? "Add all " + many + " to worksheet" : "Add to worksheet";
    add.onclick = () => {
      if (many) {
        for (const q of d.questions) {
          put({ question: q.question, answer: q.answer,
                citations: q.citations || [], figures: [] });
        }
      } else {
        put({ question: body.question.trim(), answer: d.answer, citations: d.citations,
              figures: d.figures.map(f => ({ doc_id: f.doc_id, number: f.number,
                                             caption: f.caption })) });
      }
      save(); draw(); $("ws").hidden = false;
      add.textContent = "Added ✓"; add.disabled = true;
    };
    /* Flagging is the only thing a teacher writes to this box. The note is asked for in a
       field, not a browser prompt: a modal blocks the page on a shared machine. */
    const flag = document.createElement("button");
    flag.type = "button"; flag.className = "plain"; flag.textContent = "Flag as wrong";
    const note = document.createElement("input");
    note.id = "flagnote"; note.hidden = true;
    note.placeholder = "What is wrong with it? (optional)";
    const said = document.createElement("span"); said.className = "said";
    flag.onclick = async () => {
      if (note.hidden) {
        note.hidden = false; note.focus(); flag.textContent = "Send report"; return;
      }
      flag.disabled = true;
      try {
        const r2 = await fetch("flag", { method: "POST", body: JSON.stringify({
          question: body.question, answer: d.answer, citations: d.citations,
          task: body.task, note: note.value }) });
        const j = await r2.json();
        said.textContent = r2.ok ? "Reported — thank you."
                                 : "Could not report: " + (j.error || r2.statusText);
      } catch (err) {
        said.textContent = "Could not report: " + err.message;
      }
      note.value = ""; note.hidden = true;
      flag.textContent = "Flagged ✓";
    };
    acts.append(add, flag, note, said);
    out.append(acts);

    const t = document.createElement("div"); t.className = "took";
    t.textContent = (d.read_figures && d.read_figures.length
                     ? "Read from " + d.read_figures.join(", ") + " — " : "")
                  + (d.task ? d.task + " — " : "") + d.took_ms + " ms";
    out.append(t);
  } catch (err) {
    $("out").textContent = "Error: " + err.message;
  } finally {
    busy = false;
    $("go").disabled = false; $("go").textContent = "Ask";
  }
}

$("f").onsubmit = e => { e.preventDefault(); run(null); };
for (const b of document.querySelectorAll(".tasks button")) {
  b.onclick = () => { if ($("q").value.trim()) run(b.dataset.task); };
}

/* The worksheet lives in this browser and never on the server: it is the teacher's
   working copy, and keeping it here is what lets the server hold nothing personal. */
const KEY = "ncert-worksheet";
let sheet = [];
try { sheet = JSON.parse(localStorage.getItem(KEY) || "[]"); } catch (e) { sheet = []; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(sheet)); } catch (e) {} };
/* Adding one card and then "Add all" must not print the same question twice: the per-card
   button disables itself, but the bulk one cannot see that. */
const put = item => {
  const q = (item.question || "").trim();
  if (sheet.some(s => (s.question || "").trim() === q)) return false;
  sheet.push(item);
  return true;
};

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

# The admin page holds no data of its own: it is a login form until `/admin/report`
# answers, and the report is fetched rather than rendered into the HTML, so an
# unauthenticated GET of this page discloses nothing but its own shape. The CSRF token
# lives in a variable and not in `localStorage` on purpose — it should die with the tab,
# and a token in storage outlives the session it belongs to.
ADMIN_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NCERT answers - box admin</title>
<style>
 :root { color-scheme: light dark; --fg:#111; --bg:#fff; --mut:#666; --line:#ddd; --accent:#1a4f8a }
 @media (prefers-color-scheme: dark) {
   :root { --fg:#e8e8e8; --bg:#161718; --mut:#9a9a9a; --line:#333; --accent:#8ab4f8 } }
 * { box-sizing: border-box }
 body { margin:0 auto; padding:24px 16px; max-width:52rem; background:var(--bg); color:var(--fg);
        font:16px/1.55 system-ui, sans-serif }
 h1 { font-size:1.15rem; margin:0 0 .25rem; font-weight:600 }
 h2 { font-size:1rem; margin:1.75rem 0 .5rem; font-weight:600 }
 p.sub { color:var(--mut); margin:0 0 1.5rem; font-size:.9rem }
 label { display:block; font-size:.9rem; color:var(--mut); margin-bottom:.35rem }
 input { width:100%; font:inherit; padding:10px; min-height:44px; border:1px solid var(--line);
         border-radius:6px; background:var(--bg); color:var(--fg) }
 button { font:inherit; padding:10px 16px; min-height:44px; border:1px solid var(--accent);
          border-radius:6px; background:var(--accent); color:#fff; cursor:pointer }
 button.quiet { background:transparent; color:var(--accent) }
 button[disabled] { opacity:.55; cursor:default }
 table { border-collapse:collapse; width:100%; font-size:.95rem }
 th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line);
          vertical-align:top }
 th { color:var(--mut); font-weight:600; font-size:.85rem }
 td.n { text-align:right; width:4rem; font-variant-numeric:tabular-nums }
 /* A key/value table needs its key column pinned, or at 390 px the label takes the width
    and "2026-11-01 17:04" wraps onto three lines. */
 table.kv td:first-child { width:10.5rem }
 .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap }
 .note { color:var(--mut); font-size:.85rem }
 /* A reported answer is four fields, and four columns at 390 px puts one word on a line.
    It is a block instead, which reads the same on a phone and on a staffroom laptop. */
 .flag { border-bottom:1px solid var(--line); padding:8px 0 }
 .flag b { font-weight:600 }
 .flag .meta { color:var(--mut); font-size:.85rem; margin-top:2px }
 .warn { border:1px solid var(--line); border-left:3px solid var(--accent); padding:10px 12px;
         border-radius:4px; margin:1rem 0; font-size:.9rem }
 .err { color:#b00020 } @media (prefers-color-scheme: dark) { .err { color:#ff8a80 } }
</style>
<h1>Box admin</h1>
<p class="sub" id="who">One secret for this box, not one per person. Teachers never sign in.</p>

<section id="gate">
  <form id="login" autocomplete="off">
    <label for="secret">Admin secret for this box</label>
    <input id="secret" type="password" autocomplete="current-password" maxlength="128"
           spellcheck="false">
    <p class="row" style="margin-top:10px"><button id="go">Open admin</button>
      <span id="said" class="note"></span></p>
  </form>
  <p class="note">Lost it? There is no recovery by design. Run
    <code>rag admin-secret --tenant &lt;school&gt; --rotate</code> at the box.</p>
</section>

<section id="panel" hidden>
  <div class="warn" id="transport"></div>
  <h2>What the book doesn't cover</h2>
  <p class="note" id="totals"></p>
  <div id="topics"></div>
  <h2>Where the gaps are</h2>
  <div id="lessons"></div>
  <h2>Answers teachers reported wrong</h2>
  <div id="flags"></div>
  <h2>This box</h2>
  <div id="box"></div>
  <p class="row" style="margin-top:1.5rem">
    <button id="clear" class="quiet">Archive and clear the reports</button>
    <button id="out" class="quiet">Sign out</button>
    <span id="did" class="note"></span></p>
</section>

<script>
const $ = id => document.getElementById(id);
let csrf = null;

const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function table(head, rows, cls) {
  if (!rows.length) return '<p class="note">Nothing yet.</p>';
  return "<table" + (cls ? ' class="' + cls + '"' : "") + "><tr>"
    + head.map(h => "<th>" + esc(h) + "</th>").join("") + "</tr>" +
    rows.map(r => "<tr>" + r.map((c, i) =>
      '<td' + (i === r.length - 1 && typeof c === "number" ? ' class="n"' : "") + ">" +
      esc(c) + "</td>").join("") + "</tr>").join("") + "</table>";
}

// "2026-11-04T20:02:48+00:00" is correct and unreadable in a 390 px column.
const when = s => String(s || "").replace("T", " ").replace(/(\\+00:00|Z)$/, "").slice(0, 16);
const kib = n => n >= 1 ? n + " KiB" : "under 1 KiB";
const cap = n => n >= 1024 ? (n / 1024) + " MiB" : n + " KiB";

function render(d) {
  $("gate").hidden = true; $("panel").hidden = false;
  $("transport").innerHTML = location.protocol === "https:"
    ? "This page is encrypted."
    : "<b>Plain HTTP.</b> Anyone on this network segment can read this page and the "
    + "secret you just typed. Use it over Tailscale or a local certificate, never on an "
    + "open network.";
  $("totals").textContent = d.report.abstentions + " question(s) the books did not answer, "
    + d.report.flagged + " answer(s) reported wrong"
    + (d.report.first ? ", " + when(d.report.first) + " to " + when(d.report.last) : "")
    + (d.report.unreadable_lines ? " (" + d.report.unreadable_lines
       + " unreadable line(s))" : "") + ".";
  $("topics").innerHTML = table(["Question nobody could answer", "Asked"],
    d.report.topics.map(t => [t.question, t.asked]));
  $("lessons").innerHTML = table(["Lesson", "Unanswered"],
    d.report.by_lesson.map(l => [l.lesson, l.count]))
    + (d.report.flags_by_lesson.length
       ? "<h2>Reported answers by lesson</h2>" + table(["Lesson", "Reports"],
           d.report.flags_by_lesson.map(l => [l.lesson, l.count])) : "");
  $("flags").innerHTML = d.report.recent_flags.length
    ? d.report.recent_flags.map(f => '<div class="flag"><b>' + esc(f.question) + "</b>"
        + (f.note ? "<div>" + esc(f.note) + "</div>" : "")
        + '<div class="meta">' + esc(f.lesson) + " &middot; " + esc(when(f.at))
        + "</div></div>").join("")
    : '<p class="note">Nothing yet.</p>';
  $("box").innerHTML = table(["", ""], [
    ["School (tenant)", d.box.tenant], ["Chunks in the index", d.box.chunks],
    ["Index built", when(d.box.index_built) || "unknown"],
    ["Figures indexed", d.box.figures + " in " + d.box.figure_chapters + " chapters"],
    ["Report log", kib(d.box.abstentions_kib) + " of " + cap(d.box.abstentions_max_kib)],
    ["Flag log", kib(d.box.flags_kib) + " of " + cap(d.box.flags_max_kib)],
    ["Open admin sessions", d.box.sessions]], "kv");
}

async function load() {
  const r = await fetch("/admin/report", { headers: { "Accept": "application/json" } });
  if (r.status === 401) { $("gate").hidden = false; $("panel").hidden = true; return false; }
  if (!r.ok) { $("said").textContent = "Could not load: " + r.statusText; return false; }
  const d = await r.json();
  csrf = d.csrf; render(d); return true;
}

$("login").onsubmit = async e => {
  e.preventDefault();
  $("go").disabled = true; $("said").className = "note";
  $("said").textContent = "Checking...";
  try {
    const r = await fetch("/admin/login", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ secret: $("secret").value })
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { $("said").className = "note err"; $("said").textContent = j.error || r.statusText; }
    else { $("secret").value = ""; $("said").textContent = ""; await load(); }
  } catch (err) {
    $("said").className = "note err"; $("said").textContent = err.message;
  } finally { $("go").disabled = false; }
};

$("out").onclick = async () => {
  await fetch("/admin/logout", {
    method: "POST", body: "{}",
    headers: { "X-CSRF-Token": csrf || "", "Content-Type": "application/json" } });
  csrf = null; location.reload();
};

$("clear").onclick = async () => {
  $("did").className = "note"; $("did").textContent = "Archiving...";
  try {
    const r = await fetch("/admin/reports/clear", {
      method: "POST", headers: { "X-CSRF-Token": csrf || "", "Content-Type": "application/json" },
      body: "{}"
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { $("did").className = "note err"; $("did").textContent = j.error || r.statusText; }
    else { $("did").textContent = "Archived to " + j.archived.join(" and ") + "."; await load(); }
  } catch (err) {
    $("did").className = "note err"; $("did").textContent = err.message;
  }
};

load();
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
