"""Command line: init | import-ncert | check | ingest | ask | paper | eval | flags |
coverage | admin-secret"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

from . import coverage
from .admin import Admin
from .config import REPO_ROOT, Tenant, load_settings, load_yaml
from .embed import get_embedder
from .generate import citation_label, generate_section, render_paper
from .index import Index
from .llm import get_llm
from .ncert_import import apply_import, plan_import
from .paths import BASIS_FILE, check_basis, load_basis, scan_sources
from .figures import figures_for_hits, render_figure
from .gold import contains_anchors
from .pipeline import build_figures, ingest, reindex
from .prepared import restore
from .serve import FLAGS_MAX_BYTES
from .query import answer_with_figures, ask as ask_question, retrieve
from .serve import serve


def _ctx(args):
    settings = load_settings(args.settings)
    tenant = Tenant.from_settings(args.tenant, settings)
    allowlist = load_yaml(args.allowlist)
    return settings, tenant, allowlist


def cmd_init(args):
    _, tenant, _ = _ctx(args)
    tenant.init()
    print(f"Created {tenant.root}\nPut PDFs under {tenant.dir('sources')}/"
          "<publisher>/class<NN>/<medium>/<subject>/<book_code>_<YYYY-YY>/ch<NN>.pdf\n"
          "and add sources/<publisher>/LICENCE_BASIS.yaml "
          "(template: config/LICENCE_BASIS.example.yaml)")


def cmd_import_ncert(args):
    _, tenant, _ = _ctx(args)
    tenant.init()
    plan, notes = plan_import(Path(args.dataset), args.edition)
    for n in notes:
        print(f"  {n}")
    if args.dry_run:
        print(f"{len(plan)} chapter file(s) would be imported")
        return
    n = apply_import(plan, tenant.dir("sources"), copy=args.copy)
    print(f"{'Copied' if args.copy else 'Linked'} {n} chapter file(s) into {tenant.dir('sources')}")
    basis = tenant.dir("sources") / "ncert" / BASIS_FILE
    if not basis.exists():
        print(f"  !! no {basis}: copy config/LICENCE_BASIS.example.yaml there and fill it in "
              "before running ingest")


def _school_basis(tenant, allowlist):
    tenant.init()
    basis = tenant.dir("sources") / "ncert" / BASIS_FILE
    if not basis.exists():
        basis.parent.mkdir(parents=True, exist_ok=True)
        template = REPO_ROOT / "config" / "LICENCE_BASIS.example.yaml"
        basis.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")

    issue = check_basis("ncert", load_basis(basis.parent), allowlist)
    if issue:
        print(f"{issue}\nFill in {basis} and rerun the same setup command.")
        return None

    return basis


def cmd_setup_ready(args):
    settings, tenant, allowlist = _ctx(args)
    basis = _school_basis(tenant, allowlist)
    if basis is None:
        return 1
    try:
        restore(tenant, basis, settings, allowlist, os.environ.get("DATASET_DIR"))
    except (BadZipFile, OSError, ValueError) as exc:
        print(f"Prepared setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_setup_books(args):
    _, tenant, allowlist = _ctx(args)
    local_dir = os.environ.get("DATASET_DIR")
    dataset = Path(local_dir).expanduser() if local_dir else REPO_ROOT / "Dataset"
    if not local_dir:
        default_repo = "IWontHug/ncert-textbooks"
        repo = os.environ.get("DATASET_REPO") or default_repo
        hf = Path(sys.executable).with_name("hf.exe" if os.name == "nt" else "hf")
        print(f"Downloading textbook mirror {repo}", flush=True)
        mirror_ok = hf.is_file() and subprocess.run([
            str(hf), "download", repo, "--repo-type", "dataset",
            "--local-dir", str(dataset), "--include", "*.pdf",
        ]).returncode == 0
        if not mirror_ok:
            print("Mirror unavailable. For a private mirror, authenticate with "
                  "hf auth login or set HF_TOKEN. Trying ncert.nic.in.", flush=True)
        if not mirror_ok or repo == default_repo:
            download = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "fetch_ncert.py"), str(dataset)]
            )
            if download.returncode:
                print("Textbook download incomplete. Retry setup, or set DATASET_DIR "
                      "to a local folder of official chapter PDFs.")
                return 1

    plan, notes = plan_import(dataset, args.edition)
    for note in notes:
        print(f"  {note}")
    if not plan:
        print(f"No importable chapter PDFs in {dataset}. Set DATASET_DIR to a folder "
              "containing official per-chapter NCERT PDFs.")
        return 1

    if _school_basis(tenant, allowlist) is None:
        return 1

    imported = apply_import(plan, tenant.dir("sources"), copy=os.name == "nt")
    print(f"Imported {imported} chapter file(s) from {dataset}")
    return 0


def cmd_check(args):
    _, tenant, allowlist = _ctx(args)
    docs, problems = scan_sources(tenant.dir("sources"), allowlist)
    for d in docs:
        print(f"  ok  {d.rel_path}")
    for p in problems:
        print(f"  !!  {p}")
    print(f"{len(docs)} file(s) ready, {len(problems)} problem(s)")
    return 0 if docs else 1


def cmd_ingest(args):
    settings, tenant, allowlist = _ctx(args)
    stats = ingest(tenant, settings, allowlist, jobs=args.jobs, redo=args.redo)
    print(json.dumps({k: v for k, v in stats.items() if k != "problems"}))
    if not stats["chunks"]:
        print("\nNothing was indexed. Check that the tenant has eligible PDFs with extractable text.")
        for problem in stats["problems"][:10]:
            print(f"  - {problem}")
        return 1


def cmd_reindex(args):
    settings, tenant, allowlist = _ctx(args)
    print(json.dumps(reindex(tenant, settings, allowlist)))


def cmd_figures(args):
    _, tenant, allowlist = _ctx(args)
    tenant.dir("figures").mkdir(parents=True, exist_ok=True)
    n = build_figures(tenant, allowlist, redo=args.redo, jobs=args.jobs)
    print(f"{n} figures indexed")


def _filters(args):
    f = {"class": args.cls, "subject": args.subject, "medium": args.medium}
    if getattr(args, "chapters", None):
        f["chapter"] = args.chapters
    return f


def cmd_ask(args):
    settings, tenant, _ = _ctx(args)
    idx, emb, llm = Index.load(tenant.dir("index")), get_embedder(settings), get_llm(settings)
    out = ask_question(args.question, idx, emb, llm, settings, tenant.dir("figures"),
                       _filters(args), args.medium, tenant.dir("sources"))
    print(out["answer"])
    for c in out["citations"]:
        print(f"  - {c}")
    if out["figures"]:
        print("Figures (" + ", ".join(out["read_figures"]) + " read by the model):"
              if out["read_figures"] else
              "The book's own figures for this question:" if not out["citations"]
              else "Figures:")
    for f in out["figures"]:
        h = f["hit"]
        print(f"  - Fig. {f['number']} {f['caption']} (Class {h['class']} "
              f"{str(h['subject']).title()}, Ch. {h['chapter']}, p. {f['page']})")
        if args.save_figures:
            out_dir = Path(args.save_figures)
            out_dir.mkdir(parents=True, exist_ok=True)
            png = out_dir / f"{h['book_code']}_ch{h['chapter']:02d}_fig{f['number']}.png"
            png.write_bytes(render_figure(tenant.dir("sources") / f"{f['doc_id']}.pdf", f))
            print(f"      saved {png}")


def cmd_serve(args):
    settings, tenant, _ = _ctx(args)
    serve(tenant, settings, args.host, args.port, admin=args.admin,
          origins=tuple(args.origin or ()))


def cmd_admin_secret(args):
    """Generate the box's one admin secret, print it once, and store only its hash. This
    is the only recovery path there is, by design: there are no accounts to reset and no
    email to send to, so a lost secret is replaced rather than recovered."""
    _, tenant, _ = _ctx(args)
    tenant.dir("auth").mkdir(parents=True, exist_ok=True)
    gate = Admin(tenant)
    if gate.configured() and not args.rotate:
        print(f"tenant {tenant.name} already has an admin secret "
              f"({gate.path}).\nUse --rotate to replace it; every open admin session ends "
              f"when you do.")
        return 1
    secret = gate.new_secret()
    print(f"\n  admin secret for tenant {tenant.name}:\n\n    {secret}\n")
    print("Write it down now. Only its hash is stored, so this is the last time it is\n"
          "shown. It opens /admin on this box and nothing else; teachers never need it.")
    return 0


def cmd_coverage(args):
    """The same report the admin page shows, without starting a server."""
    _, tenant, _ = _ctx(args)
    logs = tenant.dir("logs")
    rep = coverage.report(logs, limit=args.limit, since=args.since)
    if not rep["abstentions"] and not rep["flagged"]:
        print(f"nothing recorded yet ({logs / coverage.ABSTENTIONS} and "
              f"{logs / coverage.FLAGGED})")
        return 0
    print(f"{rep['abstentions']} question(s) the books did not answer, "
          f"{rep['flagged']} answer(s) reported wrong")
    if rep["first"]:
        print(f"from {rep['first']} to {rep['last']}")
    if rep["unreadable_lines"]:
        print(f"{rep['unreadable_lines']} line(s) could not be parsed")
    if rep["topics"]:
        print("\nquestions nobody could answer")
        for t in rep["topics"]:
            print(f"  {t['asked']:4d}  {t['question'][:140]}")
    if rep["by_lesson"]:
        print("\nwhere the gaps are")
        for row in rep["by_lesson"]:
            print(f"  {row['count']:4d}  {row['lesson']}")
    if rep["flags_by_lesson"]:
        print("\nreported answers by lesson")
        for row in rep["flags_by_lesson"]:
            print(f"  {row['count']:4d}  {row['lesson']}")
    return 0


_flag_where = coverage.flag_where      # one definition, shared with the admin report


def cmd_flags(args):
    """Read back what teachers reported. Nothing else does: the server only appends."""
    _, tenant, _ = _ctx(args)
    path = tenant.dir("logs") / "flagged.jsonl"
    if not path.exists():
        print(f"no reports yet ({path})")
        return 0
    records, broken = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            broken += 1
    if not records:
        print(f"no reports yet ({path} is empty)")
        return 0
    if args.since:
        kept = [r for r in records if str(r.get("at", "")) >= args.since]
        if not kept:
            print(f"none of the {len(records)} report(s) are at or after {args.since}")
            return 0
        records = kept

    size = path.stat().st_size
    when = sorted(str(r.get("at", "")) for r in records)
    print(f"{len(records)} report(s) from {when[0]} to {when[-1]}")
    print(f"{path}  ({size / 1024:.0f} KiB of {FLAGS_MAX_BYTES // 1024} KiB; "
          f"the server refuses more once it is full)")
    if broken:
        print(f"{broken} line(s) could not be parsed")

    by_where = Counter(_flag_where(r.get("citations")) for r in records)
    print("\nwhere the reported answers came from")
    for where, n in by_where.most_common():
        print(f"  {n:4d}  {where}")

    by_task = Counter(r.get("task") or "(typed a question)" for r in records)
    print("\nwhat the teacher had pressed")
    for task, n in by_task.most_common():
        print(f"  {n:4d}  {task}")

    with_note = [r for r in records if (r.get("note") or "").strip()]
    print(f"\n{len(with_note)} of {len(records)} left a note")
    shown = records if args.all else with_note[-args.limit:]
    for r in shown:
        print(f"\n  {r.get('at', '?')}  {_flag_where(r.get('citations'))}")
        print(f"    Q: {str(r.get('question', ''))[:160]}")
        if (r.get("note") or "").strip():
            print(f"    note: {r['note'][:300]}")
        if args.all:
            print(f"    A: {str(r.get('answer', ''))[:200]}")
    return 0


def cmd_paper(args):
    settings, tenant, _ = _ctx(args)
    bp = load_yaml(args.blueprint)
    idx, emb, llm = Index.load(tenant.dir("index")), get_embedder(settings), get_llm(settings)
    filters = {"class": bp["class"], "subject": bp["subject"], "medium": bp["medium"],
               "chapter": args.chapters}
    guard = settings.get("copy_guard", {}).get("max_shared_words", 12)   # papers never quote
    sections = {}
    for sec in bp["sections"]:
        hits = idx.search(f"{sec['title']} {bp['subject']} key concepts", emb,
                          top_k=max(6, sec["count"] * 2), filters=filters)
        asked = [q["question"] for qs in sections.values() for q in qs]
        sections[sec["id"]] = generate_section(sec, hits, llm, guard, avoid=asked)
    paper, key = render_paper(bp, sections)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = tenant.dir("outputs")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"paper-{stamp}.md").write_text(paper, encoding="utf-8")
    (out / f"answer-key-{stamp}.md").write_text(key, encoding="utf-8")
    print(f"Wrote {out / f'paper-{stamp}.md'} and answer key")


def _gold_hit(r: dict, g: dict) -> bool:
    return (r.get("chapter") == g["chapter"] and bool(set(r["pages"]) & set(g["expected_pages"]))
            and r.get("book_code") == g.get("book_code", r.get("book_code")))


def _answers_it(r: dict, g: dict) -> bool:
    """A passage that is not on a gold page but contains every term the gold was resolved
    from, so it answers the question too. The gold keeps the densest three chunks only,
    and the books define a concept in several places; without this, an answer citing
    enthalpy's p. 29 instead of pp. 19-21 is counted as wrong as one about something else.
    Needs index.store_chunk_text."""
    return (r.get("book_code") == g.get("book_code", r.get("book_code"))
            and contains_anchors(r.get("text", ""), g.get("anchors")))


_DEVANAGARI = re.compile(r"[\u0900-\u097f]")


def wrong_script(question: str, answer: str) -> bool:
    """Is this answer written in a different script from the question that asked it?

    Grading citations alone cannot see this, and that blind spot hid a real defect for
    five days: three Devanagari phrases in the system prompt made the model answer 16-20
    of 193 ENGLISH questions in Hindi, in every full run from 2026-10-31, and every one
    of them was scored correct because it cited the right page (DECISIONS 63). A teacher
    in an English-medium school does not care that the citation is right if the answer is
    in a language their class does not read.

    Devanagari is counted rather than detected: an English answer legitimately carries a
    Hindi term in brackets, and a Hindi answer legitimately carries English technical
    words, so the test is which script the bulk of the letters are in."""
    letters = [c for c in answer if c.isalpha()]
    if len(letters) < 20:
        return False
    dev = sum(bool(_DEVANAGARI.match(c)) for c in letters)
    return (dev > len(letters) / 2) != bool(_DEVANAGARI.search(question))


def cmd_eval(args):
    """Gold file lines: {"question": str, "class": 10, "subject": "science",
    "medium": "english", "book_code": "jesc1", "chapter": 6, "expected_pages": [98, 99]}

    A line with "expected_figure": "16.3" also counts whether that figure is among those
    shown with the retrieved passages (with --answers: with the cited ones, as `ask` does).

    With --answers, also generates each answer and grades its citations: cites_gold (a
    gold page), cites_answering (another page holding every "anchor" term the gold was
    resolved from — the books define a concept in several places), cites_other, or
    not_covered / guarded. Every answer is written to outputs/ for reading."""
    settings, tenant, _ = _ctx(args)
    idx, emb = Index.load(tenant.dir("index")), get_embedder(settings)
    llm = get_llm(settings) if args.answers else None
    # Retrieve through `query.retrieve`, the same call `rag ask` and the server make, with
    # -k folded into the settings it reads. The eval used to build its own `idx.search`,
    # which skipped `prepare_query` -- so a change to how a question is turned into a
    # search would have been shipped unmeasured. That is the exact failure `query.py` was
    # written to stop, and the only way to stop it is for the eval to make the same call.
    eval_settings = {**settings,
                     "retrieval": {**settings.get("retrieval", {}), "top_k": args.k}}
    total = hits = fig_total = fig_hits = failed = 0
    outcomes, records, quoted, wrong_lang = Counter(), [], 0, 0
    # Answers are streamed to the file as they are produced, not written at the end. An
    # eval is over an hour of the box's life, and the first version lost 216 finished
    # answers because question 217 timed out.
    answers_file = None
    if llm:
        out_dir = tenant.dir("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"eval-answers-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        answers_file = open(out_file, "w", encoding="utf-8")
    shows = lambda hs, g: any(f["number"] == g["expected_figure"]
                              for f in figures_for_hits(tenant.dir("figures"), hs,
                                                         question=g["question"]))
    for path in args.gold:
        gold = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        hit = 0
        for g in gold:
            res = retrieve(g["question"], idx, emb, eval_settings,
                           filters={"class": g["class"], "subject": g["subject"],
                                    "medium": g["medium"]},
                           medium=g["medium"], llm=llm)
            ok = any(_gold_hit(r, g) for r in res)
            hit += ok
            if not ok:
                print(f"  miss: {g['question'][:70]}")
            if "expected_figure" in g and not llm:
                fig_total += 1
                fig_ok = shows(res, g)
                fig_hits += fig_ok
                if not fig_ok:
                    print(f"  figure miss: Fig. {g['expected_figure']} for {g['question'][:50]}")
            if llm:
                try:
                    out = answer_with_figures(g["question"], res, llm, settings,
                                              tenant.dir("figures"), tenant.dir("sources"))
                except Exception as e:      # one slow or broken answer, not the whole run
                    failed += 1
                    outcomes["error"] += 1
                    rec = {**g, "outcome": "error", "error": f"{type(e).__name__}: {e}"}
                    records.append(rec)
                    answers_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    answers_file.flush()
                    print(f"  {'error':12s} {g['question'][:60]}  ({type(e).__name__})",
                          flush=True)
                    continue
                cited = [r for r in res if any(c.endswith(citation_label(r)) for c in out["citations"])]
                outcome = ("guarded" if out["guarded"] else
                           "not_covered" if not out["citations"] else
                           "cites_gold" if any(_gold_hit(r, g) for r in cited) else
                           "cites_answering" if any(_answers_it(r, g) for r in cited) else
                           "cites_other")
                outcomes[outcome] += 1
                quoted += out["quoted"]
                off_script = wrong_script(g["question"], out["answer"])
                wrong_lang += off_script
                fig = None
                if "expected_figure" in g:
                    # the figures the reader is shown, not a wider set the eval computes
                    fig = any(f["number"] == g["expected_figure"] for f in out["figures"])
                    fig_total, fig_hits = fig_total + 1, fig_hits + fig
                rec = {**g, "outcome": outcome, "quoted": out["quoted"],
                       "wrong_script": off_script,
                       "answer": out["answer"], "read_figures": out["read_figures"],
                       "citations": out["citations"], "figure_shown": fig}
                records.append(rec)
                answers_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                answers_file.flush()      # the next question may be the one that dies
                print(f"  {outcome:12s} {g['question'][:60]}"
                      + ("  [WRONG SCRIPT]" if off_script else "")
                      + (f"  (read {', '.join(out['read_figures'])})"
                         if out["read_figures"] else ""), flush=True)
        print(f"{Path(path).name}: hit@{args.k} {hit}/{len(gold)}")
        total, hits = total + len(gold), hits + hit
    print(f"overall hit@{args.k}: {hits}/{total} = {hits / max(1, total):.2%}")
    if fig_total:
        print(f"expected figure shown: {fig_hits}/{fig_total} = {fig_hits / fig_total:.2%}")
    if llm:
        answers_file.close()
        n = sum(outcomes.values())
        right = outcomes["cites_gold"] + outcomes["cites_answering"]
        print("answers: " + ", ".join(f"{k} {v}" for k, v in outcomes.most_common())
              + f" (of {n}; {quoted} quote the book)")
        if failed:
            print(f"{failed} question(s) failed outright and are counted as errors, not "
                  f"as wrong answers; they are in the file with their exception")
        # Reported beside the headline, never folded into it: an answer in the wrong
        # language can cite the right page, so this number moves independently and a
        # headline that hid it is how the defect survived five days of measurement.
        print(f"answered in the wrong script: {wrong_lang}/{n}"
              + ("  <- a question was answered in a language it was not asked in"
                 if wrong_lang else ""))
        print(f"cite a passage that answers the question: {right}/{n} = {right / max(1, n):.2%}"
              f" (cites_answering = a page the gold does not list but which holds every "
              f"anchor term)")
        print(f"written to {out_file}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ncert-rag")
    p.add_argument("--settings", default=REPO_ROOT / "config" / "settings.yaml")
    p.add_argument("--allowlist", default=REPO_ROOT / "config" / "allowlist.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, **kw):
        sp = sub.add_parser(name, **kw)
        sp.add_argument("--tenant", required=True)
        sp.set_defaults(fn=fn)
        return sp

    add("init", cmd_init)
    sp = add("import-ncert", cmd_import_ncert,
             help="map raw ncert.nic.in downloads (kech201.pdf...) into the tenant layout")
    sp.add_argument("dataset", help="folder with the downloaded PDFs (searched recursively)")
    sp.add_argument("--edition", default="2026-27", help="used when the PDF shows no reprint year")
    sp.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    sp.add_argument("--dry-run", action="store_true")
    add("setup-ready", cmd_setup_ready, help="install the prepared private index and sources")
    sp = add("setup-books", cmd_setup_books, help="obtain and import textbooks for setup")
    sp.add_argument("--edition", default="2026-27")
    add("check", cmd_check)
    sp = add("ingest", cmd_ingest)
    sp.add_argument("-j", "--jobs", type=int, default=0, metavar="N",
                    help="chapters to extract in parallel (default: every core; "
                         "use 2 on a machine with 8 GB of RAM)")
    sp.add_argument("--redo", action="store_true",
                    help="re-extract every chapter, including those already up to date")
    add("reindex", cmd_reindex, help="re-chunk extracted pages and rebuild the index")
    sp = add("figures", cmd_figures, help="index figure locations (no re-embedding)")
    sp.add_argument("--redo", action="store_true", help="rebuild existing figure files")
    sp.add_argument("-j", "--jobs", type=int, default=0, metavar="N",
                    help="chapters to index in parallel (default: every core)")
    for name, fn in (("ask", cmd_ask),):
        sp = add(name, fn)
        sp.add_argument("question")
        sp.add_argument("--class", dest="cls", type=int)
        sp.add_argument("--subject")
        sp.add_argument("--medium")
        sp.add_argument("--chapters", type=int, nargs="*")
        sp.add_argument("--save-figures", metavar="DIR",
                        help="also save the figures on the cited pages as PNGs")
    sp = add("serve", cmd_serve, help="one resident process with a web page and a JSON API")
    sp.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to serve the staffroom LAN (teachers are not asked to "
                         "sign in; that is deliberate)")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--admin", action="store_true",
                    help="also mount /admin behind this box's secret (run admin-secret "
                         "first); without this flag every /admin path is a 404")
    sp.add_argument("--origin", action="append", metavar="URL",
                    help="an origin /admin POSTs may come from, e.g. "
                         "http://100.x.y.z:8000 (repeatable; Host headers are never "
                         "trusted for this)")
    sp = add("admin-secret", cmd_admin_secret,
             help="generate this box's one admin secret and print it once")
    sp.add_argument("--rotate", action="store_true",
                    help="replace an existing secret (the only recovery path there is)")
    sp = add("coverage", cmd_coverage,
             help="what the books did not answer, from the server's own records")
    sp.add_argument("--since", metavar="ISO8601", help="only records at or after this time")
    sp.add_argument("--limit", type=int, default=20, metavar="N",
                    help="how many questions to list (default 20)")
    sp = add("flags", cmd_flags,
             help="read back the answers teachers reported wrong (the server only appends)")
    sp.add_argument("--since", metavar="ISO8601",
                    help="only reports at or after this time, e.g. 2026-10-01")
    sp.add_argument("--limit", type=int, default=10, metavar="N",
                    help="how many notes to print (default 10)")
    sp.add_argument("--all", action="store_true", help="print every report in full")
    sp = add("paper", cmd_paper)
    sp.add_argument("--blueprint", required=True)
    sp.add_argument("--chapters", type=int, nargs="+", required=True)
    sp = add("eval", cmd_eval)
    sp.add_argument("--gold", required=True, nargs="+", help="one or more gold .jsonl files")
    sp.add_argument("-k", type=int, default=5)
    sp.add_argument("--answers", action="store_true",
                    help="also generate answers and check their citations (slow: LLM per question)")

    args = p.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
