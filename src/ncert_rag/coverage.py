"""What the book doesn't cover, built from the two things the box already knows: the
questions it abstained on and the answers a teacher reported wrong.

This is the head teacher's report, and its shape is a deliberate rejection of the obvious
one. The research (`reports/Offline school server auth design.md`) found school-level
support to be the largest measured factor in whether teachers keep using a tool at all,
but it also found the surveillance literature uniformly negative on monitoring dashboards
and the dashboard-design guidance explicitly against "simplistic numeric scores or
traffic-light colour schemes". So this reports on *the corpus*, never on a person: there is
no per-teacher row here because there is no teacher identity anywhere on the box to build
one from, and a question that nothing in 154 books answers is a curriculum fact, not a
performance one.

An abstention record holds the question and the lesson it was asked about, and nothing
about who asked. That is the same posture as the flag log: the text of a question about
refraction is not personal data, and keeping it is what makes the report actionable — a
hash would tell a teacher only that *something* was missed sixteen times.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ABSTENTIONS = "abstentions.jsonl"
FLAGGED = "flagged.jsonl"
# The same ceiling the flag log carries, for the same reason: this file is written by an
# unauthenticated endpoint, and a loop must not be able to fill a school box's disk.
ABSTENTIONS_MAX_BYTES = 4 * 1024 * 1024
QUESTION_MAX = 300

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
# "NCERT Class 10 Science (english, 2026-27), Ch. 10, p. 1" -> the lesson, not the sentence
# The citation may carry a book title and code between the subject and the
# parenthesis (change 59), so the subject stops at the dash or the bracket, and
# the medium is read as a field of the bracket rather than as its first one:
# "(english, 2026-27)" and "(leps2, english, 2026-27)" both give english.
_FLAG_WHERE = re.compile(
    r"Class (\d+) ([A-Za-z -]+?)\s*(?:—[^(]*?)?\(([^)]*)\),\s*Ch\. (\d+)")


def flag_where(citations: list) -> str:
    """The lesson a report is about, from its first citation. Reports are only worth
    reading if they point at something to fix, and that is a chapter, not a sentence."""
    for c in citations or []:
        m = _FLAG_WHERE.search(str(c))
        if m:
            fields = [f.strip() for f in m[3].split(",") if f.strip()]
            medium = fields[-2] if len(fields) > 1 else (fields[0] if fields else "")
            return (f"Class {m[1]} {m[2].strip().title()}"
                    + (f" ({medium})" if medium else "") + f" Ch. {m[4]}")
    return "(no citation)"


def lesson_label(record: dict) -> str:
    """The lesson an abstention was asked against. A teacher who has set the class, subject
    and chapter has told us exactly where the gap is; one who has set nothing has not, and
    saying so is more use than guessing."""
    cls, subject = record.get("class"), record.get("subject")
    if not cls and not subject:
        return "(no lesson set)"
    out = f"Class {cls}" if cls else "Any class"
    if subject:
        out += f" {str(subject).title()}"
    if record.get("medium"):
        out += f" ({record['medium']})"
    chapters = record.get("chapters") or []
    if chapters:
        out += ", Ch. " + ", ".join(str(c) for c in chapters[:4])
    return out


def topic_key(question: str) -> str:
    """Two askings of the same thing counted once. Case and punctuation go; word order and
    wording stay, because "what is a nephron" and "explain the nephron" are different
    questions to a retriever and conflating them would hide which one failed."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", question.lower())).strip()


def log_abstention(logs_dir: Path, question: str, filters: dict, medium: str | None,
                   task: str | None) -> None:
    """Append one line when an answer cites nothing. Silent on any OSError: a full disk
    must cost the report, never the answer the teacher is waiting for."""
    question = _CONTROL.sub(" ", str(question or "")).strip()
    if not question:
        return
    path = Path(logs_dir) / ABSTENTIONS
    try:
        if path.exists() and path.stat().st_size >= ABSTENTIONS_MAX_BYTES:
            return
        chapters = filters.get("chapter") or filters.get("chapters") or []
        if not isinstance(chapters, list):
            chapters = [chapters]
        record = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "question": question[:QUESTION_MAX],
                  "class": filters.get("class"), "subject": filters.get("subject"),
                  "medium": medium or filters.get("medium"),
                  "chapters": [c for c in chapters[:8] if isinstance(c, (int, str))],
                  "task": task}
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    """(records, unparseable lines). A half-written last line is expected rather than
    exceptional: the file is appended to by a server that can be stopped mid-write."""
    records, broken = [], 0
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeDecodeError):
        return [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                records.append(item)
        except json.JSONDecodeError:
            broken += 1
    return records, broken


def report(logs_dir: Path, *, limit: int = 20, since: str | None = None) -> dict:
    """The report, as data. The server renders it and the CLI prints it; neither decides
    what it means."""
    logs_dir = Path(logs_dir)
    abstentions, bad_a = read_jsonl(logs_dir / ABSTENTIONS)
    flagged, bad_f = read_jsonl(logs_dir / FLAGGED)
    if since:
        abstentions = [r for r in abstentions if str(r.get("at", "")) >= since]
        flagged = [r for r in flagged if str(r.get("at", "")) >= since]

    repeats = Counter(topic_key(str(r.get("question") or "")) for r in abstentions)
    first_seen: dict[str, str] = {}
    for r in abstentions:
        first_seen.setdefault(topic_key(str(r.get("question") or "")),
                              str(r.get("question") or ""))

    topics = [{"question": first_seen[k], "asked": n}
              for k, n in repeats.most_common(limit) if k]
    by_lesson = Counter(lesson_label(r) for r in abstentions)
    flags_by_lesson = Counter(flag_where(r.get("citations")) for r in flagged)
    when = sorted(str(r.get("at", "")) for r in abstentions + flagged if r.get("at"))

    return {
        "abstentions": len(abstentions),
        "flagged": len(flagged),
        "unreadable_lines": bad_a + bad_f,
        "first": when[0] if when else None,
        "last": when[-1] if when else None,
        "topics": topics,
        "by_lesson": [{"lesson": k, "count": n} for k, n in by_lesson.most_common()],
        "flags_by_lesson": [{"lesson": k, "count": n}
                            for k, n in flags_by_lesson.most_common()],
        "recent_flags": [{"at": str(r.get("at") or ""),
                          "question": str(r.get("question") or "")[:QUESTION_MAX],
                          "note": str(r.get("note") or "")[:500],
                          "lesson": flag_where(r.get("citations"))}
                         for r in sorted(flagged, key=lambda r: str(r.get("at") or ""),
                                         reverse=True)[:limit]],
    }
