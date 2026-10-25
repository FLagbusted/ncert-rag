"""Parse and validate the source-file naming convention.

<publisher>/class<NN>/<medium>/<subject>/<book_code>_<edition>/ch<NN>.pdf
e.g. ncert/class10/english/science/jesc1_2026-27/ch06.pdf
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

MEDIUMS = {"english", "hindi", "sanskrit"}
_PATTERN = re.compile(
    r"^(?P<publisher>[a-z0-9-]+)/class(?P<cls>0[1-9]|1[0-2])/(?P<medium>[a-z]+)/"
    r"(?P<subject>[a-z0-9-]+)/(?P<book_code>[a-z0-9-]+)_(?P<edition>\d{4}-\d{2})/"
    r"ch(?P<chapter>\d{2})\.pdf$"
)


@dataclass(frozen=True)
class SourceDoc:
    publisher: str
    cls: int
    medium: str
    subject: str
    book_code: str
    edition: str
    chapter: int
    rel_path: str

    @property
    def doc_id(self) -> str:
        return self.rel_path[: -len(".pdf")]

    def meta(self) -> dict:
        d = asdict(self)
        d["class"] = d.pop("cls")
        d.pop("rel_path")
        return d


def parse_source_path(rel_path: str | PurePosixPath) -> SourceDoc:
    rel = str(PurePosixPath(rel_path))
    m = _PATTERN.match(rel)
    if not m:
        raise ValueError(
            f"bad source path {rel!r}; expected "
            "<publisher>/class<NN>/<medium>/<subject>/<book_code>_<YYYY-YY>/ch<NN>.pdf"
        )
    if m["medium"] not in MEDIUMS:
        raise ValueError(f"medium must be one of {sorted(MEDIUMS)}: {rel!r}")
    return SourceDoc(
        publisher=m["publisher"],
        cls=int(m["cls"]),
        medium=m["medium"],
        subject=m["subject"],
        book_code=m["book_code"],
        edition=m["edition"],
        chapter=int(m["chapter"]),
        rel_path=rel,
    )


def is_allowed(rel_path: str, allowlist: dict) -> bool:
    rel = str(PurePosixPath(rel_path)).lower()
    if any(fnmatch.fnmatch(rel, pat.lower()) for pat in allowlist.get("deny", [])):
        return False
    return any(fnmatch.fnmatch(rel, pat.lower()) for pat in allowlist.get("allow", []))


BASIS_FILE = "LICENCE_BASIS.yaml"
BASIS_FIELDS = ("basis", "declared_by", "date")


def load_basis(publisher_dir: Path) -> dict | None:
    import yaml

    f = publisher_dir / BASIS_FILE
    if not f.is_file():
        return None
    return yaml.safe_load(f.read_text(encoding="utf-8")) or {}


def check_basis(publisher: str, basis: dict | None, allowlist: dict) -> str | None:
    """Return a problem string, or None if this publisher's material may be ingested."""
    allowed = (allowlist.get("publishers", {}).get(publisher, {}).get("allowed_bases")
               or allowlist.get("default_bases", ["written_permission", "open_licence"]))
    if basis is None:
        return (f"{publisher}/: missing {BASIS_FILE} (school must declare basis: "
                f"one of {allowed}, plus declared_by and date)")
    missing = [k for k in BASIS_FIELDS if not basis.get(k)]
    if missing:
        return f"{publisher}/{BASIS_FILE}: missing fields {missing}"
    if basis["basis"] not in allowed:
        return f"{publisher}/: basis {basis['basis']!r} not accepted; needs one of {allowed}"
    if basis["basis"] in ("written_permission", "open_licence") and not basis.get("reference"):
        return f"{publisher}/{BASIS_FILE}: {basis['basis']} needs a `reference` (letter no. or licence URL)"
    return None


def scan_sources(sources_dir: Path, allowlist: dict) -> tuple[list[SourceDoc], list[str]]:
    """Return (valid allowed docs, problems). Problems are human-readable strings."""
    docs, problems, basis_ok = [], [], {}
    for pdf in sorted(sources_dir.rglob("*.pdf")):
        rel = pdf.relative_to(sources_dir).as_posix()
        if not is_allowed(rel, allowlist):
            problems.append(f"skipped (not in allowlist): {rel}")
            continue
        try:
            doc = parse_source_path(rel)
        except ValueError as e:
            problems.append(str(e))
            continue
        if doc.publisher not in basis_ok:
            issue = check_basis(doc.publisher, load_basis(sources_dir / doc.publisher), allowlist)
            basis_ok[doc.publisher] = issue is None
            if issue:
                problems.append(issue)
        if basis_ok[doc.publisher]:
            docs.append(doc)
    return docs, problems
