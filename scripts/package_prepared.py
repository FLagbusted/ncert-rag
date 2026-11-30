#!/usr/bin/env python3
"""Package a verified index for the private Hugging Face dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ncert_rag.config import Tenant, load_settings
from ncert_rag.pipeline import _sha256
from ncert_rag.prepared import SCHEMA, embedding_id, prepared_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    settings = load_settings()
    tenant = Tenant.from_settings(args.tenant, settings)
    index = json.loads((tenant.dir("index") / "manifest.json").read_text(encoding="utf-8"))
    with (tenant.dir("logs") / "provenance.jsonl").open(encoding="utf-8") as provenance:
        records = map(json.loads, provenance)
        known = {record["file"]: record["sha256"] for record in records}
    sources = {}
    for doc in index["docs"]:
        name = f"{doc}.pdf"
        digest = _sha256(tenant.dir("sources") / name)
        if known.get(name) != digest:
            raise ValueError(f"PDF has changed since ingestion: {name}")
        sources[name] = digest
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "prepared.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for name in sorted(prepared_files(sources)):
            bundle.write(tenant.root / name, name)
    release = {"schema": SCHEMA, "embedding": embedding_id(settings), "chunks": index["chunks"],
               "sources": sources, "archive_sha256": _sha256(archive)}
    (args.output / "release.json").write_text(json.dumps(release, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"Packaged {index['chunks']:,} chunks with {len(sources):,} PDF checksums.")


if __name__ == "__main__":
    main()
