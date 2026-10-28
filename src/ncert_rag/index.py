"""Per-tenant hybrid index: dense vectors + BM25, with Reciprocal Rank Fusion."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .embed import tokenize

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in docs_tokens]
        self.len = [len(t) for t in docs_tokens]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for t in self.tf for w in t)
        n = len(self.tf)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        # Hindi compounds are printed both open and closed ("शीत युद्ध" / "शीतयुद्ध"): add
        # the closed form of adjacent Devanagari words when the books use it
        q += [a + b for a, b in zip(q, q[1:])
              if _DEVANAGARI.match(a) and _DEVANAGARI.match(b) and a + b in self.idf]
        s = np.zeros(len(self.tf), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / max(self.avg, 1e-9))
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return s


class Index:
    def __init__(self, meta: list[dict], vectors: np.ndarray, tokens: list[list[str]]):
        self.meta, self.vectors = meta, vectors
        self.bm25 = BM25(tokens)

    @classmethod
    def build(cls, chunks: list[dict], embedder, store_text: bool = True) -> "Index":
        texts = [c["text"] for c in chunks]
        vectors = embedder.encode(texts) if texts else np.zeros((0, 1), np.float32)
        tokens = [tokenize(t) for t in texts]
        meta = []
        for c in chunks:
            m = dict(c)
            if not store_text:
                m.pop("text")  # vectors + page pointers only
            meta.append(m)
        return cls(meta, vectors, tokens)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "vectors.npy", self.vectors)
        with open(out_dir / "meta.jsonl", "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        # BM25 needs term counts, not text; these are bags of words, not readable passages
        (out_dir / "bm25.json").write_text(
            json.dumps([dict(tf) for tf in self.bm25.tf], ensure_ascii=False), encoding="utf-8")
        (out_dir / "manifest.json").write_text(json.dumps({
            "built_at": datetime.now(timezone.utc).isoformat(),
            "chunks": len(self.meta),
            "docs": sorted({m["chunk_id"].split("#")[0] for m in self.meta}),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, in_dir: Path) -> "Index":
        vectors = np.load(in_dir / "vectors.npy")
        with open(in_dir / "meta.jsonl", encoding="utf-8") as f:
            meta = [json.loads(l) for l in f if l.strip()]
        tfs = json.loads((in_dir / "bm25.json").read_text(encoding="utf-8"))
        tokens = [[w for w, c in tf.items() for _ in range(c)] for tf in tfs]
        return cls(meta, vectors, tokens)

    def search(self, query: str, embedder, top_k: int = 6, rrf_k: int = 60,
               filters: dict | None = None) -> list[dict]:
        if not self.meta:
            return []
        mask = np.ones(len(self.meta), dtype=bool)
        for key, val in (filters or {}).items():
            if val is None:
                continue
            allowed = set(val) if isinstance(val, (list, tuple, set)) else {val}
            mask &= np.array([m.get(key) in allowed for m in self.meta])
        if not mask.any():
            return []
        dense = self.vectors @ embedder.encode([query])[0]
        sparse = self.bm25.scores(query)
        fused = np.zeros(len(self.meta))
        for scores, floor in ((dense, -np.inf), (sparse, 0.0)):
            s = np.where(mask, scores, -np.inf)
            for rank, idx in enumerate(np.argsort(-s)):
                # a chunk with no keyword match gets no BM25 rank (else a Hindi query over
                # English books ranks every chunk by tie order and drowns the dense signal)
                if not mask[idx] or s[idx] <= floor:
                    break
                fused[idx] += 1.0 / (rrf_k + rank + 1)
        fused[~mask] = -1
        best = np.argsort(-fused)[:top_k]
        return [dict(self.meta[i], score=float(fused[i])) for i in best if fused[i] > 0]
