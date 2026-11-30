"""Embedding backends. Use bge-m3 for real (multilingual incl. Hindi); `hashing` is a
dependency-free fallback for tests and very low-end machines."""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np

_TOKEN = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    # zero-width (non-)joiners inside Devanagari words (संश्‍लेषण) would split them in two
    return [t.lower() for t in _TOKEN.findall(text.replace("\u200d", "").replace("\u200c", ""))]


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for g in grams:
                h = int.from_bytes(hashlib.md5(g.encode()).digest()[:4], "little")
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-m3", fp16: bool = True):
        # bge-m3's main revision ships pytorch_model.bin and no safetensors. On seeing
        # that, transformers starts a background "Thread-auto_conversion" that asks the
        # hub's converter bot for a safetensors build and downloads it from the pull
        # request it opens -- 2.27 GB of a second copy of weights already on disk, for a
        # file this code never reads.
        #
        # use_safetensors=False does not stop it: that only picks which file to LOAD, and
        # the conversion thread runs on the .bin branch. Nor does deleting the cached
        # `refs/refs/pr/130`, which is what the previous attempt at this got wrong --
        # resolving the PR is what writes the ref back. The thread's own off switch is the
        # only thing that works, and it is read from the environment at load time.
        #
        # Traced to transformers/modeling_utils.py, where `can_auto_convert` gates it. On
        # a box whose disk cannot be expanded and runs at 90% full, this matters.
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, model_kwargs={"use_safetensors": False})
        if fp16 and self.model.device.type == "cuda":
            self.model.half()  # ~2x faster on Jetson, same retrieval quality

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True, batch_size=16),
            dtype=np.float32,
        )


def get_embedder(settings: dict):
    cfg = settings.get("embedding", {})
    if cfg.get("backend", "hashing") == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(cfg.get("model", "BAAI/bge-m3"), cfg.get("fp16", True))
