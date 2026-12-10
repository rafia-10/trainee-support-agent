"""Embedders. The default runs a small open model inside the service, so trainee
text is not sent to an extra vendor. 'hash' is an offline lexical fallback for
tests and the simulator (no model download)."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np


class HashEmbedder:
    """Character 3-5-gram + word hashing into a fixed vector. Lexical, not semantic."""

    name = "hash-v1"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = re.sub(r"\s+", " ", text.lower()).strip()
        words = re.findall(r"[a-z0-9_\.\-]+", t)
        feats = [f"w:{w}" for w in words]
        for w in words:
            padded = f" {w} "
            for n in (3, 4, 5):
                feats += [padded[i : i + n] for i in range(max(0, len(padded) - n + 1))]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v


class FastEmbedder:
    """BAAI/bge-small-en-v1.5 via fastembed (ONNX, CPU, ~130 MB download once)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"
        self.dim = len(next(iter(self._m.embed(["probe"]))))

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        return [np.asarray(v, dtype=np.float32) for v in self._m.embed(texts)]


@lru_cache(maxsize=4)
def get_embedder(kind: str = "fastembed", model: str = "BAAI/bge-small-en-v1.5"):
    if kind == "hash":
        return HashEmbedder()
    return FastEmbedder(model)
