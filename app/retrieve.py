"""Find close past answers and course facts for a question.

Vector similarity finds paraphrases; keyword search adds candidates with exact
error strings or names. Only close matches are kept: answers are compared
question-to-question (MATCH_THRESHOLD), facts question-to-paragraph (FACTS_THRESHOLD).
"""
from __future__ import annotations

import numpy as np

from .db import Database, cosine


def find_matches(db: Database, emb: np.ndarray, text: str, *, match_threshold: float,
                 facts_threshold: float, k: int = 5) -> list[dict]:
    cands: dict[int, dict] = {}
    for r in db.nearest_chunks(emb, k=12):
        cands[r["id"]] = r
    for r in db.keyword_chunks(text, k=8):
        if r["id"] not in cands:
            e = db.chunk_embedding(r["id"])
            r["score"] = cosine(emb, e) if e is not None else 0.0
            cands[r["id"]] = r
    keep = []
    for r in cands.values():
        bar = match_threshold if r["kind"] == "answers" else facts_threshold
        if r["score"] >= bar:
            keep.append(r)
    # Answers first (they are the strongest evidence), then by score, newest first on ties.
    keep.sort(key=lambda r: (r["kind"] != "answers", -r["score"], -(_date_key(r.get("dated")))))
    return keep[:k]


def _date_key(d: str | None) -> int:
    try:
        return int((d or "0").replace("-", ""))
    except ValueError:
        return 0
