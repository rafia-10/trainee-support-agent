"""Autonomy levels per category, the kill switch, and approval stats.

0 Shadow   nothing posts; tutors mark drafts useful / not useful
1 Gated    nothing posts without a tutor's click
2 Trusted  routing nudges and answers in this category post on their own (high confidence)
3 Flood    approved flood answers go to every asker automatically
"""
from __future__ import annotations

from .config import CATEGORIES, ROUTING, NEVER_ANSWER, Settings
from .db import Database, now

LEVEL_NAMES = {0: "shadow", 1: "gated", 2: "trusted", 3: "flood mode"}
APPROVAL_BAR = 0.95
APPROVAL_MIN_DRAFTS = 30


class Policy:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.s = settings
        for c in [*CATEGORIES, ROUTING]:
            self.db.execute(
                "INSERT INTO categories (name, level, updated_at) VALUES (%s, %s, %s) ON CONFLICT (name) DO NOTHING",
                (c, settings.default_level, now()),
            )

    # ---------- kill switch ----------
    def paused(self) -> bool:
        return self.s.kill_switch or self.db.kv_get("paused", "false") == "true"

    def pause(self, on: bool) -> None:
        self.db.kv_set("paused", "true" if on else "false")

    # ---------- levels ----------
    def level(self, category: str) -> int:
        r = self.db.one("SELECT level FROM categories WHERE name = %s", (category,))
        lvl = r["level"] if r else self.s.default_level
        if category in NEVER_ANSWER:
            return min(lvl, 1)  # admin questions never go automatic
        return lvl

    def set_level(self, category: str, level: int) -> int:
        if category not in [*CATEGORIES, ROUTING]:
            raise ValueError(f"unknown category {category!r}; use one of {', '.join([*CATEGORIES, ROUTING])}")
        if not 0 <= level <= 3:
            raise ValueError("level must be 0-3")
        if category in NEVER_ANSWER and level > 1:
            raise ValueError(f"{category} is never answered automatically; max level is 1")
        self.db.execute("UPDATE categories SET level = %s, updated_at = %s WHERE name = %s", (level, now(), category))
        return level

    def demote(self, category: str) -> int:
        new = max(0, self.level(category) - 1)
        self.set_level(category, new)
        return new

    def can_autopost(self, category: str, confidence: float) -> bool:
        return (not self.paused() and self.level(category) >= 2
                and confidence >= self.s.auto_post_min_confidence)

    def flood_autopost(self, category: str) -> bool:
        return not self.paused() and self.level(category) >= 3

    # ---------- stats ----------
    def record(self, category: str, outcome: str) -> None:
        col = {"approved": "approved", "edited": "edited", "rejected": "rejected", "useful": "useful",
               "not_useful": "not_useful", "retracted": "retracted"}.get(outcome)
        if col:
            self.db.execute(f"UPDATE categories SET {col} = {col} + 1, updated_at = %s WHERE name = %s", (now(), category))

    def stats(self) -> list[dict]:
        rows = self.db.query("SELECT * FROM categories ORDER BY name")
        for r in rows:
            decided = r["approved"] + r["edited"] + r["rejected"]
            r["decided"] = decided
            # "approved with no or small edits" counts edits as approvals; rejections do not
            r["approval_rate"] = (r["approved"] + r["edited"]) / decided if decided else None
            r["meets_bar"] = bool(decided >= APPROVAL_MIN_DRAFTS and r["approval_rate"] is not None
                                  and r["approval_rate"] >= APPROVAL_BAR and r["retracted"] == 0)
        return rows
