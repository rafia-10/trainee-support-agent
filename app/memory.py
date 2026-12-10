"""The agent's memory: plain markdown in memory/, indexed into memory_chunks.

memory/facts/      channel guide, schedule, setup FAQ (tutors edit these)
memory/answers/    one file per approved or tutor-written Q&A, by category
memory/lessons/    rules from edits and rejections, one file per category
Files are the source of truth; the table is only an index (scripts/reindex.py).
Folders or files starting with '_' (e.g. answers/_inbox) are not indexed.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .db import Database, now

log = logging.getLogger(__name__)
EXAMPLE_MARKER = "EXAMPLE: replace"


@dataclass
class Channel:
    name: str                    # without '#'
    id: str = ""
    belongs: str = ""
    examples: list[str] = field(default_factory=list)


def _slug(s: str, n: int = 50) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:n].strip("-") or "item"


def _frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        return {}, text
    meta = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[end + 4 :].lstrip("\n")


class Memory:
    def __init__(self, root: Path, db: Database, embedder, git_commit: bool = False):
        self.root = Path(root)
        self.db = db
        self.embedder = embedder
        self.git_commit = git_commit
        self._lock = threading.Lock()
        for d in ("facts", "answers", "lessons"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # ---------- channel guide ----------
    def channel_guide_text(self) -> str:
        p = self.root / "facts" / "channel-guide.md"
        return p.read_text() if p.exists() else ""

    def channels(self) -> list[Channel]:
        """Parse '## #name' sections with optional 'id:', 'Belongs:' and '- example' lines."""
        out: list[Channel] = []
        cur: Channel | None = None
        in_examples = False
        for line in self.channel_guide_text().splitlines():
            m = re.match(r"^##\s+#?([\w\-]+)", line)
            if m:
                cur = Channel(name=m.group(1))
                out.append(cur)
                in_examples = False
                continue
            if cur is None:
                continue
            s = line.strip()
            low = s.lower()
            if low.startswith("id:"):
                cur.id = s.split(":", 1)[1].strip()
            elif low.startswith("belongs:") or low.startswith("what belongs:"):
                cur.belongs = s.split(":", 1)[1].strip()
                in_examples = False
            elif low.startswith("examples"):
                in_examples = True
            elif in_examples and s.startswith("-"):
                cur.examples.append(s.lstrip("- ").strip())
        return out

    def channel_by_name(self, name: str | None) -> Channel | None:
        if not name:
            return None
        name = name.lstrip("#").lower()
        return next((c for c in self.channels() if c.name.lower() == name), None)

    def channel_by_id(self, cid: str) -> Channel | None:
        return next((c for c in self.channels() if c.id and c.id == cid), None)

    def example_markers(self) -> list[str]:
        """Files still holding the seed placeholder text (never ship these to trainees)."""
        return [
            str(p.relative_to(self.root))
            for p in self.root.rglob("*.md")
            if EXAMPLE_MARKER in p.read_text()
        ]

    # ---------- lessons ----------
    def lessons_for(self, category: str) -> str:
        parts = []
        for name in ("general", category):
            p = self.root / "lessons" / f"{name}.md"
            if p.exists():
                parts.append(p.read_text().strip())
        return "\n\n".join(parts)

    def add_lesson(self, category: str, lesson: str, by: str) -> Path:
        lesson = " ".join(lesson.split())
        p = self.root / "lessons" / f"{category}.md"
        with self._lock:
            if not p.exists():
                p.write_text(f"# Lessons: {category}\n\nRules from tutor edits and rejections. The drafter reads these every time.\n\n")
            with p.open("a") as f:
                f.write(f"- {lesson} (added {dt.date.today().isoformat()} by <@{by}>)\n")
        self._commit(f"lesson: {category}")
        return p

    # ---------- answers ----------
    def add_answer(self, *, question: str, answer: str, category: str, topic: str,
                   by: str, url: str = "", draft_id: int | None = None) -> Path:
        today = dt.date.today().isoformat()
        d = self.root / "answers" / category
        d.mkdir(parents=True, exist_ok=True)
        suffix = f"-{draft_id}" if draft_id else ""
        p = d / f"{today}-{_slug(topic or question)}{suffix}.md"
        q = question.strip().replace("\n", " ")
        body = (
            f"---\nquestion: {q}\ncategory: {category}\ntopic: {topic}\n"
            f"answered_by: {by}\ndate: {today}\nurl: {url}\n---\n\n"
            f"## Question\n\n{question.strip()}\n\n## Answer\n\n{answer.strip()}\n"
        )
        with self._lock:
            p.write_text(body)
        self.index_file(p)
        self._commit(f"answer: {category}/{p.name}")
        return p

    # ---------- indexing ----------
    def _chunks(self, path: Path) -> list[dict]:
        rel = str(path.relative_to(self.root))
        kind = rel.split("/", 1)[0]
        text = path.read_text()
        if kind == "answers":
            meta, body = _frontmatter(text)
            q = meta.get("question") or body.split("\n", 1)[0]
            ans = body.split("## Answer", 1)[-1].strip() if "## Answer" in body else body
            return [{
                "kind": "answers", "category": meta.get("category"), "title": q,
                "text": ans, "url": meta.get("url") or None, "dated": meta.get("date"),
                # answers are matched question-to-question
                "embed_text": q,
            }]
        if kind == "facts":
            meta, body = _frontmatter(text)
            dated = meta.get("updated") or dt.date.fromtimestamp(path.stat().st_mtime).isoformat()
            sections = re.split(r"(?m)^(?=##\s)", body)
            out = []
            doc_title = path.stem.replace("-", " ")
            for sec in sections:
                sec = sec.strip()
                if not sec or (sec.startswith("# ") and "\n" not in sec):
                    continue
                first = sec.split("\n", 1)[0].lstrip("#").strip()
                out.append({
                    "kind": "facts", "category": None, "title": f"{doc_title}: {first}",
                    "text": sec, "url": meta.get("url") or None, "dated": dated,
                    "embed_text": f"{doc_title}: {sec}",
                })
            return out
        return []  # lessons are read directly, not retrieved

    def _indexable(self, p: Path) -> bool:
        rel = p.relative_to(self.root).parts
        return (
            p.suffix == ".md"
            and rel[0] in ("facts", "answers")
            and not any(part.startswith("_") for part in rel)
            and EXAMPLE_MARKER not in p.read_text()
            and p.name != "channel-guide.md"  # used by the classifier, not a source for answers
        )

    def index_file(self, path: Path) -> int:
        rel = str(path.relative_to(self.root))
        if not path.exists() or not self._indexable(path):
            self.db.execute("DELETE FROM memory_chunks WHERE source_path = %s", (rel,))
            return 0
        chunks = self._chunks(path)
        existing = {r["chunk_no"]: r["content_hash"] for r in self.db.query(
            "SELECT chunk_no, content_hash FROM memory_chunks WHERE source_path = %s", (rel,))}
        todo = []
        for i, c in enumerate(chunks):
            h = hashlib.sha256((c["embed_text"] + "\x00" + c["text"]).encode()).hexdigest()
            if existing.get(i) != h:
                todo.append((i, c, h))
        if todo:
            embs = self.embedder.embed([c["embed_text"] for _, c, _ in todo])
            for (i, c, h), e in zip(todo, embs):
                self.db.execute("DELETE FROM memory_chunks WHERE source_path = %s AND chunk_no = %s", (rel, i))
                self.db.insert("memory_chunks", {
                    "source_path": rel, "chunk_no": i, "kind": c["kind"], "category": c["category"],
                    "title": c["title"], "text": c["text"], "url": c["url"], "dated": c["dated"],
                    "content_hash": h, "embedding": e, "updated_at": now(),
                })
        self.db.execute("DELETE FROM memory_chunks WHERE source_path = %s AND chunk_no >= %s", (rel, len(chunks)))
        return len(todo)

    def reindex(self) -> dict:
        seen, changed = set(), 0
        for p in sorted(self.root.rglob("*.md")):
            rel = str(p.relative_to(self.root))
            if self._indexable(p):
                seen.add(rel)
                changed += self.index_file(p)
        stale = [r["source_path"] for r in self.db.query("SELECT DISTINCT source_path FROM memory_chunks")
                 if r["source_path"] not in seen]
        for s in stale:
            self.db.execute("DELETE FROM memory_chunks WHERE source_path = %s", (s,))
        total = self.db.one("SELECT COUNT(*) AS n FROM memory_chunks")["n"]
        return {"files": len(seen), "chunks_embedded": changed, "removed_files": len(stale), "chunks_total": total}

    def _commit(self, msg: str) -> None:
        if not self.git_commit:
            return
        try:
            subprocess.run(["git", "-C", str(self.root), "add", "-A", "."], check=True, capture_output=True)
            # Explicit identity: the container has no git config, and these commits are the bot's.
            r = subprocess.run(["git", "-C", str(self.root), "-c", "user.name=support-bot",
                                "-c", "user.email=support-bot@localhost", "commit", "-q", "-m", f"memory: {msg}"],
                               check=False, capture_output=True, text=True)
            if r.returncode not in (0, 1):  # 1 = nothing to commit
                log.warning("memory git commit failed: %s", r.stderr.strip())
        except Exception as e:  # best effort; files are already written
            log.warning("memory git commit failed: %s", e)
