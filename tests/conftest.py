import itertools
import os
import shutil
import textwrap
from pathlib import Path

import pytest

from app.agent import Agent
from app.config import Settings
from app.db import Database
from app.embeddings import HashEmbedder
from app.llm import FakeLLM

ROOT = Path(__file__).resolve().parent.parent

CHANNELS = {"C_LOG": "logistics", "C_SETUP": "setup-help", "C_ASSIGN": "assignment-help",
            "C_CONCEPTS": "concepts", "C_STATUS": "platform-status", "C_REVIEW": "tutor-review"}


class FakeSlack:
    def __init__(self):
        self._ts = itertools.count(1)
        self.posts: list[dict] = []
        self.updates: list[dict] = []
        self.deleted: list[tuple] = []
        self.views: list[dict] = []
        self.ephemeral: list[dict] = []

    def chat_postMessage(self, **kw):
        ts = f"2000000000.{next(self._ts):06d}"
        self.posts.append({**kw, "ts": ts})
        return {"ok": True, "ts": ts, "channel": kw["channel"]}

    def chat_update(self, **kw):
        self.updates.append(kw)
        for p in self.posts:
            if p["ts"] == kw["ts"]:
                p.update(blocks=kw.get("blocks"), text=kw.get("text"))
        return {"ok": True}

    def chat_delete(self, channel, ts):
        self.deleted.append((channel, ts))
        return {"ok": True}

    def chat_getPermalink(self, channel, message_ts):
        return {"permalink": f"https://example.slack.com/archives/{channel}/p{message_ts.replace('.', '')}"}

    def conversations_info(self, channel):
        return {"channel": {"name": CHANNELS.get(channel, channel)}}

    def conversations_list(self, **kw):
        return {"channels": [{"id": k, "name": v} for k, v in CHANNELS.items()], "response_metadata": {}}

    def views_open(self, trigger_id, view):
        self.views.append(view)

    def chat_postEphemeral(self, **kw):
        self.ephemeral.append(kw)

    # helpers
    def in_channel(self, ch):
        return [p for p in self.posts if p["channel"] == ch]

    def replies(self):
        return [p for p in self.posts if p.get("thread_ts")]


GUIDE = textwrap.dedent("""\
    # Channel guide
    ## #logistics
    id: C_LOG
    Belongs: schedule, deadlines, submission.
    Examples:
    - When is the week 2 assignment due?
    - Where do I submit the report?
    ## #setup-help
    id: C_SETUP
    Belongs: installing packages, environments, api keys.
    Examples:
    - pip install fails
    - my api key returns 401
    ## #concepts
    id: C_CONCEPTS
    Belongs: how methods work, your own model and code.
    Examples:
    - why does my model overfit
    ## #platform-status
    id: C_STATUS
    Belongs: platform down, cannot log in, server outage.
    Examples:
    - is the server down
""")


def make_memory(tmp: Path) -> Path:
    mem = tmp / "memory"
    (mem / "facts").mkdir(parents=True)
    (mem / "answers" / "logistics").mkdir(parents=True)
    (mem / "answers" / "setup").mkdir(parents=True)
    (mem / "lessons").mkdir(parents=True)
    (mem / "facts" / "channel-guide.md").write_text(GUIDE)
    (mem / "facts" / "schedule.md").write_text(
        "---\nupdated: 2026-12-01\n---\n# Schedule\n\n## Week 2 assignment deadline\n"
        "The week 2 assignment is due Friday 18 December at 23:59 UTC. Submit it on the LMS under Week 2.\n")
    (mem / "answers" / "logistics" / "2026-12-03-week-2-deadline.md").write_text(
        "---\nquestion: When is the week 2 assignment due?\ncategory: logistics\ntopic: week 2 deadline\n"
        "answered_by: UTUTOR\ndate: 2026-12-03\nurl: https://example.slack.com/archives/C_LOG/p1\n---\n\n"
        "## Question\n\nWhen is the week 2 assignment due?\n\n## Answer\n\n"
        "Friday 18 December, 23:59 UTC. Submit on the LMS under Week 2.\n")
    (mem / "answers" / "setup" / "2026-12-04-pip-install-torch.md").write_text(
        "---\nquestion: pip install torch fails with no matching distribution\ncategory: setup\n"
        "topic: pip install torch fails\nanswered_by: UTUTOR\ndate: 2026-12-04\nurl: https://example.slack.com/archives/C_SETUP/p2\n---\n\n"
        "## Question\n\npip install torch fails with no matching distribution\n\n## Answer\n\n"
        "Use Python 3.11; torch has no wheel for 3.13 yet. Recreate the venv with python3.11 -m venv .venv.\n")
    (mem / "lessons" / "general.md").write_text("# Lessons: general\n\n- Never grant extensions.\n")
    return mem


@pytest.fixture(params=["sqlite"] + (["postgres"] if os.environ.get("TEST_DATABASE_URL") else []))
def db_url(request, tmp_path):
    if request.param == "sqlite":
        return f"sqlite:///{tmp_path / 'tsa.db'}"
    url = os.environ["TEST_DATABASE_URL"]
    d = Database(url)
    d.execute("DROP SCHEMA public CASCADE")
    d.execute("CREATE SCHEMA public")
    return url


@pytest.fixture
def make_agent(tmp_path, db_url):
    def _make(level=1, **over):
        s = Settings(
            database_url=db_url, review_channel_id="C_REVIEW",
            watched_channel_ids=["C_LOG", "C_SETUP", "C_ASSIGN", "C_CONCEPTS", "C_STATUS"],
            tutor_user_ids=["UTUTOR", "UTUTOR2"], default_level=level, llm="fake", embedder="hash",
            memory_dir=make_memory(tmp_path), prompts_dir=ROOT / "prompts",
            match_threshold=0.6, facts_threshold=0.3, flood_similarity=0.6, routing_min_confidence=0.7,
        )
        for k, v in over.items():
            setattr(s, k, v)
        slack = FakeSlack()
        emb = HashEmbedder()
        agent = Agent(s, Database(s.database_url), slack, embedder=emb)
        agent.llm = FakeLLM(agent.memory)
        agent.memory.reindex()
        return agent, slack
    return _make


_ts = itertools.count(1)


def event(channel, text, user="UTRAINEE1", **kw):
    import time

    ts = f"{time.time():.0f}.{next(_ts):06d}"
    return {"type": "message", "channel": channel, "user": user, "text": text, "ts": ts, **kw}
