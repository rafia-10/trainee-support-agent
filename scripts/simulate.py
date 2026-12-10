"""Run the agent on sample messages without Slack, and print what tutors would see.

    python -m scripts.simulate evals/sample_flood.csv --memory evals/demo_memory   # offline demo, no API key
    python -m scripts.simulate evals/sample_flood.csv --llm anthropic # real models (ANTHROPIC_API_KEY)
    python -m scripts.simulate evals/sample_flood.csv --approve-all --level 1

CSV columns: channel (name from the channel guide), user, text.
Uses a throwaway database and a copy of memory/, so nothing real is changed.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import flood, ingest, review, worker  # noqa: E402
from app.agent import Agent  # noqa: E402
from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402


class PrintSlack:
    def __init__(self, names: dict[str, str]):
        self.names = names
        self.ids = {v: k for k, v in names.items()}
        self._ts = itertools.count(1)

    def _render(self, kw) -> str:
        out = []
        for b in kw.get("blocks") or []:
            t = b.get("type")
            if t == "header":
                out.append(f"  ┃ {b['text']['text']}")
            elif t == "section":
                out += [f"  ┃ {line}" for line in b["text"]["text"].splitlines()]
            elif t == "context":
                out.append("  ┃ · " + " ".join(e.get("text", "") for e in b["elements"]))
            elif t == "actions":
                out.append("  ┃ [" + "] [".join(e["text"]["text"] for e in b["elements"]) + "]")
        return "\n".join(out) or f"  ┃ {kw.get('text')}"

    def chat_postMessage(self, **kw):
        ts = f"{time.time():.0f}.{next(self._ts):06d}"
        where = self.names.get(kw["channel"], kw["channel"])
        label = "REVIEW CARD" if where == "tutor-review" else f"POST in #{where}" + (" (thread)" if kw.get("thread_ts") else "")
        print(f"\n  ┏━ {label}\n{self._render(kw)}")
        return {"ok": True, "ts": ts, "channel": kw["channel"]}

    def chat_update(self, **kw):
        return {"ok": True}

    def chat_delete(self, **kw):
        return {"ok": True}

    def chat_getPermalink(self, channel, message_ts):
        return {"permalink": f"https://slack.example/archives/{channel}/p{message_ts.replace('.', '')}"}

    def conversations_info(self, channel):
        return {"channel": {"name": self.names.get(channel, channel)}}

    def conversations_list(self, **kw):
        return {"channels": [{"id": k, "name": v} for k, v in self.names.items()]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--llm", default="fake", choices=["fake", "anthropic"])
    ap.add_argument("--embedder", default="hash", choices=["hash", "fastembed"])
    ap.add_argument("--level", type=int, default=1, help="starting autonomy level for every category")
    ap.add_argument("--approve-all", action="store_true", help="act as a tutor approving every card")
    ap.add_argument("--memory", default=None, help="memory folder to copy (default: ./memory)")
    a = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="tsa-sim-"))
    mem = tmp / "memory"
    shutil.copytree(a.memory or ROOT / "memory", mem)
    rows = list(csv.DictReader(open(a.csv)))
    s0 = Settings.from_env()
    from app.memory import Memory

    guide_names = [c.name for c in Memory(mem, Database("sqlite:///:memory:"), None).channels()]
    names = {f"C{i:03d}": n for i, n in enumerate(sorted(set(guide_names) | {r["channel"].lstrip("#") for r in rows}))}
    names["CREVIEW"] = "tutor-review"
    ids = {v: k for k, v in names.items()}
    s = Settings.from_env(
        database_url=f"sqlite:///{tmp / 'sim.db'}", review_channel_id="CREVIEW",
        watched_channel_ids=[k for k, v in names.items() if v != "tutor-review"], tutor_user_ids=["UTUTOR"],
        default_level=a.level, llm=a.llm, embedder=a.embedder, memory_dir=mem, kill_switch=False,
        match_threshold=s0.match_threshold if a.embedder == "fastembed" else 0.6,
        facts_threshold=s0.facts_threshold if a.embedder == "fastembed" else 0.35,
        flood_similarity=s0.flood_similarity if a.embedder == "fastembed" else 0.6,
    )
    slack = PrintSlack(names)
    agent = Agent(s, Database(s.database_url), slack)
    print("memory index:", agent.memory.reindex())
    if agent.memory.example_markers():
        print("note: seed EXAMPLE files are not indexed, so few drafts will appear. Add real answers, "
              "or try the made-up demo memory: --memory evals/demo_memory")
    for i, r in enumerate(rows):
        ch = ids[r["channel"].lstrip("#")]
        ev = {"type": "message", "channel": ch, "user": r.get("user") or f"U{i}", "text": r["text"],
              "ts": f"{time.time():.0f}.{900000 + i}"}
        print(f"\n▶ #{names[ch]} <{ev['user']}>: {r['text']}")
        ingest.handle_event(agent, ev)
        job = worker.claim(agent.db)
        if job:
            import json

            trace = agent.process_message(json.loads(job["payload"])["message_id"])
            agent.db.update("jobs", job["id"], status="done")
            c = trace.get("classification") or {}
            print(f"  → {c.get('category')} / suggested #{c.get('suggested_channel')} · actions: {', '.join(trace['actions'])}")
        if a.approve_all:
            for d in agent.db.query("SELECT id, kind FROM drafts WHERE status = 'pending' AND kind IN ('answer','routing')"):
                review.approve(agent, d["id"], "UTUTOR")
            for cl in agent.db.query("SELECT id FROM flood_clusters WHERE status = 'carded'"):
                flood.approve(agent, cl["id"], "UTUTOR")
    print("\n" + "=" * 60)
    from app import report

    print(report.render(report.collect(agent), title="Simulation summary"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
