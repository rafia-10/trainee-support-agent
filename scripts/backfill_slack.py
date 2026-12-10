"""Phase 0: pull past questions and tutor answers to seed memory and the golden set.

    python -m scripts.backfill_slack --export ./slack-export --channels logistics,setup-help --tutors U01,U02
    python -m scripts.backfill_slack --api --days 60          # uses WATCHED_CHANNEL_IDS and SLACK_BOT_TOKEN

Writes:
  memory/answers/_inbox/<channel>/...md   one file per trainee question a tutor answered.
                                           NOT indexed (folder starts with _). A tutor checks each
                                           file, sets its category, deletes bad ones, and moves good
                                           ones to memory/answers/<category>/. Then run scripts/reindex.py.
  evals/golden_candidates.csv              real questions to label into evals/golden_questions.csv
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.slack_history import load_api, load_export, permalink  # noqa: E402


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:50] or "q"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--export")
    src.add_argument("--api", action="store_true")
    ap.add_argument("--channels", default="")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--tutors", default=os.environ.get("TUTOR_USER_IDS", ""))
    ap.add_argument("--min-answer-chars", type=int, default=40, help="skip 'ok', 'fixed now' and similar")
    ap.add_argument("--workspace-url", default=os.environ.get("SLACK_WORKSPACE_URL", ""))
    ap.add_argument("--golden-out", default=str(ROOT / "evals" / "golden_candidates.csv"))
    a = ap.parse_args(argv)

    s = Settings.from_env()
    tutors = {t.strip() for t in a.tutors.split(",") if t.strip()}
    if not tutors:
        sys.exit("Give --tutors (or TUTOR_USER_IDS) so tutor answers can be told apart.")
    chans = [c for c in a.channels.split(",") if c.strip()]
    if a.export:
        tops = load_export(a.export, chans or None)
    else:
        from slack_sdk import WebClient

        tops = load_api(WebClient(token=s.slack_bot_token), chans or s.watched_channel_ids,
                        oldest=time.time() - a.days * 86400)
    inbox = s.memory_dir / "answers" / "_inbox"
    written = 0
    golden = []
    for m in tops:
        if m.user in tutors or not m.text.strip():
            continue
        golden.append({"question": " ".join(m.text.split()), "posted_channel": m.channel, "expected_is_question": "",
                       "expected_category": "", "expected_channel": "", "expected_answer_contains": "", "notes": ""})
        answers = [r for r in m.replies if r.user in tutors]
        body = "\n\n".join(r.text.strip() for r in answers)
        if len(body) < a.min_answer_chars:
            continue
        date = dt.datetime.fromtimestamp(m.t, dt.timezone.utc).date().isoformat()
        d = inbox / m.channel
        d.mkdir(parents=True, exist_ok=True)
        q = " ".join(m.text.split())
        (d / f"{date}-{slug(q)}.md").write_text(
            f"---\nquestion: {q[:400]}\ncategory: TODO\ntopic: \nanswered_by: {answers[0].user}\n"
            f"date: {date}\nurl: {permalink(a.workspace_url, m.channel_id, m.ts)}\n---\n\n"
            f"## Question\n\n{m.text.strip()}\n\n## Answer\n\n{body}\n")
        written += 1
    Path(a.golden_out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.golden_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(golden[0].keys()) if golden else ["question"])
        w.writeheader()
        w.writerows(golden)
    print(f"{len(tops)} top-level messages; {written} answered questions -> {inbox} (review, then move);"
          f" {len(golden)} golden candidates -> {a.golden_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
