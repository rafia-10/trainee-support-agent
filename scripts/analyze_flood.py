"""Phase 0: measure the repeat and wrong-channel rates on real flood days, before building.

    python -m scripts.analyze_flood --export ./slack-export --date 2026-12-03 --date 2026-12-08 \
        --channels logistics,setup-help,assignment-help --tutors U01ABC,U02DEF

For each trainee question on those days it records: is it a question, its type,
which channel it belongs in, and whether the same question had already been
answered by a tutor before it was asked. Writes a markdown report and a CSV.
Working rule from the proposal: under ~20% helpable -> simpler fixes; over ~40% -> build the agent.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.llm import AnthropicLLM, FakeLLM  # noqa: E402
from app.memory import Memory  # noqa: E402
from app.slack_history import load_api, load_export, permalink  # noqa: E402

HELPABLE = {"logistics", "outage", "clarification", "setup"}


def cluster(embs: np.ndarray, threshold: float) -> list[int]:
    """Greedy single-pass clustering by cosine similarity to each cluster's first member."""
    labels, heads = [-1] * len(embs), []
    for i, e in enumerate(embs):
        best, best_sim = -1, threshold
        for c, h in enumerate(heads):
            sim = float(np.dot(e, embs[h]))
            if sim >= best_sim:
                best, best_sim = c, sim
        if best == -1:
            heads.append(i)
            best = len(heads) - 1
        labels[i] = best
    return labels


def norm(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--export", help="Slack export folder")
    src.add_argument("--api", action="store_true", help="read history with SLACK_BOT_TOKEN")
    ap.add_argument("--channels", default="", help="comma-separated channel names (export) or IDs (api)")
    ap.add_argument("--date", action="append", required=True, help="flood day YYYY-MM-DD (repeatable)")
    ap.add_argument("--tz", default="UTC", help="timezone for day boundaries")
    ap.add_argument("--tutors", default=os.environ.get("TUTOR_USER_IDS", ""), help="comma-separated tutor user IDs")
    ap.add_argument("--history-days", type=int, default=30, help="API mode: how far back to look for earlier answers")
    ap.add_argument("--similarity", type=float, default=None, help="same-meaning threshold (default 0.82, or 0.6 offline)")
    ap.add_argument("--minutes-per-question", type=float, default=4.0)
    ap.add_argument("--accuracy", type=float, default=0.7, help="share of helpable questions the agent handles correctly")
    ap.add_argument("--offline", action="store_true", help="heuristic classifier + hash embeddings (no API, rough)")
    ap.add_argument("--workspace-url", default=os.environ.get("SLACK_WORKSPACE_URL", ""))
    ap.add_argument("--out", default="flood_report.md")
    ap.add_argument("--csv", default="flood_questions.csv")
    a = ap.parse_args(argv)

    s = Settings.from_env()
    tutors = {t.strip() for t in a.tutors.split(",") if t.strip()}
    if not tutors:
        print("warning: no --tutors given, so no question can count as 'already answered'", file=sys.stderr)
    chans = [c for c in a.channels.split(",") if c.strip()]
    from zoneinfo import ZoneInfo

    tz = ZoneInfo(a.tz)
    days = [dt.date.fromisoformat(d) for d in a.date]
    windows = [(dt.datetime.combine(d, dt.time(), tz).timestamp(),
                dt.datetime.combine(d + dt.timedelta(days=1), dt.time(), tz).timestamp()) for d in days]

    if a.export:
        tops = load_export(a.export, chans or None)
    else:
        from slack_sdk import WebClient

        tops = load_api(WebClient(token=s.slack_bot_token), chans,
                        oldest=min(w[0] for w in windows) - a.history_days * 86400, latest=max(w[1] for w in windows))
    trainee_tops = [m for m in tops if m.user not in tutors]
    in_window = [m for m in trainee_tops if any(lo <= m.t < hi for lo, hi in windows)]
    if not in_window:
        print("No trainee messages found on those days. Check --date, --tz and --channels.", file=sys.stderr)
        return 1
    print(f"{len(in_window)} trainee messages on {len(days)} day(s); classifying…", file=sys.stderr)

    embedder = get_embedder("hash" if a.offline else s.embedder, s.embed_model)
    mem = Memory(s.memory_dir, Database("sqlite:///:memory:"), embedder)
    guide = mem.channel_guide_text()
    llm = FakeLLM(mem) if a.offline else AnthropicLLM(s.anthropic_api_key, s.classifier_model, s.drafter_model, s.prompts_dir)
    with ThreadPoolExecutor(max_workers=4) as pool:
        cls = list(pool.map(lambda m: llm.classify(m.text or "(screenshot)", m.channel, guide), in_window))
    qs = [(m, c) for m, c in zip(in_window, cls) if c.is_question and c.question_confidence >= s.question_min_confidence]
    if not qs:
        print("No questions found.", file=sys.stderr)
        return 1

    # Earlier questions that a tutor had answered (any day up to the flood), for "already answered".
    answered = [(m, min(r.t for r in m.replies if r.user in tutors)) for m in trainee_tops
                if any(r.user in tutors for r in m.replies)]
    sim = a.similarity or (0.6 if a.offline else 0.82)
    q_emb = norm(np.stack(embedder.embed([m.text or c.topic for m, c in qs])))
    a_emb = norm(np.stack(embedder.embed([m.text for m, _ in answered]))) if answered else np.zeros((0, q_emb.shape[1]))
    labels = cluster(q_emb, sim)

    rows = []
    for i, (m, c) in enumerate(qs):
        prior = None
        if len(answered):
            sims = a_emb @ q_emb[i]
            for j in np.argsort(-sims):
                if sims[j] < sim:
                    break
                am, at = answered[j]
                if am.ts != m.ts and at < m.t:
                    prior = (am, float(sims[j]))
                    break
        wrong = bool(c.suggested_channel and not c.fits_multiple and c.channel_confidence >= s.routing_min_confidence
                     and c.suggested_channel.lower() != m.channel.lower())
        rows.append({
            "date": dt.datetime.fromtimestamp(m.t, tz).strftime("%Y-%m-%d %H:%M"), "channel": m.channel, "user": m.user,
            "question": " ".join(m.text.split())[:300], "category": c.category, "topic": c.topic,
            "group": labels[i], "already_answered": bool(prior),
            "answered_in": f"{prior[0].channel} {permalink(a.workspace_url, prior[0].channel_id, prior[0].ts)}".strip() if prior else "",
            "wrong_channel": wrong, "suggested_channel": c.suggested_channel or "",
            "agent_can_help": c.category in HELPABLE, "tutor_replied": any(r.user in tutors for r in m.replies),
        })

    n = len(rows)
    rep = sum(r["already_answered"] for r in rows)
    wrong = sum(r["wrong_channel"] for r in rows)
    helpable = sum(r["agent_can_help"] for r in rows)
    helpable_repeat = sum(r["agent_can_help"] and r["already_answered"] for r in rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    dup_in_day = sum(len(g) - 1 for g in groups.values())
    share = helpable / n
    verdict = ("Under ~20%: start with the simpler fixes (channel guide, pinned FAQ, fewer channels)." if share < 0.2 else
               "Over ~40%: the custom agent is worth building." if share > 0.4 else
               "Between 20% and 40%: borderline. Do the simpler fixes first and pilot in shadow mode.")
    tutor_hours = n * a.minutes_per_question / 60
    saved = helpable * a.minutes_per_question * a.accuracy / 60

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pct = lambda x: f"{x} ({x * 100 / n:.0f}%)"
    L = [f"# Flood analysis: {', '.join(a.date)}", "",
         f"Channels: {', '.join(sorted({r['channel'] for r in rows}))} · questions: **{n}** "
         f"(from {len(in_window)} trainee messages) · similarity threshold {sim}"
         + (" · **offline heuristics, rough numbers**" if a.offline else ""), "",
         "| Measure | Value |", "| :-- | :-- |",
         f"| Repeat rate (already answered by a tutor before it was asked) | {pct(rep)} |",
         f"| Same question asked again within these days | {pct(dup_in_day)} |",
         f"| Wrong-channel rate | {pct(wrong)} |",
         f"| Share the agent can help with (logistics, outage, clarification, setup) | {pct(helpable)} |",
         f"| …of which already answered | {pct(helpable_repeat)} |",
         f"| Tutor time on these questions (at {a.minutes_per_question:g} min each) | {tutor_hours:.1f} h |",
         f"| Hours the agent could save (helpable × minutes × {a.accuracy:.0%} accuracy) | {saved:.1f} h |",
         "", f"**Verdict:** {verdict}", "", "## By type", ""]
    for k, v in Counter(r["category"] for r in rows).most_common():
        L.append(f"- {k}: {v}")
    L += ["", "## Biggest groups (same question, many askers)", ""]
    for g in sorted(groups.values(), key=len, reverse=True)[:10]:
        if len(g) < 2:
            break
        chs = sorted({r["channel"] for r in g})
        L.append(f"- **{len(g)}×** across {len(chs)} channel(s) ({', '.join(chs)}), {g[0]['category']}: “{g[0]['question'][:140]}”")
    pairs = Counter((r["channel"], r["suggested_channel"]) for r in rows if r["wrong_channel"])
    if pairs:
        L += ["", "## Most common wrong-channel moves", ""]
        L += [f"- {x} → {y}: {k}" for (x, y), k in pairs.most_common(8)]
    L += ["", "## Check before trusting these numbers", "",
          "- Spot-check 20 rows of the CSV with a tutor: type, channel and 'already answered'.",
          "- One day is a small sample; compare two or three flood days, ideally around assignment releases.",
          f"- 'Already answered' needs the tutor IDs (given: {len(tutors)}).", ""]
    Path(a.out).write_text("\n".join(L))
    print("\n".join(L[:16]))
    print(f"\nWrote {a.out} and {a.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
