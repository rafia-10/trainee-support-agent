"""Morning report for tutors and the /support stats view."""
from __future__ import annotations

import datetime as dt
import statistics
from collections import Counter
from zoneinfo import ZoneInfo

from .db import now
from .policy import APPROVAL_BAR, APPROVAL_MIN_DRAFTS, LEVEL_NAMES


def collect(agent, hours: float = 24) -> dict:
    db = agent.db
    since = now() - hours * 3600
    qs = db.query(
        "SELECT m.id, m.channel, c.category, c.topic, c.misplaced_target FROM messages m JOIN classifications c ON c.message_id = m.id "
        "WHERE m.created_at >= %s AND c.is_question AND c.question_confidence >= %s",
        (since, agent.s.question_min_confidence))
    ids = {q["id"] for q in qs}
    drafts = db.query("SELECT * FROM drafts WHERE created_at >= %s", (since,))
    answer_msgs = {d["message_id"] for d in drafts if d["kind"] == "answer"}
    flood_rows = db.query(
        "SELECT f.cluster_id, f.message_id, m.created_at FROM flood_members f JOIN messages m ON m.id = f.message_id "
        "WHERE m.created_at >= %s ORDER BY m.created_at", (since,))
    first_in_cluster, flood_repeat = set(), set()
    for r in flood_rows:
        if r["cluster_id"] in first_in_cluster:
            flood_repeat.add(r["message_id"])
        else:
            first_in_cluster.add(r["cluster_id"])
    repeats = (answer_msgs | flood_repeat) & ids
    wrong = {q["id"] for q in qs if q["misplaced_target"]}
    topics = Counter((q["topic"] or "").strip().lower() for q in qs if q["topic"])
    status = Counter(d["status"] for d in drafts if d["kind"] in ("answer", "routing", "flood"))
    review_mins = [(d["reviewed_at"] - d["created_at"]) / 60 for d in drafts
                   if d["reviewed_at"] and d["status"] in ("approved", "edited", "rejected", "taken", "useful", "not_useful")]
    pending = db.one("SELECT COUNT(*) AS n FROM drafts WHERE status = 'pending'")["n"]
    floods = db.query("SELECT * FROM flood_clusters WHERE created_at >= %s", (since,))
    cats = agent.policy.stats()
    return {
        "hours": hours, "questions": len(ids), "repeats": len(repeats), "wrong_channel": len(wrong),
        "by_category": Counter(q["category"] for q in qs), "top_topics": topics.most_common(5),
        "draft_status": status, "median_review_min": statistics.median(review_mins) if review_mins else None,
        "pending": pending, "floods": len(floods), "categories": cats, "paused": agent.policy.paused(),
    }


def _pct(a: int, b: int) -> str:
    return f"{a} ({a * 100 // b}%)" if b else str(a)


def render(st: dict, title: str = "Morning report") -> str:
    q = st["questions"]
    lines = [f"*:sunrise: {title}* · last {int(st['hours'])}h" + ("  ·  :double_vertical_bar: *bot paused*" if st["paused"] else ""),
             f"• Questions: *{q}*  ·  repeats: *{_pct(st['repeats'], q)}*  ·  wrong channel: *{_pct(st['wrong_channel'], q)}*  ·  floods: *{st['floods']}*"]
    if st["by_category"]:
        lines.append("• By type: " + ", ".join(f"{k} {v}" for k, v in st["by_category"].most_common()))
    if st["top_topics"]:
        lines.append("• Top topics: " + "; ".join(f"{t} ({n})" for t, n in st["top_topics"]))
    ds = st["draft_status"]
    if ds:
        lines.append("• Drafts: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in ds.most_common()))
    if st["median_review_min"] is not None:
        lines.append(f"• Median time to review: {st['median_review_min']:.0f} min  ·  waiting now: {st['pending']}")
    lines.append("\n*Categories* (approval = approved incl. small edits / decided)")
    for c in st["categories"]:
        rate = f"{c['approval_rate'] * 100:.0f}%" if c["approval_rate"] is not None else "–"
        flag = "  :star: meets the bar, consider `/support level " + c["name"] + " 2`" if c["meets_bar"] and c["level"] < 2 else ""
        if c["decided"] or c["useful"] or c["not_useful"] or c["level"] >= 2:
            lines.append(f"• `{c['name']}` level {c['level']} {LEVEL_NAMES[c['level']]} · approval {rate} of {c['decided']}"
                         f" · shadow useful {c['useful']}/{c['useful'] + c['not_useful']}"
                         + (f" · retracted {c['retracted']}" if c["retracted"] else "") + flag)
    lines.append(f"_Bar for level 2: {APPROVAL_BAR:.0%} over {APPROVAL_MIN_DRAFTS}+ drafts, no retractions._")
    if st["top_topics"]:
        lines.append("_Topics that keep coming back usually point to an unclear instruction or a broken setup step. Worth fixing at the source._")
    return "\n".join(lines)


def _today(agent) -> str:
    return dt.datetime.now(ZoneInfo(agent.s.report_tz)).date().isoformat()


def post_morning_report(agent) -> None:
    agent.slack.chat_postMessage(channel=agent.s.review_channel_id, text=render(collect(agent)), unfurl_links=False)
    # Marked as sent only after Slack accepted it, so a network blip means a retry, not a skipped day.
    agent.db.kv_set("last_report", _today(agent))


def due(agent) -> bool:
    """True from REPORT_HOUR in REPORT_TZ until today's report has been posted."""
    local = dt.datetime.now(ZoneInfo(agent.s.report_tz))
    return local.hour >= agent.s.report_hour and agent.db.kv_get("last_report") != _today(agent)
