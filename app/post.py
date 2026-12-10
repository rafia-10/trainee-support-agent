"""Posts replies in the trainee's thread, always labelled as the support bot."""
from __future__ import annotations

import datetime as dt
import json


def _nice_date(d: str | None) -> str:
    try:
        return dt.date.fromisoformat(d).strftime("%-d %b %Y")
    except (TypeError, ValueError):
        return ""


def source_line(sources: list[dict] | str) -> str:
    """One line of links to the material the answer came from, so trainees learn where to look."""
    if isinstance(sources, str):
        sources = json.loads(sources or "[]")
    bits = []
    for s in sources:
        when = _nice_date(s.get("dated"))
        if s.get("kind") == "answers":
            label = f"earlier answer{', ' + when if when else ''}"
        else:
            label = f"{s.get('title', 'course notes')}{' (updated ' + when + ')' if when else ''}"
        bits.append(f"<{s['url']}|{label}>" if s.get("url") else label)
    return ("See: " + " · ".join(bits)) if bits else ""


def trainee_blocks(text: str, footer: str) -> list[dict]:
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": text[:2900]}},
        {"type": "context", "elements": [{"type": "mrkdwn", "text": footer}]},
    ]


def reply_in_thread(slack, channel: str, thread_ts: str, text: str, *, sources=None,
                    approved_by: str | None = None, automatic: bool = False, tutor_answer: bool = False) -> str:
    src = source_line(sources or [])
    body = f"{text}\n\n_{src}_" if src else text
    if tutor_answer and approved_by:
        footer = f"Answer from <@{approved_by}>, posted by the support bot"
    elif automatic:
        footer = ":robot_face: Support bot · automatic answer from past tutor answers · reply here if it doesn't solve it"
    else:
        footer = f":robot_face: Support bot · checked by <@{approved_by}>" if approved_by else ":robot_face: Support bot"
    r = slack.chat_postMessage(channel=channel, thread_ts=thread_ts, text=body, blocks=trainee_blocks(body, footer),
                               unfurl_links=False)
    return r["ts"]
