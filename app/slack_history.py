"""Load Slack history from a workspace export folder or from the API.

Export format (Slack admin > Export data): channels.json plus one folder per channel
holding YYYY-MM-DD.json files. API mode needs the bot in the channels and
channels:history / groups:history.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Msg:
    channel_id: str
    channel: str
    ts: str
    user: str
    text: str
    thread_ts: str | None = None
    files: list = field(default_factory=list)
    replies: list["Msg"] = field(default_factory=list)

    @property
    def top_level(self) -> bool:
        return not self.thread_ts or self.thread_ts == self.ts

    @property
    def t(self) -> float:
        return float(self.ts)


def _keep(m: dict) -> bool:
    return (m.get("type") == "message" and m.get("user") and not m.get("bot_id")
            and m.get("subtype") in (None, "file_share", "thread_broadcast"))


def _thread(msgs: list[Msg]) -> list[Msg]:
    """Attach replies to their parent; return top-level messages sorted by time."""
    by_key = {(m.channel_id, m.ts): m for m in msgs if m.top_level}
    for m in msgs:
        if not m.top_level:
            parent = by_key.get((m.channel_id, m.thread_ts))
            if parent:
                parent.replies.append(m)
    tops = sorted(by_key.values(), key=lambda m: m.t)
    for m in tops:
        m.replies.sort(key=lambda r: r.t)
    return tops


def load_export(folder: str | Path, channels: list[str] | None = None) -> list[Msg]:
    folder = Path(folder)
    meta = []
    for name in ("channels.json", "groups.json"):
        p = folder / name
        if p.exists():
            meta += json.loads(p.read_text())
    wanted = {c.lstrip("#") for c in channels} if channels else None
    msgs: list[Msg] = []
    for ch in meta:
        if wanted and ch["name"] not in wanted and ch["id"] not in wanted:
            continue
        d = folder / ch["name"]
        if not d.is_dir():
            continue
        for day in sorted(d.glob("*.json")):
            for m in json.loads(day.read_text()):
                if _keep(m):
                    msgs.append(Msg(ch["id"], ch["name"], m["ts"], m["user"], m.get("text") or "",
                                    m.get("thread_ts"), m.get("files") or []))
    return _thread(msgs)


def load_api(client, channel_ids: list[str], oldest: float, latest: float | None = None) -> list[Msg]:
    msgs: list[Msg] = []
    for cid in channel_ids:
        name = client.conversations_info(channel=cid)["channel"]["name"]
        cursor = None
        while True:
            r = client.conversations_history(channel=cid, oldest=str(oldest), latest=str(latest or time.time()),
                                             limit=200, cursor=cursor)
            for m in r["messages"]:
                if not _keep(m):
                    continue
                msgs.append(Msg(cid, name, m["ts"], m["user"], m.get("text") or "", m.get("thread_ts"), m.get("files") or []))
                if m.get("reply_count"):
                    rc = None
                    while True:
                        rr = client.conversations_replies(channel=cid, ts=m["ts"], limit=200, cursor=rc)
                        for x in rr["messages"][1:] if rc is None else rr["messages"]:
                            if _keep(x) and x["ts"] != m["ts"]:
                                msgs.append(Msg(cid, name, x["ts"], x["user"], x.get("text") or "", x.get("thread_ts")))
                        rc = (rr.get("response_metadata") or {}).get("next_cursor")
                        if not rc:
                            break
                        time.sleep(1.2)  # conversations.replies is rate-limited
            cursor = (r.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
            time.sleep(1.2)
    return _thread(msgs)


def permalink(workspace_url: str, channel_id: str, ts: str) -> str:
    if not workspace_url:
        return ""
    return f"{workspace_url.rstrip('/')}/archives/{channel_id}/p{ts.replace('.', '')}"
