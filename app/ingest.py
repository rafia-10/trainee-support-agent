"""Decide which Slack message events the agent cares about, save them, queue work."""
from __future__ import annotations

from . import worker

IGNORED_SUBTYPES = {"message_changed", "message_deleted", "channel_join", "channel_leave", "bot_message",
                    "channel_topic", "channel_purpose", "channel_name", "pinned_item", "thread_broadcast"}


def handle_event(agent, event: dict) -> str:
    """Returns what happened, for logs and tests."""
    if event.get("channel") not in agent.s.watched_channel_ids:
        return "unwatched_channel"
    if event.get("bot_id") or event.get("subtype") in IGNORED_SUBTYPES:
        return "ignored_subtype"
    if event.get("subtype") not in (None, "file_share"):
        return "ignored_subtype"
    user = event.get("user")
    if not user:
        return "no_user"
    is_tutor = agent.s.is_tutor(user)
    top_level = not event.get("thread_ts") or event.get("thread_ts") == event.get("ts")
    mid = agent.record_message(event, is_tutor=is_tutor)
    if mid is None:
        return "duplicate"
    if is_tutor:
        return "tutor_saved"          # kept for stats and backfill of answers
    if not top_level:
        return "thread_reply_saved"   # follow-ups need the thread; tutors handle them
    worker.enqueue(agent.db, "process_message", {"message_id": mid})
    return "queued"
