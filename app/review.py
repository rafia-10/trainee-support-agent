"""The tutor gate: cards in #tutor-review, and what each button does.

Every draft becomes a card. Depending on the category's autonomy level the card offers:
  level 0 (shadow): Useful / Not useful            - nothing ever posts
  level 1 (gated):  Approve / Edit / Reject / Take it
  level 2+ and confident: the reply is already posted; the card offers Retract
"""
from __future__ import annotations

import json
import logging

from . import post
from .config import NEVER_ANSWER, ROUTING
from .db import now
from .policy import LEVEL_NAMES

log = logging.getLogger(__name__)

REJECT_REASONS = [
    ("wrong_answer", "Wrong answer"),
    ("outdated", "Outdated"),
    ("needs_human", "Needs a human"),
    ("not_question", "Not a question"),
    ("wrong_channel", "Wrong channel suggestion"),
    ("other", "Other"),
]
STATUS_LABEL = {
    "approved": ":white_check_mark: Approved and posted by <@{r}>",
    "edited": ":pencil2: Edited and posted by <@{r}>",
    "rejected": ":x: Rejected by <@{r}> ({reason})",
    "taken": ":raising_hand: Taken by <@{r}>",
    "expired": ":hourglass: Expired without review (the question is still visible in its channel)",
    "auto_posted": ":robot_face: Posted automatically (category is trusted)",
    "retracted": ":rewind: Retracted by <@{r}>; category moved back to gated",
    "useful": ":thumbsup: Marked useful by <@{r}>",
    "not_useful": ":thumbsdown: Marked not useful by <@{r}> ({reason})",
    "dismissed": ":twisted_rightwards_arrows: Merged into a flood card",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def can_review(agent, user: str) -> bool:
    return not (agent.s.tutor_user_ids or agent.s.admin_user_ids) or agent.s.is_tutor(user)


def get_draft(agent, draft_id: int) -> dict | None:
    return agent.db.one(
        "SELECT d.*, m.channel AS m_channel, m.ts AS m_ts, m.user_id AS m_user, m.text AS m_text, "
        "c.topic AS topic FROM drafts d LEFT JOIN messages m ON m.id = d.message_id "
        "LEFT JOIN classifications c ON c.message_id = d.message_id WHERE d.id = %s",
        (draft_id,),
    )


def claim(agent, draft_id: int, allowed=("pending",)) -> dict | None:
    """Atomically move a draft out of 'pending' so a double click cannot post twice."""
    ph = ", ".join(["%s"] * len(allowed))
    r = agent.db.one(f"UPDATE drafts SET status = 'working' WHERE id = %s AND status IN ({ph}) RETURNING id",
                     (draft_id, *allowed))
    return get_draft(agent, draft_id) if r else None


def _finish(agent, d: dict, status: str, user: str | None, **extra) -> None:
    agent.db.update("drafts", d["id"], status=status, reviewer=user, reviewed_at=now(), **extra)
    refresh_card(agent, d["id"])


def _quote(text: str, n: int = 700) -> str:
    t = (text or "(no text, screenshot attached)").strip()
    t = t if len(t) <= n else t[:n] + "…"
    return "\n".join("> " + line for line in t.splitlines())


def _btn(text: str, action: str, value, style: str | None = None) -> dict:
    b = {"type": "button", "text": {"type": "plain_text", "text": text, "emoji": True},
         "action_id": action, "value": str(value)}
    if style:
        b["style"] = style
    return b


# ---------------------------------------------------------------------------
# cards
# ---------------------------------------------------------------------------
def card_blocks(agent, d: dict) -> list[dict]:
    lvl = d["level_at_create"]
    kind = d["kind"]
    title = {
        "answer": f":speech_balloon: Answer draft · {d['category']}",
        "routing": ":signpost: Routing nudge",
        "escalation": f":raising_hand: Needs a human · {d['category']}",
    }.get(kind, kind)
    if kind != "escalation":
        title += f" · level {lvl} {LEVEL_NAMES.get(lvl, '')}"
    link = agent.permalink(d["m_channel"], d["m_ts"]) if d.get("m_channel") else ""
    where = f"<@{d['m_user']}> in <#{d['m_channel']}>" + (f" · <{link}|open message>" if link else "")
    blocks: list[dict] = [
        {"type": "header", "text": {"type": "plain_text", "text": title[:150], "emoji": True}},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*Question* · {where}\n{_quote(d['m_text'])}"}},
    ]
    if kind == "escalation":
        blocks.append({"type": "section", "text": {"type": "mrkdwn",
                       "text": "The bot never answers personal or admin questions. A tutor needs to reply."}})
    else:
        shown = d.get("final_text") or d["text"]
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": f"*Draft reply*\n{shown[:2800]}"}})
        srcs = json.loads(d["sources"] or "[]")
        if srcs:
            lines = []
            for s in srcs:
                label = s["title"][:90]
                if s.get("url"):
                    label = f"<{s['url']}|{label}>"
                lines.append(f"• {s['kind'][:-1]}: {label} · {s.get('dated') or 'undated'} · match {s.get('score')}")
            blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": "*Based on*\n" + "\n".join(lines)}})
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn",
                       "text": f"Confidence {d['confidence']:.2f} · {d.get('prompt_version') or ''} · draft #{d['id']}"}]})

    st = d["status"]
    if st in ("pending", "working"):
        if kind == "escalation":
            acts = [_btn("Take it", "tsa_take", d["id"], "primary"), _btn("I'll reply myself", "tsa_ack", d["id"])]
        elif lvl == 0:
            acts = [_btn(":thumbsup: Useful", "tsa_useful", d["id"], "primary"),
                    _btn(":thumbsdown: Not useful", "tsa_not_useful", d["id"])]
        else:
            acts = [_btn("Approve", "tsa_approve", d["id"], "primary"), _btn("Edit and post", "tsa_edit", d["id"]),
                    _btn("Reject", "tsa_reject", d["id"], "danger")]
            if kind == "answer":
                acts.append(_btn("Take it", "tsa_take", d["id"]))
        blocks.append({"type": "actions", "block_id": f"tsa_{d['id']}", "elements": acts})
        if lvl == 0 and kind != "escalation":
            blocks.append({"type": "context", "elements": [{"type": "mrkdwn",
                           "text": "Shadow mode: nothing is posted to trainees. Your marks tune the bot."}]})
    else:
        reason = dict(REJECT_REASONS).get(d.get("reject_reason") or "", d.get("reject_reason") or "")
        label = STATUS_LABEL.get(st, st).format(r=d.get("reviewer") or "", reason=reason or "no reason")
        if d.get("reviewed_at") and d.get("created_at") and st not in ("auto_posted", "expired", "dismissed"):
            mins = max(0, int((d["reviewed_at"] - d["created_at"]) / 60))
            label += f" · after {mins} min"
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": label}]})
        if st == "auto_posted":
            blocks.append({"type": "actions", "block_id": f"tsa_{d['id']}",
                           "elements": [_btn("Retract", "tsa_retract", d["id"], "danger")]})
    return blocks


def card_text(d: dict) -> str:
    return f"{d['kind']} draft #{d['id']} ({d['category']}): {(d.get('m_text') or '')[:120]}"


def send_card(agent, draft_id: int) -> None:
    d = get_draft(agent, draft_id)
    r = agent.slack.chat_postMessage(channel=agent.s.review_channel_id, text=card_text(d),
                                     blocks=card_blocks(agent, d), unfurl_links=False)
    agent.db.update("drafts", draft_id, card_channel=r.get("channel", agent.s.review_channel_id), card_ts=r["ts"])


def refresh_card(agent, draft_id: int) -> None:
    d = get_draft(agent, draft_id)
    if not d or not d.get("card_ts"):
        return
    try:
        agent.slack.chat_update(channel=d["card_channel"], ts=d["card_ts"], text=card_text(d),
                                blocks=card_blocks(agent, d))
    except Exception as e:
        log.warning("card update failed for draft %s: %s", draft_id, e)


# ---------------------------------------------------------------------------
# entry points used by the pipeline
# ---------------------------------------------------------------------------
def submit(agent, draft_id: int) -> None:
    """Send a new draft through the gate, or post it directly if its category has earned that."""
    d = get_draft(agent, draft_id)
    cat = ROUTING if d["kind"] == "routing" else d["category"]
    if d["kind"] in ("answer", "routing") and agent.policy.can_autopost(cat, d["confidence"]):
        ts = post.reply_in_thread(agent.slack, d["m_channel"], d["m_ts"], d["text"],
                                  sources=d["sources"], automatic=True)
        agent.db.update("drafts", draft_id, status="auto_posted", posted_ts=ts, reviewed_at=now())
    send_card(agent, draft_id)


def escalate(agent, msg: dict, c) -> int:
    did = agent.db.insert("drafts", {
        "message_id": msg["id"], "kind": "escalation", "category": c.category, "level_at_create": 1,
        "text": "", "sources": [], "confidence": c.category_confidence, "status": "pending",
        "model": c.model, "prompt_version": c.prompt_version, "created_at": now(),
    })
    send_card(agent, did)
    return did


# ---------------------------------------------------------------------------
# button and modal outcomes
# ---------------------------------------------------------------------------
def _save_answer(agent, d: dict, text: str, user: str, posted_ts: str, edited: bool) -> None:
    if d["kind"] != "answer" and d["kind"] != "escalation":
        return
    if d["category"] in NEVER_ANSWER:
        return  # personal matters stay out of memory
    srcs = json.loads(d["sources"] or "[]")
    if not edited and srcs and srcs[0]["kind"] == "answers" and (srcs[0].get("score") or 0) >= 0.97:
        return  # already in memory almost word for word
    url = agent.permalink(d["m_channel"], posted_ts) or agent.permalink(d["m_channel"], d["m_ts"])
    agent.memory.add_answer(question=d["m_text"] or d.get("topic") or "", answer=text, category=d["category"],
                            topic=d.get("topic") or "", by=user, url=url, draft_id=d["id"])


def approve(agent, draft_id: int, user: str) -> bool:
    d = claim(agent, draft_id)
    if not d:
        return False
    if d["level_at_create"] == 0:  # shadow cards cannot post
        agent.db.update("drafts", draft_id, status="pending")
        return False
    ts = post.reply_in_thread(agent.slack, d["m_channel"], d["m_ts"], d["text"], sources=d["sources"], approved_by=user)
    agent.policy.record(ROUTING if d["kind"] == "routing" else d["category"], "approved")
    _save_answer(agent, d, d["text"], user, ts, edited=False)
    _finish(agent, d, "approved", user, posted_ts=ts, final_text=d["text"])
    return True


def edit_and_post(agent, draft_id: int, user: str, text: str, lesson: str = "") -> bool:
    d = claim(agent, draft_id)
    if not d or not text.strip():
        if d:
            agent.db.update("drafts", draft_id, status="pending")
        return False
    ts = post.reply_in_thread(agent.slack, d["m_channel"], d["m_ts"], text.strip(), sources=d["sources"], approved_by=user)
    cat = ROUTING if d["kind"] == "routing" else d["category"]
    agent.policy.record(cat, "edited")
    if lesson.strip():
        agent.memory.add_lesson(cat, lesson, user)
    _save_answer(agent, d, text.strip(), user, ts, edited=True)
    _finish(agent, d, "edited", user, posted_ts=ts, final_text=text.strip())
    return True


def reject(agent, draft_id: int, user: str, reason: str, lesson: str = "", *, shadow: bool = False) -> bool:
    d = claim(agent, draft_id)
    if not d:
        return False
    cat = ROUTING if d["kind"] == "routing" else d["category"]
    agent.policy.record(cat, "not_useful" if shadow else "rejected")
    if lesson.strip():
        agent.memory.add_lesson(cat, lesson, user)
    _finish(agent, d, "not_useful" if shadow else "rejected", user, reject_reason=reason)
    return True


def mark_useful(agent, draft_id: int, user: str) -> bool:
    d = claim(agent, draft_id)
    if not d:
        return False
    agent.policy.record(ROUTING if d["kind"] == "routing" else d["category"], "useful")
    _finish(agent, d, "useful", user)
    return True


def take(agent, draft_id: int, user: str, text: str, save: bool = True) -> bool:
    d = claim(agent, draft_id)
    if not d:
        return False
    if not text.strip():
        agent.db.update("drafts", draft_id, status="pending")
        return False
    ts = post.reply_in_thread(agent.slack, d["m_channel"], d["m_ts"], text.strip(), approved_by=user, tutor_answer=True)
    if save:
        _save_answer(agent, {**d, "sources": "[]"}, text.strip(), user, ts, edited=True)
    _finish(agent, d, "taken", user, posted_ts=ts, final_text=text.strip())
    return True


def ack(agent, draft_id: int, user: str) -> bool:
    d = claim(agent, draft_id)
    if not d:
        return False
    _finish(agent, d, "taken", user)
    return True


def retract(agent, draft_id: int, user: str) -> bool:
    d = claim(agent, draft_id, allowed=("auto_posted",))
    if not d:
        return False
    try:
        agent.slack.chat_delete(channel=d["m_channel"], ts=d["posted_ts"])
    except Exception as e:
        log.warning("could not delete auto-post: %s", e)
    cat = ROUTING if d["kind"] == "routing" else d["category"]
    agent.policy.record(cat, "retracted")
    if agent.policy.level(cat) >= 2:
        agent.policy.set_level(cat, 1)
    _finish(agent, d, "retracted", user)
    agent.slack.chat_postMessage(channel=agent.s.review_channel_id,
                                 text=f":rewind: <@{user}> retracted an automatic {cat} reply. "
                                      f"`{cat}` is back to level 1 (gated). The trainee still needs an answer.")
    return True


def expire_old(agent) -> int:
    cutoff = now() - agent.s.draft_expiry_minutes * 60
    # Escalations wait for a human however long it takes; flood cards follow their cluster, not this.
    rows = agent.db.query("SELECT id FROM drafts WHERE status = 'pending' AND created_at < %s "
                          "AND kind NOT IN ('escalation', 'flood')", (cutoff,))
    for r in rows:
        d = claim(agent, r["id"])
        if d:
            _finish(agent, d, "expired", None)
    return len(rows)


# ---------------------------------------------------------------------------
# modals
# ---------------------------------------------------------------------------
def _text_input(block_id: str, label: str, initial: str = "", multiline: bool = True, optional: bool = False,
                hint: str = "") -> dict:
    el = {"type": "plain_text_input", "action_id": "v", "multiline": multiline}
    if initial:
        el["initial_value"] = initial[:2900]
    b = {"type": "input", "block_id": block_id, "label": {"type": "plain_text", "text": label}, "element": el,
         "optional": optional}
    if hint:
        b["hint"] = {"type": "plain_text", "text": hint}
    return b


def _modal(callback: str, title: str, submit: str, draft_id, blocks: list[dict]) -> dict:
    return {"type": "modal", "callback_id": callback, "private_metadata": str(draft_id),
            "title": {"type": "plain_text", "text": title}, "submit": {"type": "plain_text", "text": submit},
            "close": {"type": "plain_text", "text": "Cancel"}, "blocks": blocks}


LESSON_HINT = "A rule the bot should follow from now on, e.g. 'Never give deadline extensions'. Leave empty if none."


def edit_modal(d: dict) -> dict:
    return _modal("tsa_edit_submit", "Edit and post", "Post", d["id"], [
        {"type": "section", "text": {"type": "mrkdwn", "text": _quote(d["m_text"], 400)}},
        _text_input("text", "Reply", d["text"]),
        _text_input("lesson", "Lesson for the bot (optional)", optional=True, multiline=False, hint=LESSON_HINT),
    ])


def reject_modal(d: dict, shadow: bool = False) -> dict:
    opts = [{"text": {"type": "plain_text", "text": t}, "value": v} for v, t in REJECT_REASONS]
    return _modal("tsa_notuseful_submit" if shadow else "tsa_reject_submit",
                  "Not useful" if shadow else "Reject draft", "Save" if shadow else "Reject", d["id"], [
        {"type": "input", "block_id": "reason", "label": {"type": "plain_text", "text": "Reason"},
         "element": {"type": "static_select", "action_id": "v", "options": opts}},
        _text_input("lesson", "Lesson for the bot (optional)", optional=True, multiline=False, hint=LESSON_HINT),
    ])


def take_modal(d: dict) -> dict:
    blocks = [
        {"type": "section", "text": {"type": "mrkdwn", "text": _quote(d["m_text"], 400)}},
        _text_input("text", "Your answer (posted in the trainee's thread under your name)"),
    ]
    if d["category"] not in NEVER_ANSWER:
        blocks.append({"type": "input", "block_id": "save", "optional": True,
                       "label": {"type": "plain_text", "text": "Memory"},
                       "element": {"type": "checkboxes", "action_id": "v",
                                   "initial_options": [{"text": {"type": "plain_text", "text": "Save as an answer the bot can reuse"}, "value": "yes"}],
                                   "options": [{"text": {"type": "plain_text", "text": "Save as an answer the bot can reuse"}, "value": "yes"}]}})
    return _modal("tsa_take_submit", "Answer it yourself", "Post", d["id"], blocks)
