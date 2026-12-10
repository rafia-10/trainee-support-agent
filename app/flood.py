"""Flood mode: spot many trainees asking the same thing within a short window,
draft one answer for a tutor, then reply to every asker once it is approved."""
from __future__ import annotations

import json
import logging

import numpy as np

from . import post
from .config import NEVER_ANSWER, ROUTE_ONLY
from .db import cosine, now
from .policy import LEVEL_NAMES
from .retrieve import find_matches

log = logging.getLogger(__name__)


def _members(agent, cluster_id: int) -> list[dict]:
    return agent.db.query(
        "SELECT m.*, f.replied_ts FROM flood_members f JOIN messages m ON m.id = f.message_id "
        "WHERE f.cluster_id = %s ORDER BY m.created_at", (cluster_id,))


def _centroid(agent, members: list[dict]) -> np.ndarray | None:
    vecs = [agent.db.vec(m["embedding"]) for m in members if m.get("embedding") is not None]
    if not vecs:
        return None
    c = np.mean(np.stack(vecs), axis=0)
    n = np.linalg.norm(c)
    return c / n if n else c


def _askers(members: list[dict]) -> int:
    return len({m["user_id"] for m in members})


def check(agent, msg: dict, c, emb: np.ndarray) -> dict | None:
    """Attach the message to a flood cluster if it is one; card the cluster once it is big enough."""
    if c.category in ROUTE_ONLY or c.category in NEVER_ANSWER:
        return None
    s = agent.s
    since = now() - s.flood_window_minutes * 60
    # 1. join an active cluster
    best, best_sim = None, 0.0
    for cl in agent.db.query("SELECT * FROM flood_clusters WHERE updated_at >= %s AND status IN ('open','carded','approved')",
                             (since,)):
        cen = _centroid(agent, _members(agent, cl["id"]))
        if cen is None:
            continue
        sim = cosine(emb, cen)
        if sim >= s.flood_similarity and sim > best_sim:
            best, best_sim = cl, sim
    if best:
        agent.db.execute("INSERT INTO flood_members (cluster_id, message_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                         (best["id"], msg["id"]))
        agent.db.update("flood_clusters", best["id"], updated_at=now())
        return _after_join(agent, best["id"])

    # 2. or start one from recent, unclustered questions by other trainees
    rows = agent.db.query(
        "SELECT m.* FROM messages m JOIN classifications c ON c.message_id = m.id "
        "WHERE m.created_at >= %s AND m.id != %s AND m.is_top_level AND NOT m.is_tutor AND c.is_question "
        "AND m.embedding IS NOT NULL AND c.category NOT IN ('own_code', 'personal_admin') "
        "AND NOT EXISTS (SELECT 1 FROM flood_members f WHERE f.message_id = m.id)",
        (since, msg["id"]))
    similar = [r for r in rows if cosine(emb, agent.db.vec(r["embedding"])) >= s.flood_similarity]
    if not similar:
        return None
    cid = agent.db.insert("flood_clusters", {"category": c.category, "topic": c.topic, "status": "open",
                                             "created_at": now(), "updated_at": now()})
    for r in [*similar, msg]:
        agent.db.execute("INSERT INTO flood_members (cluster_id, message_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                         (cid, r["id"]))
    return _after_join(agent, cid)


def _after_join(agent, cid: int) -> dict:
    cl = agent.db.one("SELECT * FROM flood_clusters WHERE id = %s", (cid,))
    members = _members(agent, cid)
    if cl["status"] == "open" and _askers(members) >= agent.s.flood_min_askers:
        _create_card(agent, cl, members)
    elif cl["status"] == "carded":
        _supersede_drafts(agent, members)
        refresh_card(agent, cid)
    return agent.db.one("SELECT * FROM flood_clusters WHERE id = %s", (cid,))


def _supersede_drafts(agent, members: list[dict]) -> None:
    """Members' individual answer drafts are replaced by the single flood card."""
    from . import review

    ids = [m["id"] for m in members]
    ph = ", ".join(["%s"] * len(ids))
    for d in agent.db.query(f"SELECT id FROM drafts WHERE kind = 'answer' AND status = 'pending' AND message_id IN ({ph})", ids):
        if review.claim(agent, d["id"]):
            agent.db.update("drafts", d["id"], status="dismissed")
            review.refresh_card(agent, d["id"])


def _create_card(agent, cl: dict, members: list[dict]) -> None:
    # Draft one answer from memory if we can.
    cen = _centroid(agent, members)
    sample = max(members, key=lambda m: len(m["text"] or ""))
    answer, sources, model, version = "", [], None, None
    if cen is not None:
        matches = find_matches(agent.db, cen, sample["text"], match_threshold=agent.s.match_threshold,
                               facts_threshold=agent.s.facts_threshold)
        if matches:
            d = agent.llm.draft(sample["text"], matches, agent.memory.lessons_for(cl["category"]))
            model, version = d.model, d.prompt_version
            if not d.no_answer:
                by_id = {f"S{m['id']}": m for m in matches}
                answer = d.answer
                sources = [{"id": m["id"], "kind": m["kind"], "title": m["title"], "url": m.get("url"),
                            "dated": m.get("dated"), "path": m["source_path"], "score": round(m["score"], 3)}
                           for sid in d.sources_used if (m := by_id.get(sid))]
    did = agent.db.insert("drafts", {
        "flood_cluster_id": cl["id"], "kind": "flood", "category": cl["category"],
        "level_at_create": agent.policy.level(cl["category"]), "text": answer, "sources": sources,
        "confidence": 0.0, "status": "pending", "model": model, "prompt_version": version, "created_at": now(),
    })
    agent.db.update("flood_clusters", cl["id"], status="carded", updated_at=now())
    _supersede_drafts(agent, members)
    r = agent.slack.chat_postMessage(channel=agent.s.review_channel_id, text=f"Flood: {cl['topic']}",
                                     blocks=flood_blocks(agent, cl["id"]), unfurl_links=False)
    agent.db.update("drafts", did, card_channel=r.get("channel", agent.s.review_channel_id), card_ts=r["ts"])


def flood_draft(agent, cid: int) -> dict | None:
    return agent.db.one("SELECT * FROM drafts WHERE flood_cluster_id = %s AND kind = 'flood' ORDER BY id DESC", (cid,))


def flood_blocks(agent, cid: int) -> list[dict]:
    cl = agent.db.one("SELECT * FROM flood_clusters WHERE id = %s", (cid,))
    d = flood_draft(agent, cid)
    members = _members(agent, cid)
    chans = sorted({m["channel"] for m in members})
    lvl = d["level_at_create"] if d else 1
    lines = []
    for m in members[:15]:
        t = (m["text"] or "").replace("\n", " ")
        lines.append(f"• <@{m['user_id']}> in <#{m['channel']}>: {t[:120]}{'…' if len(t) > 120 else ''}"
                     + (" :white_check_mark:" if m.get("replied_ts") else ""))
    if len(members) > 15:
        lines.append(f"…and {len(members) - 15} more")
    blocks = [
        {"type": "header", "text": {"type": "plain_text", "emoji": True,
                                    "text": f":ocean: Flood · {cl['category']} · {_askers(members)} trainees · {len(chans)} channels"[:150]}},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*Topic:* {cl['topic']}\n" + "\n".join(lines)}},
    ]
    if d and d["text"]:
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": f"*One answer for everyone*\n{(d.get('final_text') or d['text'])[:2500]}"}})
        src = post.source_line(d["sources"])
        if src:
            blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": src}]})
    else:
        blocks.append({"type": "section", "text": {"type": "mrkdwn",
                       "text": "*No past answer found.* Write one official answer and the bot replies to every asker. "
                               "Consider pinning it or posting an announcement."}})
    st = cl["status"]
    if st == "carded":
        if lvl == 0:
            acts = [{"type": "button", "text": {"type": "plain_text", "text": "Dismiss"}, "action_id": "tsa_flood_dismiss", "value": str(cid)}]
            blocks.append({"type": "actions", "block_id": f"tsaf_{cid}", "elements": acts})
            blocks.append({"type": "context", "elements": [{"type": "mrkdwn",
                           "text": f"Shadow mode ({cl['category']} is level 0): the bot will not reply to anyone."}]})
        else:
            acts = []
            if d and d["text"]:
                acts.append({"type": "button", "style": "primary", "text": {"type": "plain_text", "text": "Approve and reply to all"},
                             "action_id": "tsa_flood_approve", "value": str(cid)})
            acts.append({"type": "button", "text": {"type": "plain_text", "text": "Write answer" if not (d and d["text"]) else "Edit and reply to all"},
                         "action_id": "tsa_flood_write", "value": str(cid)})
            acts.append({"type": "button", "style": "danger", "text": {"type": "plain_text", "text": "Dismiss"},
                         "action_id": "tsa_flood_dismiss", "value": str(cid)})
            blocks.append({"type": "actions", "block_id": f"tsaf_{cid}", "elements": acts})
    else:
        who = f" by <@{d['reviewer']}>" if d and d.get("reviewer") else ""
        label = {"approved": f":white_check_mark: Answered{who}. Later askers in this flood get the same answer "
                             f"({'automatically' if lvl >= 3 else 'through the gate'}).",
                 "dismissed": f":heavy_multiplication_x: Dismissed{who}"}.get(st, st)
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": label}]})
        if st == "approved" and d:
            blocks.append({"type": "section", "text": {"type": "mrkdwn",
                           "text": "*Suggested pinned post*\n```" + f":pushpin: {cl['topic']}\n{d.get('final_text') or d['text']}"[:2500] + "```"}})
    blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": f"Level {lvl} {LEVEL_NAMES.get(lvl, '')} · flood #{cid}"}]})
    return blocks


def refresh_card(agent, cid: int) -> None:
    d = flood_draft(agent, cid)
    if not d or not d.get("card_ts"):
        return
    try:
        agent.slack.chat_update(channel=d["card_channel"], ts=d["card_ts"], text="Flood update",
                                blocks=flood_blocks(agent, cid))
    except Exception as e:
        log.warning("flood card update failed: %s", e)


def reply_member(agent, cl: dict, msg: dict, *, automatic: bool = False, approved_by: str | None = None) -> None:
    d = flood_draft(agent, cl["id"])
    text = cl.get("answer") or (d and (d.get("final_text") or d["text"]))
    if not text:
        return
    ts = post.reply_in_thread(agent.slack, msg["channel"], msg["ts"], text, sources=(d or {}).get("sources") or "[]",
                              automatic=automatic, approved_by=approved_by)
    agent.db.execute("UPDATE flood_members SET replied_ts = %s WHERE cluster_id = %s AND message_id = %s",
                     (ts, cl["id"], msg["id"]))


def approve(agent, cid: int, user: str, text: str | None = None) -> int:
    """Approve the cluster's answer (optionally rewritten) and reply to every asker not yet answered."""
    r = agent.db.one("UPDATE flood_clusters SET status = 'approving' WHERE id = %s AND status = 'carded' RETURNING id", (cid,))
    if not r:
        return 0
    try:
        return _approve(agent, cid, user, text)
    except Exception:
        # Members already replied to keep their replied_ts, so a retry never answers anyone twice.
        agent.db.execute("UPDATE flood_clusters SET status = 'carded' WHERE id = %s AND status = 'approving'", (cid,))
        raise


def _approve(agent, cid: int, user: str, text: str | None) -> int:
    d = flood_draft(agent, cid)
    if d and d.get("level_at_create", 1) == 0:
        agent.db.update("flood_clusters", cid, status="carded")
        return 0
    final = (text or (d and d["text"]) or "").strip()
    if not final:
        agent.db.update("flood_clusters", cid, status="carded")
        return 0
    edited = bool(text) and d is not None and text.strip() != (d["text"] or "").strip()
    agent.db.update("flood_clusters", cid, answer=final, updated_at=now())  # stays 'approving' until all replied
    if d:
        agent.db.update("drafts", d["id"], status="edited" if edited else "approved", reviewer=user,
                        reviewed_at=now(), final_text=final)
        agent.policy.record(d["category"], "edited" if edited else "approved")
    cl = agent.db.one("SELECT * FROM flood_clusters WHERE id = %s", (cid,))
    n = 0
    for m in _members(agent, cid):
        if m.get("replied_ts"):
            continue
        already = agent.db.one(
            "SELECT posted_ts FROM drafts WHERE message_id = %s AND kind = 'answer' AND posted_ts IS NOT NULL "
            "AND status IN ('approved', 'edited', 'taken', 'auto_posted')", (m["id"],))
        if already:  # this asker already got an answer; don't reply twice
            agent.db.execute("UPDATE flood_members SET replied_ts = %s WHERE cluster_id = %s AND message_id = %s",
                             (already["posted_ts"], cid, m["id"]))
            continue
        reply_member(agent, cl, m, approved_by=user)
        n += 1
    agent.db.update("flood_clusters", cid, status="approved", updated_at=now())
    members = _members(agent, cid)
    first = members[0] if members else None
    if first:
        agent.memory.add_answer(question=first["text"], answer=final, category=cl["category"], topic=cl["topic"],
                                by=user, url=agent.permalink(first["channel"], first["ts"]), draft_id=d["id"] if d else None)
    refresh_card(agent, cid)
    return n


def dismiss(agent, cid: int, user: str) -> bool:
    r = agent.db.one("UPDATE flood_clusters SET status = 'dismissed' WHERE id = %s AND status = 'carded' RETURNING id", (cid,))
    if not r:
        return False
    d = flood_draft(agent, cid)
    if d:
        agent.db.update("drafts", d["id"], status="rejected", reviewer=user, reviewed_at=now(), reject_reason="dismissed")
    refresh_card(agent, cid)
    return True


def write_modal(agent, cid: int) -> dict:
    d = flood_draft(agent, cid)
    el = {"type": "plain_text_input", "action_id": "v", "multiline": True}
    if d and d["text"]:
        el["initial_value"] = d["text"][:2900]
    return {"type": "modal", "callback_id": "tsa_flood_submit", "private_metadata": str(cid),
            "title": {"type": "plain_text", "text": "Answer the flood"},
            "submit": {"type": "plain_text", "text": "Reply to all"},
            "close": {"type": "plain_text", "text": "Cancel"},
            "blocks": [{"type": "input", "block_id": "text", "element": el,
                        "label": {"type": "plain_text", "text": "One answer, posted in every asker's thread"}}]}
