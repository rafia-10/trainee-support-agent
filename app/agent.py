"""The Trainee Support agent: wires the parts together and runs the per-question pipeline.

read -> classify -> route -> flood check -> find past answers -> draft -> tutor gate
"""
from __future__ import annotations

import json
import logging
import urllib.request

import numpy as np

from . import flood, review
from .config import NEVER_ANSWER, ROUTE_ONLY, ROUTING, Settings
from .db import Database, now
from .embeddings import get_embedder
from .llm import Classification, build_llm
from .memory import Memory
from .policy import Policy
from .retrieve import find_matches

log = logging.getLogger(__name__)
MAX_IMAGE_BYTES = 4_500_000


class Agent:
    def __init__(self, settings: Settings, db: Database, slack, *, llm=None, embedder=None, memory=None):
        self.s = settings
        self.db = db
        self.slack = slack
        self.embedder = embedder or get_embedder(settings.embedder, settings.embed_model)
        db.migrate(self.embedder.dim)
        fp = f"{self.embedder.name}:{self.embedder.dim}"
        stored = db.kv_get("embedder")
        if stored and stored != fp:
            raise RuntimeError(
                f"Embedder changed ({stored} -> {fp}). Run: python -m scripts.reindex --reset-vectors")
        db.kv_set("embedder", fp)
        self.memory = memory or Memory(settings.memory_dir, db, self.embedder, settings.memory_git_commit)
        self.llm = llm or build_llm(settings, self.memory)
        self.policy = Policy(db, settings)
        self._names: dict[str, str] = {}
        self._ids: dict[str, str] = {}

    # ---------- Slack lookups ----------
    def channel_name(self, cid: str) -> str:
        if cid in self._names:
            return self._names[cid]
        ch = self.memory.channel_by_id(cid)
        name = ch.name if ch else None
        if not name:
            try:
                name = self.slack.conversations_info(channel=cid)["channel"]["name"]
            except Exception:
                name = cid
        self._names[cid] = name
        return name

    def channel_id(self, name: str) -> str | None:
        name = name.lstrip("#")
        if name in self._ids:
            return self._ids[name]
        ch = self.memory.channel_by_name(name)
        if ch and ch.id:
            self._ids[name] = ch.id
            return ch.id
        try:
            cursor = None
            while True:
                r = self.slack.conversations_list(types="public_channel,private_channel", limit=1000,
                                                  exclude_archived=True, cursor=cursor)
                for c in r["channels"]:
                    self._ids[c["name"]] = c["id"]
                    self._names[c["id"]] = c["name"]
                cursor = (r.get("response_metadata") or {}).get("next_cursor")
                if not cursor:
                    break
        except Exception as e:
            log.warning("conversations_list failed: %s", e)
        return self._ids.get(name)

    def permalink(self, channel: str, ts: str) -> str:
        try:
            return self.slack.chat_getPermalink(channel=channel, message_ts=ts)["permalink"]
        except Exception:
            return ""

    def images(self, msg: dict) -> list[tuple[str, bytes]]:
        """Download image attachments (setup errors often arrive as screenshots)."""
        out = []
        for f in json.loads(msg.get("files_json") or "[]"):
            mime = f.get("mimetype", "")
            url = f.get("url_private")
            if not url or mime not in ("image/png", "image/jpeg", "image/gif", "image/webp"):
                continue
            if f.get("size", 0) > MAX_IMAGE_BYTES:
                continue
            try:
                req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.s.slack_bot_token}"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = r.read(MAX_IMAGE_BYTES + 1)
                if len(data) <= MAX_IMAGE_BYTES:
                    out.append((mime, data))
            except Exception as e:
                log.warning("image download failed: %s", e)
        return out[:3]

    def embed(self, text: str) -> np.ndarray:
        return self.embedder.embed([text])[0]

    # ---------- ingest ----------
    def record_message(self, event: dict, *, is_tutor: bool) -> int | None:
        """Save a message; returns its id, or None if seen before (Slack retries events)."""
        ts = event["ts"]
        thread_ts = event.get("thread_ts")
        existing = self.db.one("SELECT id FROM messages WHERE channel = %s AND ts = %s", (event["channel"], ts))
        if existing:
            return None
        files = [{k: f.get(k) for k in ("id", "name", "mimetype", "url_private", "size")}
                 for f in event.get("files") or []]
        return self.db.insert("messages", {
            "channel": event["channel"], "ts": ts, "thread_ts": thread_ts, "user_id": event.get("user"),
            "text": event.get("text") or "", "files_json": files, "is_tutor": is_tutor,
            "is_top_level": not thread_ts or thread_ts == ts, "created_at": float(ts),
        })

    # ---------- pipeline ----------
    def process_message(self, message_id: int) -> dict:
        """Run one trainee message through the pipeline. Returns a small trace for logs/tests."""
        trace: dict = {"message_id": message_id, "actions": []}
        msg = self.db.one("SELECT * FROM messages WHERE id = %s", (message_id,))
        if not msg or msg["is_tutor"] or not msg["is_top_level"]:
            return trace
        if self.policy.paused():
            trace["actions"].append("paused")
            return trace
        prev = self.db.one("SELECT * FROM classifications WHERE message_id = %s", (message_id,))
        if prev and (self.db.one("SELECT id FROM drafts WHERE message_id = %s", (message_id,))
                     or self.db.one("SELECT cluster_id FROM flood_members WHERE message_id = %s", (message_id,))):
            trace["actions"].append("already_processed")
            return trace

        text = (msg["text"] or "").strip()
        has_files = msg["files_json"] not in ("[]", "", None)
        if not text and not has_files:
            return trace
        cname = self.channel_name(msg["channel"])
        if prev:
            # A retry after a failure further down (e.g. the drafter timed out): reuse the
            # classification instead of skipping the question or paying for it twice.
            c = Classification(
                is_question=bool(prev["is_question"]), question_confidence=prev["question_confidence"],
                category=prev["category"], category_confidence=prev["category_confidence"], topic=prev["topic"],
                suggested_channel=prev["suggested_channel"], channel_confidence=prev["channel_confidence"],
                fits_multiple=bool(prev["fits_multiple"]), model=prev["model"] or "",
                prompt_version=prev["prompt_version"] or "")
            target = self._route_target(msg, c, cname) if c.is_question else None
        else:
            c = self.llm.classify(text or "(a screenshot with no text)", cname, self.memory.channel_guide_text())
            target = self._route_target(msg, c, cname) if c.is_question else None
            self.db.insert("classifications", {
                "message_id": message_id, "is_question": c.is_question, "question_confidence": c.question_confidence,
                "category": c.category, "category_confidence": c.category_confidence, "topic": c.topic,
                "suggested_channel": c.suggested_channel, "channel_confidence": c.channel_confidence,
                "fits_multiple": c.fits_multiple, "misplaced_target": target[0] if target else None,
                "model": c.model, "prompt_version": c.prompt_version, "created_at": now(),
            })
        trace["classification"] = c.__dict__
        if not c.is_question or c.question_confidence < self.s.question_min_confidence:
            trace["actions"].append("not_a_question")
            return trace

        emb = self.embed(text or c.topic)
        self.db.update("messages", message_id, embedding=emb)

        # Personal / admin: a human only.
        if c.category in NEVER_ANSWER:
            did = review.escalate(self, msg, c)
            trace["actions"].append(f"escalated:{did}")
            return trace
        # Own code / concepts: routing only.
        if c.category in ROUTE_ONLY:
            trace["actions"].append("route_only")
            self._route(msg, c, target, trace)
            return trace

        # Flood check: many askers, one answer in each asker's thread.
        cluster = flood.check(self, msg, c, emb)
        if cluster:
            trace["actions"].append(f"flood:{cluster['id']}:{cluster['status']}")
            if cluster["status"] == "carded":
                return trace  # the flood card will answer this asker too
            if cluster["status"] == "approved" and cluster.get("answer") and self.policy.flood_autopost(c.category):
                flood.reply_member(self, cluster, msg, automatic=True)
                trace["actions"].append("flood_autoreply")
                return trace

        # Find close past answers and facts, then draft.
        did = self._draft_answer(msg, c, emb, text, has_files, target, trace)
        if did:
            trace["actions"].append(f"answer_draft:{did}")
        else:
            # No answer to offer: at least get it in front of the right tutor.
            self._route(msg, c, target, trace)
        return trace

    def _draft_answer(self, msg, c, emb, text, has_files, target, trace) -> int | None:
        matches = find_matches(self.db, emb, text or c.topic, match_threshold=self.s.match_threshold,
                               facts_threshold=self.s.facts_threshold)
        trace["matches"] = [(m["kind"], m["title"], round(m["score"], 3)) for m in matches]
        if not matches:
            trace["actions"].append("no_match")
            return None
        imgs = self.images(msg) if (has_files and c.category == "setup") else None
        d = self.llm.draft(text or "(see screenshot)", matches, self.memory.lessons_for(c.category), imgs)
        if d.no_answer:
            trace["actions"].append(f"no_draft:{d.reason}")
            return None
        by_id = {f"S{m['id']}": m for m in matches}
        sources = [{"id": m["id"], "kind": m["kind"], "title": m["title"], "url": m.get("url"),
                    "dated": m.get("dated"), "path": m["source_path"], "score": round(m["score"], 3)}
                   for sid in d.sources_used if (m := by_id.get(sid))]
        answer = d.answer
        if target:  # answered here, but teach where it belongs next time (one reply, not two)
            answer += f"\n\n_Tip: questions like this go in <#{target[0]}>, where the right tutor sees them first._"
        did = self.db.insert("drafts", {
            "message_id": msg["id"], "kind": "answer", "category": c.category,
            "level_at_create": self.policy.level(c.category), "text": answer, "sources": sources,
            "confidence": d.confidence, "target_channel": target[0] if target else None, "status": "pending",
            "model": d.model, "prompt_version": d.prompt_version, "created_at": now(),
        })
        review.submit(self, did)
        return did

    def _route_target(self, msg: dict, c, cname: str) -> tuple[str, object] | None:
        """(channel id, guide entry) if the question confidently belongs in another guide channel."""
        if not c.suggested_channel or c.fits_multiple or c.channel_confidence < self.s.routing_min_confidence:
            return None
        if c.suggested_channel.lower() == cname.lower():
            return None
        target = self.memory.channel_by_name(c.suggested_channel)
        if not target:
            return None  # only route to channels in the agreed guide
        tid = self.channel_id(target.name)
        if not tid or tid == msg["channel"]:
            return None
        return tid, target

    def _route(self, msg: dict, c, target, trace: dict) -> int | None:
        if not target:
            return None
        tid, ch = target
        why = f" ({ch.belongs.rstrip('.')})" if ch.belongs else ""
        text = (f"Hi <@{msg['user_id']}>! This fits better in <#{tid}>{why}. "
                f"Could you post it there? That's where the right tutor will see it.")
        did = self.db.insert("drafts", {
            "message_id": msg["id"], "kind": "routing", "category": ROUTING,
            "level_at_create": self.policy.level(ROUTING), "text": text, "sources": [],
            "confidence": c.channel_confidence, "target_channel": tid, "status": "pending",
            "model": c.model, "prompt_version": c.prompt_version, "created_at": now(),
        })
        review.submit(self, did)
        trace["actions"].append(f"routing_draft:{did}")
        return did
