"""Postgres-backed job queue. Slack events only save the message and enqueue;
worker threads do the model calls. Housekeeping expires drafts and posts the report."""
from __future__ import annotations

import json
import logging
import threading
import time

from . import report, review
from .db import now

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 3


def enqueue(db, kind: str, payload: dict, delay: float = 0) -> int:
    t = now()
    return db.insert("jobs", {"kind": kind, "payload": payload, "status": "queued", "attempts": 0,
                              "run_after": t + delay, "created_at": t, "updated_at": t})


_sqlite_claim_lock = threading.Lock()


def claim(db) -> dict | None:
    if db.is_pg:
        return db.one(
            "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated_at = %s WHERE id = ("
            " SELECT id FROM jobs WHERE status = 'queued' AND run_after <= %s ORDER BY id"
            " FOR UPDATE SKIP LOCKED LIMIT 1) RETURNING *", (now(), now()))
    with _sqlite_claim_lock:
        return db.one(
            "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated_at = %s WHERE id = ("
            " SELECT id FROM jobs WHERE status = 'queued' AND run_after <= %s ORDER BY id LIMIT 1) RETURNING *",
            (now(), now()))


def run_job(agent, job: dict) -> None:
    payload = json.loads(job["payload"] or "{}")
    try:
        if job["kind"] == "process_message":
            trace = agent.process_message(int(payload["message_id"]))
            log.info("processed %s", trace.get("actions"))
        else:
            raise ValueError(f"unknown job kind {job['kind']}")
        agent.db.update("jobs", job["id"], status="done", updated_at=now())
    except Exception as e:
        log.exception("job %s failed", job["id"])
        retry = job["attempts"] < MAX_ATTEMPTS
        agent.db.update("jobs", job["id"], status="queued" if retry else "failed", last_error=str(e)[:2000],
                        run_after=now() + 30 * job["attempts"], updated_at=now())


def drain(agent, limit: int = 1000) -> int:
    """Run queued jobs synchronously (tests, simulator, scripts)."""
    n = 0
    while n < limit and (job := claim(agent.db)):
        run_job(agent, job)
        n += 1
    return n


def housekeeping(agent) -> None:
    review.expire_old(agent)
    # Recover jobs stuck in 'running' after a crash.
    agent.db.execute("UPDATE jobs SET status = 'queued' WHERE status = 'running' AND updated_at < %s", (now() - 600,))
    if agent.s.review_channel_id and report.due(agent):
        report.post_morning_report(agent)


def start(agent, stop: threading.Event) -> list[threading.Thread]:
    def loop():
        while not stop.is_set():
            job = claim(agent.db)
            if job:
                run_job(agent, job)
            else:
                stop.wait(0.5)

    def hk():
        while not stop.is_set():
            try:
                housekeeping(agent)
            except Exception:
                log.exception("housekeeping failed")
            stop.wait(60)

    threads = [threading.Thread(target=loop, name=f"worker-{i}", daemon=True) for i in range(agent.s.worker_threads)]
    threads.append(threading.Thread(target=hk, name="housekeeping", daemon=True))
    for t in threads:
        t.start()
    return threads
