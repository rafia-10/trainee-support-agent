import json

from app import commands, flood, ingest, report, review, worker
from app.db import now

from .conftest import event


def run(agent, ev):
    out = ingest.handle_event(agent, ev)
    worker.drain(agent)
    return out


def drafts(agent, kind=None):
    rows = agent.db.query("SELECT * FROM drafts ORDER BY id")
    return [r for r in rows if kind is None or r["kind"] == kind]


def test_ingest_filters(make_agent):
    agent, slack = make_agent()
    assert ingest.handle_event(agent, event("C_OTHER", "hi?")) == "unwatched_channel"
    assert ingest.handle_event(agent, event("C_LOG", "x", bot_id="B1")) == "ignored_subtype"
    assert ingest.handle_event(agent, event("C_LOG", "When is it due?", user="UTUTOR")) == "tutor_saved"
    e = event("C_LOG", "When is it due?")
    assert ingest.handle_event(agent, e) == "queued"
    assert ingest.handle_event(agent, e) == "duplicate"  # Slack retry
    reply = event("C_LOG", "still not working", thread_ts="123.456")
    assert ingest.handle_event(agent, reply) == "thread_reply_saved"


def test_repeat_question_gets_gated_draft_then_approved(make_agent):
    agent, slack = make_agent(level=1)
    ev = event("C_LOG", "when is the week 2 assignment due?")
    run(agent, ev)
    [d] = drafts(agent, "answer")
    assert d["status"] == "pending" and d["category"] == "logistics"
    assert "18 December" in d["text"]
    assert not slack.replies(), "nothing reaches a trainee before a tutor clicks"
    card = slack.in_channel("C_REVIEW")[0]
    actions = [e["action_id"] for b in card["blocks"] if b["type"] == "actions" for e in b["elements"]]
    assert actions == ["tsa_approve", "tsa_edit", "tsa_reject", "tsa_take"]

    assert review.approve(agent, d["id"], "UTUTOR")
    assert not review.approve(agent, d["id"], "UTUTOR2"), "double click must not post twice"
    [r] = slack.replies()
    assert r["channel"] == "C_LOG" and r["thread_ts"] == ev["ts"]
    assert "See:" in r["text"] and "earlier answer" in r["text"]
    d = drafts(agent, "answer")[0]
    assert d["status"] == "approved" and d["reviewer"] == "UTUTOR"
    stats = {c["name"]: c for c in agent.policy.stats()}
    assert stats["logistics"]["approved"] == 1


def test_shadow_mode_never_posts(make_agent):
    agent, slack = make_agent(level=0)
    run(agent, event("C_LOG", "when is the week 2 assignment due?"))
    [d] = drafts(agent, "answer")
    card = slack.in_channel("C_REVIEW")[0]
    actions = [e["action_id"] for b in card["blocks"] if b["type"] == "actions" for e in b["elements"]]
    assert actions == ["tsa_useful", "tsa_not_useful"]
    assert not review.approve(agent, d["id"], "UTUTOR")
    assert review.mark_useful(agent, d["id"], "UTUTOR")
    assert not slack.replies()


def test_edit_saves_answer_and_lesson(make_agent):
    agent, slack = make_agent(level=1)
    run(agent, event("C_SETUP", "pip install torch fails: no matching distribution found"))
    [d] = drafts(agent, "answer")
    assert d["category"] == "setup"
    ok = review.edit_and_post(agent, d["id"], "UTUTOR", "Use Python 3.11 (torch has no 3.13 wheel yet).",
                              lesson="Mention the Python version check first for torch install errors")
    assert ok
    lessons = (agent.memory.root / "lessons" / "setup.md").read_text()
    assert "Python version check" in lessons and "<@UTUTOR>" in lessons
    saved = list((agent.memory.root / "answers" / "setup").glob(f"*-{d['id']}.md"))
    assert saved and "Python 3.11 (torch" in saved[0].read_text()
    assert "Python version check" in agent.memory.lessons_for("setup")
    # the new answer is indexed immediately
    n = agent.db.one("SELECT COUNT(*) AS n FROM memory_chunks WHERE source_path LIKE %s", (f"%-{d['id']}.md",))["n"]
    assert n == 1


def test_reject_and_take(make_agent):
    agent, slack = make_agent(level=1)
    run(agent, event("C_LOG", "when is the week 2 assignment due?"))
    [d] = drafts(agent, "answer")
    assert review.reject(agent, d["id"], "UTUTOR", "outdated", "The week 2 deadline moved to 20 Dec")
    assert drafts(agent)[0]["status"] == "rejected"
    assert "20 Dec" in agent.memory.lessons_for("logistics")
    assert not slack.replies()

    run(agent, event("C_SETUP", "pip install torch fails with no matching distribution, any idea?", user="UTRAINEE2"))
    d2 = drafts(agent, "answer")[-1]
    assert review.take(agent, d2["id"], "UTUTOR", "Check `python --version`; you need 3.11.")
    [r] = slack.replies()
    assert "Answer from <@UTUTOR>" in json.dumps(r["blocks"])


def test_routing_nudge_for_wrong_channel(make_agent):
    agent, slack = make_agent(level=1)
    run(agent, event("C_LOG", "my api key returns 401 when I call the model, what should I do?"))
    [r] = drafts(agent, "routing")
    assert r["target_channel"] == "C_SETUP"
    assert "<#C_SETUP>" in r["text"]
    assert review.approve(agent, r["id"], "UTUTOR")
    assert "<#C_SETUP>" in slack.replies()[0]["text"]


def test_own_code_routes_only_and_admin_escalates(make_agent):
    agent, slack = make_agent(level=1)
    run(agent, event("C_CONCEPTS", "why does my model overfit after epoch 3?"))
    assert not drafts(agent, "answer")
    run(agent, event("C_LOG", "can I get an extension on the week 2 assignment? I was sick"))
    [e] = drafts(agent, "escalation")
    assert e["category"] == "personal_admin"
    card = slack.in_channel("C_REVIEW")[-1]
    assert "never answers personal" in json.dumps(card["blocks"])
    assert not drafts(agent, "answer"), "admin questions never get a drafted answer"
    # cannot be promoted to automatic
    msg = commands.handle(agent, "UTUTOR", "level personal_admin 2")
    assert "never answered automatically" in msg


def test_trusted_category_autoposts_and_retract_demotes(make_agent):
    agent, slack = make_agent(level=1, auto_post_min_confidence=0.5)
    agent.policy.set_level("logistics", 2)
    run(agent, event("C_LOG", "when is the week 2 assignment due?"))
    [d] = drafts(agent, "answer")
    assert d["status"] == "auto_posted"
    [r] = slack.replies()
    assert "automatic answer" in json.dumps(r["blocks"])
    assert review.retract(agent, d["id"], "UTUTOR")
    assert slack.deleted == [("C_LOG", r["ts"])]
    assert agent.policy.level("logistics") == 1


def test_kill_switch(make_agent):
    agent, slack = make_agent(level=1)
    assert "paused" in commands.handle(agent, "UTUTOR", "pause")
    run(agent, event("C_LOG", "when is the week 2 assignment due?"))
    assert not drafts(agent) and not slack.posts
    commands.handle(agent, "UTUTOR", "resume")
    assert not agent.policy.paused()
    assert commands.handle(agent, "USTRANGER", "pause") == "Only tutors can use /support."


def test_flood_mode_one_answer_for_everyone(make_agent):
    agent, slack = make_agent(level=1, flood_min_askers=3)
    evs = [event("C_LOG", "when is the week 2 assignment due?", user="UA"),
           event("C_ASSIGN", "When is the week 2 assignment due??", user="UB"),
           event("C_SETUP", "hey, when is the week 2 assignment due?", user="UC")]
    for e in evs:
        run(agent, e)
    [cl] = agent.db.query("SELECT * FROM flood_clusters")
    assert cl["status"] == "carded"
    # individual drafts were merged into the flood card
    assert all(d["status"] in ("dismissed",) for d in drafts(agent, "answer"))
    fcard = [p for p in slack.in_channel("C_REVIEW") if p["text"].startswith("Flood")][0]
    assert "3 trainees" in json.dumps(fcard["blocks"])
    # a fourth asker joins the carded flood, no separate draft
    run(agent, event("C_LOG", "when is the week 2 assignment due? :(", user="UD"))
    assert len(agent.db.query("SELECT * FROM flood_members")) == 4
    n = flood.approve(agent, cl["id"], "UTUTOR")
    assert n == 4 and len(slack.replies()) == 4
    assert {r["thread_ts"] for r in slack.replies()} >= {e["ts"] for e in evs}
    assert flood.approve(agent, cl["id"], "UTUTOR") == 0


def test_flood_autoreply_at_level_3(make_agent):
    agent, slack = make_agent(level=1, flood_min_askers=2)
    agent.policy.set_level("logistics", 3)
    run(agent, event("C_LOG", "when is the week 2 assignment due?", user="UA"))
    run(agent, event("C_LOG", "when is the week 2 assignment due??", user="UB"))
    [cl] = agent.db.query("SELECT * FROM flood_clusters")
    flood.approve(agent, cl["id"], "UTUTOR")
    before = len(slack.replies())
    run(agent, event("C_ASSIGN", "When is the week 2 assignment due", user="UC"))
    assert len(slack.replies()) == before + 1
    assert "automatic answer" in json.dumps(slack.replies()[-1]["blocks"])


def test_expiry_and_report(make_agent):
    agent, slack = make_agent(level=1, draft_expiry_minutes=0)
    run(agent, event("C_LOG", "when is the week 2 assignment due?"))
    run(agent, event("C_LOG", "my api key returns 401 when I call the model, what should I do?", user="U2"))
    run(agent, event("C_LOG", "thanks!", user="U3"))
    agent.db.execute("UPDATE drafts SET created_at = %s", (now() - 10,))
    assert review.expire_old(agent) >= 2
    st = report.collect(agent)
    assert st["questions"] == 2 and st["repeats"] == 1 and st["wrong_channel"] == 1
    text = report.render(st)
    assert "Questions: *2*" in text and "wrong channel" in text


def test_not_a_question_ignored(make_agent):
    agent, slack = make_agent()
    run(agent, event("C_LOG", "+1"))
    run(agent, event("C_LOG", "thanks everyone, see you tomorrow"))
    assert not drafts(agent) and not slack.posts


def test_channel_guide_parse(make_agent):
    agent, _ = make_agent()
    chans = {c.name: c for c in agent.memory.channels()}
    assert chans["setup-help"].id == "C_SETUP"
    assert "pip install fails" in chans["setup-help"].examples


def test_example_seed_files_are_never_indexed(make_agent):
    agent, _ = make_agent()
    p = agent.memory.root / "facts" / "placeholder.md"
    p.write_text("<!-- EXAMPLE: replace -->\n# X\n\n## Deadline\nDue <date>\n")
    agent.memory.reindex()
    assert agent.memory.example_markers() == ["facts/placeholder.md"]
    assert not agent.db.query("SELECT id FROM memory_chunks WHERE source_path = %s", ("facts/placeholder.md",))


def test_misplaced_question_with_answer_gets_one_reply(make_agent):
    agent, slack = make_agent(level=1)
    run(agent, event("C_SETUP", "when is the week 2 assignment due?"))
    assert not drafts(agent, "routing"), "no separate nudge when the bot can answer"
    [d] = drafts(agent, "answer")
    assert "<#C_LOG>" in d["text"] and "Tip:" in d["text"]
    review.approve(agent, d["id"], "UTUTOR")
    assert len(slack.replies()) == 1
    assert report.collect(agent)["wrong_channel"] == 1


def test_flood_does_not_answer_twice(make_agent):
    agent, slack = make_agent(level=1, flood_min_askers=3)
    run(agent, event("C_LOG", "when is the week 2 assignment due?", user="UA"))
    [d] = drafts(agent, "answer")
    review.approve(agent, d["id"], "UTUTOR")          # UA answered individually
    run(agent, event("C_LOG", "when is the week 2 assignment due??", user="UB"))
    run(agent, event("C_LOG", "When is the week 2 assignment due?", user="UC"))
    [cl] = agent.db.query("SELECT * FROM flood_clusters")
    assert cl["status"] == "carded"
    assert flood.approve(agent, cl["id"], "UTUTOR") == 2
    by_thread = {}
    for r in slack.replies():
        by_thread[r["thread_ts"]] = by_thread.get(r["thread_ts"], 0) + 1
    assert set(by_thread.values()) == {1}, "each asker gets exactly one answer"


def test_retry_after_drafter_failure_still_drafts(make_agent):
    """A transient model error after classification must not lose the question on retry."""
    agent, slack = make_agent(level=1)
    real_draft = agent.llm.draft
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("overloaded")
        return real_draft(*a, **kw)

    agent.llm.draft = flaky
    real_classify, classified = agent.llm.classify, []
    agent.llm.classify = lambda *a, **kw: classified.append(1) or real_classify(*a, **kw)
    ingest.handle_event(agent, event("C_LOG", "when is the week 2 assignment due?"))
    worker.drain(agent)  # first attempt fails, job goes back to the queue with a delay
    assert not drafts(agent, "answer")
    agent.db.execute("UPDATE jobs SET run_after = 0")
    worker.drain(agent)
    [d] = drafts(agent, "answer")
    assert d["status"] == "pending" and len(classified) == 1, "retry reuses the classification"
    agent.db.execute("UPDATE jobs SET status = 'queued', run_after = 0")
    worker.drain(agent)  # a duplicate job does not draft twice
    assert len(drafts(agent, "answer")) == 1


def test_expiry_leaves_flood_cards_alone(make_agent):
    agent, slack = make_agent(level=1, flood_min_askers=2, draft_expiry_minutes=0)
    run(agent, event("C_LOG", "when is the week 2 assignment due?", user="UA"))
    run(agent, event("C_LOG", "when is the week 2 assignment due??", user="UB"))
    agent.db.execute("UPDATE drafts SET created_at = %s", (now() - 10,))
    review.expire_old(agent)
    [fd] = drafts(agent, "flood")
    assert fd["status"] == "pending"
    [cl] = agent.db.query("SELECT * FROM flood_clusters")
    assert flood.approve(agent, cl["id"], "UTUTOR") == 2


def test_admins_only_still_locks_review(make_agent):
    agent, slack = make_agent(tutor_user_ids=[], admin_user_ids=["UADMIN"])
    assert review.can_review(agent, "UADMIN") and not review.can_review(agent, "URANDOM")
    assert commands.handle(agent, "URANDOM", "pause").startswith("Only tutors")


def test_morning_report_retries_after_a_failed_post(make_agent):
    agent, slack = make_agent(report_hour=0)
    real = slack.chat_postMessage
    slack.chat_postMessage = lambda **kw: (_ for _ in ()).throw(ConnectionError("offline"))
    try:
        worker.housekeeping(agent)
    except ConnectionError:
        pass
    assert report.due(agent), "a failed post must not count as today's report"
    slack.chat_postMessage = real
    worker.housekeeping(agent)
    assert not report.due(agent) and any("Morning report" in p["text"] for p in slack.in_channel("C_REVIEW"))
