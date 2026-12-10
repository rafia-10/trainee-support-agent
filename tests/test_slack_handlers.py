"""Drive the real Bolt listeners with synthetic Slack payloads."""
import json
from urllib.parse import urlencode

from slack_bolt.request import BoltRequest

from app import worker
from app.main import build_app

from .conftest import event


def bolt(agent):
    from slack_bolt.authorization import AuthorizeResult

    auth = lambda **kw: AuthorizeResult(enterprise_id=None, team_id="T1", bot_token="xoxb-test",
                                        bot_user_id="UBOT", bot_id="B1")
    return build_app(agent, authorize=auth, request_verification_enabled=False, process_before_response=True)


def dispatch(app, payload: dict):
    body = urlencode({"payload": json.dumps(payload)})
    return app.dispatch(BoltRequest(body=body, headers={"content-type": ["application/x-www-form-urlencoded"]}))


def event_req(app, ev: dict):
    body = json.dumps({"type": "event_callback", "team_id": "T1", "api_app_id": "A1", "event": ev,
                       "event_id": "Ev1", "event_time": 1})
    return app.dispatch(BoltRequest(body=body, headers={"content-type": ["application/json"]}))


def test_event_then_approve_button_then_edit_modal(make_agent):
    agent, slack = make_agent(level=1)
    app = bolt(agent)
    r = event_req(app, event("C_LOG", "when is the week 2 assignment due?"))
    assert r.status == 200
    worker.drain(agent)
    [d] = agent.db.query("SELECT * FROM drafts")

    base = {"type": "block_actions", "team": {"id": "T1"}, "user": {"id": "UTUTOR"}, "api_app_id": "A1",
            "token": "t", "trigger_id": "tr1", "channel": {"id": "C_REVIEW"}, "container": {}}
    r = dispatch(app, {**base, "actions": [{"action_id": "tsa_approve", "value": str(d["id"]), "type": "button",
                                            "block_id": "b", "action_ts": "1"}]})
    assert r.status == 200
    assert agent.db.one("SELECT status FROM drafts WHERE id = %s", (d["id"],))["status"] == "approved"
    assert len(slack.replies()) == 1

    # second trainee question -> edit via modal submission
    event_req(app, event("C_LOG", "When is the week 2 assignment due??", user="U2"))
    worker.drain(agent)
    d2 = agent.db.query("SELECT * FROM drafts ORDER BY id")[-1]
    view = {"callback_id": "tsa_edit_submit", "private_metadata": str(d2["id"]), "id": "V1", "type": "modal",
            "state": {"values": {"text": {"v": {"type": "plain_text_input", "value": "Due Fri 18 Dec, 23:59 UTC."}},
                                 "lesson": {"v": {"type": "plain_text_input", "value": "Always give the timezone"}}}}}
    r = dispatch(app, {"type": "view_submission", "team": {"id": "T1"}, "user": {"id": "UTUTOR"},
                       "api_app_id": "A1", "token": "t", "trigger_id": "tr2", "view": view})
    assert r.status == 200
    d2 = agent.db.one("SELECT * FROM drafts WHERE id = %s", (d2["id"],))
    assert d2["status"] == "edited" and d2["final_text"] == "Due Fri 18 Dec, 23:59 UTC."
    assert "Always give the timezone" in agent.memory.lessons_for("logistics")


def test_non_tutor_cannot_approve(make_agent, monkeypatch):
    agent, slack = make_agent(level=1)
    app = bolt(agent)
    event_req(app, event("C_LOG", "when is the week 2 assignment due?"))
    worker.drain(agent)
    [d] = agent.db.query("SELECT * FROM drafts")
    sent = []
    from slack_sdk import WebClient

    monkeypatch.setattr(WebClient, "chat_postEphemeral", lambda self, **kw: sent.append(kw))
    dispatch(app, {"type": "block_actions", "team": {"id": "T1"}, "user": {"id": "URANDOM"}, "api_app_id": "A1",
                   "token": "t", "trigger_id": "tr", "channel": {"id": "C_REVIEW"}, "container": {},
                   "actions": [{"action_id": "tsa_approve", "value": str(d["id"]), "type": "button",
                                "block_id": "b", "action_ts": "1"}]})
    assert agent.db.one("SELECT status FROM drafts")["status"] == "pending"
    assert sent and "Only tutors" in sent[0]["text"]
