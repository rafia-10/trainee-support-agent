"""Slack Bolt app: message events, tutor buttons and modals, the /support command.

Dev:  python -m app.main               (Socket Mode, needs SLACK_APP_TOKEN)
Prod: gunicorn -w 1 --threads 8 -b 0.0.0.0:3000 'app.main:create_flask_app()'   (Events API over HTTPS)
"""
from __future__ import annotations

import logging
import sys
import threading

from slack_bolt import App

from . import commands, flood, ingest, review, worker
from .agent import Agent
from .config import Settings
from .db import Database

log = logging.getLogger("tsa")


def _val(view: dict, block: str):
    v = view["state"]["values"].get(block, {}).get("v", {})
    if v.get("type") == "static_select":
        return (v.get("selected_option") or {}).get("value")
    if v.get("type") == "checkboxes":
        return [o["value"] for o in v.get("selected_options") or []]
    return v.get("value") or ""


def build_agent(settings: Settings | None = None, slack_client=None) -> Agent:
    s = settings or Settings.from_env()
    missing = [k for k in ("slack_bot_token", "review_channel_id") if not getattr(s, k)]
    if not s.watched_channel_ids:
        missing.append("watched_channel_ids")
    if s.llm == "anthropic" and not (s.anthropic_api_key or s.anthropic_auth_token):
        missing.append("anthropic_api_key (or ANTHROPIC_AUTH_TOKEN for a gateway such as OpenRouter)")
    if not s.slack_app_token and not s.slack_signing_secret:
        missing.append("slack_signing_secret")  # HTTP mode: needed to verify requests come from Slack
    if s.env == "prod" and not (s.tutor_user_ids or s.admin_user_ids):
        missing.append("tutor_user_ids")  # otherwise anyone in #tutor-review could approve drafts
    if s.env == "prod" and s.llm != "anthropic":
        sys.exit("LLM must be 'anthropic' in prod; the 'fake' heuristics are for tests and demos only.")
    if missing:
        sys.exit(f"Missing settings: {', '.join(m.upper() for m in missing)} (see .env.example)")
    if slack_client is None:
        from slack_sdk import WebClient

        slack_client = WebClient(token=s.slack_bot_token)
    agent = Agent(s, Database(s.database_url), slack_client)
    leftovers = agent.memory.example_markers()
    if leftovers:
        msg = f"memory files still contain seed EXAMPLE text and are NOT indexed: {', '.join(leftovers)}"
        if s.env == "prod":
            sys.exit(msg + ". Replace them before running in prod.")
        log.warning(msg)
    log.info("memory index: %s", agent.memory.reindex())
    return agent


def build_app(agent: Agent, **app_kwargs) -> App:
    s = agent.s
    if "authorize" not in app_kwargs:  # tests pass their own authorize to stay offline
        app_kwargs["token"] = s.slack_bot_token
    app = App(signing_secret=s.slack_signing_secret or None, **app_kwargs)

    def guard(body, client) -> str | None:
        user = body["user"]["id"]
        if review.can_review(agent, user):
            return user
        ch = (body.get("channel") or {}).get("id") or s.review_channel_id
        client.chat_postEphemeral(channel=ch, user=user, text="Only tutors can review drafts.")
        return None

    def gone(body, client):
        ch = (body.get("channel") or {}).get("id") or s.review_channel_id
        client.chat_postEphemeral(channel=ch, user=body["user"]["id"], text="Someone already handled this one.")

    # ---------- messages ----------
    @app.event("message")
    def on_message(event, logger):
        outcome = ingest.handle_event(agent, event)
        logger.debug("message %s: %s", event.get("ts"), outcome)

    # ---------- buttons ----------
    def draft_id(body) -> int:
        return int(body["actions"][0]["value"])

    @app.action("tsa_approve")
    def on_approve(ack, body, client):
        ack()
        if (u := guard(body, client)) and not review.approve(agent, draft_id(body), u):
            gone(body, client)

    @app.action("tsa_useful")
    def on_useful(ack, body, client):
        ack()
        if (u := guard(body, client)) and not review.mark_useful(agent, draft_id(body), u):
            gone(body, client)

    @app.action("tsa_ack")
    def on_ack(ack, body, client):
        ack()
        if (u := guard(body, client)) and not review.ack(agent, draft_id(body), u):
            gone(body, client)

    @app.action("tsa_retract")
    def on_retract(ack, body, client):
        ack()
        if (u := guard(body, client)) and not review.retract(agent, draft_id(body), u):
            gone(body, client)

    def open_modal(body, client, builder):
        if not guard(body, client):
            return
        d = review.get_draft(agent, draft_id(body))
        if not d or d["status"] != "pending":
            return gone(body, client)
        client.views_open(trigger_id=body["trigger_id"], view=builder(d))

    @app.action("tsa_edit")
    def on_edit(ack, body, client):
        ack()
        open_modal(body, client, review.edit_modal)

    @app.action("tsa_reject")
    def on_reject(ack, body, client):
        ack()
        open_modal(body, client, review.reject_modal)

    @app.action("tsa_not_useful")
    def on_not_useful(ack, body, client):
        ack()
        open_modal(body, client, lambda d: review.reject_modal(d, shadow=True))

    @app.action("tsa_take")
    def on_take(ack, body, client):
        ack()
        open_modal(body, client, review.take_modal)

    # ---------- modals ----------
    @app.view("tsa_edit_submit")
    def on_edit_submit(ack, body, view):
        ack()
        review.edit_and_post(agent, int(view["private_metadata"]), body["user"]["id"],
                             _val(view, "text"), _val(view, "lesson"))

    @app.view("tsa_reject_submit")
    def on_reject_submit(ack, body, view):
        ack()
        review.reject(agent, int(view["private_metadata"]), body["user"]["id"],
                      _val(view, "reason") or "other", _val(view, "lesson"))

    @app.view("tsa_notuseful_submit")
    def on_notuseful_submit(ack, body, view):
        ack()
        review.reject(agent, int(view["private_metadata"]), body["user"]["id"],
                      _val(view, "reason") or "other", _val(view, "lesson"), shadow=True)

    @app.view("tsa_take_submit")
    def on_take_submit(ack, body, view):
        ack()
        save = "yes" in (_val(view, "save") or [])
        review.take(agent, int(view["private_metadata"]), body["user"]["id"], _val(view, "text"), save=save)

    # ---------- flood ----------
    @app.action("tsa_flood_approve")
    def on_flood_approve(ack, body, client):
        ack()
        if (u := guard(body, client)) and not flood.approve(agent, draft_id(body), u):
            gone(body, client)

    @app.action("tsa_flood_dismiss")
    def on_flood_dismiss(ack, body, client):
        ack()
        if (u := guard(body, client)) and not flood.dismiss(agent, draft_id(body), u):
            gone(body, client)

    @app.action("tsa_flood_write")
    def on_flood_write(ack, body, client):
        ack()
        if guard(body, client):
            client.views_open(trigger_id=body["trigger_id"], view=flood.write_modal(agent, draft_id(body)))

    @app.view("tsa_flood_submit")
    def on_flood_submit(ack, body, view):
        ack()
        flood.approve(agent, int(view["private_metadata"]), body["user"]["id"], text=_val(view, "text"))

    # ---------- /support ----------
    @app.command("/support")
    def on_support(ack, command, respond):
        ack()
        respond(response_type="ephemeral", text=commands.handle(agent, command["user_id"], command.get("text", "")))

    return app


def _start_workers(agent) -> threading.Event:
    stop = threading.Event()
    worker.start(agent, stop)
    return stop


def create_flask_app():
    """Production entry point (Events API over HTTPS)."""
    from flask import Flask, request
    from slack_bolt.adapter.flask import SlackRequestHandler

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    agent = build_agent()
    bolt = build_app(agent)
    _start_workers(agent)
    handler = SlackRequestHandler(bolt)
    flask_app = Flask(__name__)

    @flask_app.post("/slack/events")
    def slack_events():
        return handler.handle(request)

    @flask_app.get("/healthz")
    def healthz():
        agent.db.one("SELECT 1 AS ok")
        return {"ok": True, "paused": agent.policy.paused()}

    return flask_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    agent = build_agent()
    app = build_app(agent)
    _start_workers(agent)
    if agent.s.slack_app_token:
        from slack_bolt.adapter.socket_mode import SocketModeHandler

        log.info("starting in Socket Mode")
        SocketModeHandler(app, agent.s.slack_app_token).start()
    else:
        log.info("starting HTTP server on :3000 (use gunicorn + create_flask_app in prod)")
        app.start(port=3000)


if __name__ == "__main__":
    main()
