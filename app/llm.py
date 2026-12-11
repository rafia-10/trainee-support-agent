"""Model calls: a fast classifier and a stronger drafter, both returning JSON
through structured outputs (output_config.format). Current models reject a forced
tool_choice, so a JSON schema is how we get guaranteed-valid output.
FakeLLM is an offline heuristic stand-in for tests, the simulator and dry runs
without an API key."""
from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import CATEGORIES

log = logging.getLogger(__name__)


@dataclass
class Classification:
    is_question: bool
    question_confidence: float
    category: str
    category_confidence: float
    topic: str
    suggested_channel: str | None
    channel_confidence: float
    fits_multiple: bool = False
    model: str = ""
    prompt_version: str = ""


@dataclass
class Draft:
    no_answer: bool
    answer: str = ""
    sources_used: list[str] = field(default_factory=list)
    confidence: float = 0.0
    reason: str = ""
    model: str = ""
    prompt_version: str = ""


def load_prompt(prompts_dir: Path, name: str) -> tuple[str, str]:
    raw = (Path(prompts_dir) / f"{name}.md").read_text()
    head, _, body = raw.partition("\n---\n")
    version = head.split(":", 1)[1].strip() if head.startswith("version:") else "unversioned"
    return version, body.strip()


CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "is_question": {"type": "boolean"},
        "question_confidence": {"type": "number"},
        "category": {"type": "string", "enum": CATEGORIES},
        "category_confidence": {"type": "number"},
        "topic": {"type": "string"},
        "suggested_channel": {"type": "string", "description": "channel name from the guide, without #, or 'unknown'"},
        "channel_confidence": {"type": "number"},
        "fits_multiple": {"type": "boolean"},
    },
    "required": ["is_question", "question_confidence", "category", "category_confidence",
                 "topic", "suggested_channel", "channel_confidence", "fits_multiple"],
    "additionalProperties": False,
}

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "no_answer": {"type": "boolean"},
        "answer": {"type": "string"},
        "sources_used": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["no_answer", "answer", "sources_used", "confidence", "reason"],
    "additionalProperties": False,
}


class Refused(Exception):
    """The model declined the request (stop_reason == 'refusal')."""


def _clamp(x) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return 0.0


def format_sources(matches: list[dict]) -> str:
    out = []
    for m in matches:
        when = f", dated {m['dated']}" if m.get("dated") else ""
        q = f"\nOriginal question: {m['title']}" if m["kind"] == "answers" else ""
        out.append(f"<source id=\"S{m['id']}\" kind=\"{m['kind']}\"{when}>{q}\n{m['text']}\n</source>")
    return "\n\n".join(out) or "(none)"


class AnthropicLLM:
    def __init__(self, api_key: str, classifier_model: str, drafter_model: str, prompts_dir: Path, client=None,
                 *, auth_token: str = "", base_url: str = ""):
        if client is None:
            import anthropic

            # base_url + auth_token route the same Messages API through a gateway such as OpenRouter.
            client = anthropic.Anthropic(api_key=api_key or None, auth_token=auth_token or None,
                                         base_url=base_url or None, max_retries=3)
        self.client = client
        self.classifier_model = classifier_model
        self.drafter_model = drafter_model
        self.prompts_dir = prompts_dir

    def _json_call(self, model: str, system: str, content, schema: dict, max_tokens: int, effort: str) -> dict:
        resp = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": content}],
        )
        stop = getattr(resp, "stop_reason", None)
        if stop == "refusal":
            raise Refused(str(getattr(resp, "stop_details", "") or ""))
        if stop == "max_tokens":
            raise ValueError(f"{model} hit max_tokens before finishing its JSON")
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
        if text is None:
            raise ValueError(f"{model} returned no text block")
        return json.loads(text)

    def classify(self, text: str, channel_name: str, channel_guide: str) -> Classification:
        version, tmpl = load_prompt(self.prompts_dir, "classify")
        system = tmpl.replace("{channel_guide}", channel_guide or "(no guide yet)")
        user = f"Posted in channel: #{channel_name}\n\n<message>\n{text}\n</message>"
        try:
            d = self._json_call(self.classifier_model, system, user, CLASSIFY_SCHEMA, 2048, "low")
        except Refused:
            d = {"is_question": False, "question_confidence": 0.0, "category": "other"}  # leave it to tutors
        cat = d.get("category") if d.get("category") in CATEGORIES else "other"
        ch = (d.get("suggested_channel") or "").lstrip("#").strip()
        return Classification(
            is_question=bool(d.get("is_question")),
            question_confidence=_clamp(d.get("question_confidence")),
            category=cat,
            category_confidence=_clamp(d.get("category_confidence")),
            topic=str(d.get("topic") or "")[:80],
            suggested_channel=None if ch in ("", "unknown") else ch,
            channel_confidence=_clamp(d.get("channel_confidence")),
            fits_multiple=bool(d.get("fits_multiple")),
            model=self.classifier_model,
            prompt_version=version,
        )

    def draft(self, question: str, matches: list[dict], lessons: str,
              images: list[tuple[str, bytes]] | None = None) -> Draft:
        version, tmpl = load_prompt(self.prompts_dir, "draft")
        system = (tmpl.replace("{lessons}", lessons or "(none yet)")
                      .replace("{sources}", format_sources(matches)))
        content: list = []
        for mime, data in (images or [])[:3]:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": mime, "data": base64.b64encode(data).decode()}})
        content.append({"type": "text", "text": f"<question>\n{question}\n</question>"})
        try:
            d = self._json_call(self.drafter_model, system, content, DRAFT_SCHEMA, 4096, "medium")
        except Refused:
            return Draft(True, reason="model declined", model=self.drafter_model, prompt_version=version)
        valid = {f"S{m['id']}" for m in matches}
        used = [s for s in d.get("sources_used") or [] if s in valid]
        no_answer = bool(d.get("no_answer")) or not (d.get("answer") or "").strip() or not used
        return Draft(
            no_answer=no_answer,
            answer=(d.get("answer") or "").strip(),
            sources_used=used,
            confidence=_clamp(d.get("confidence")),
            reason=str(d.get("reason") or "") if used else "no valid source cited",
            model=self.drafter_model,
            prompt_version=version,
        )


# ---------------------------------------------------------------------------
# Offline heuristics. Good enough to exercise the pipeline, not for production.
# ---------------------------------------------------------------------------
_Q_WORDS = ("what", "when", "where", "how", "why", "which", "who", "is ", "are ", "can ",
            "could", "does", "do ", "should", "anyone", "any one", "help")
_ERR_WORDS = ("error", "fails", "failed", "not working", "doesn't work", "does not work",
              "can't", "cannot", "unable", "traceback", "exception", "broken")
_CAT_RULES = [
    ("personal_admin", ("extension", "extend", "grade", "absent", "absence", "sick", "certificate",
                        "my mark", "late submission", "personal")),
    ("outage", ("down", "outage", "502", "503", "can't log in", "cannot log in", "unable to log",
                "not loading", "server is", "site is")),
    ("setup", ("pip", "install", "api key", "apikey", "environment", "venv", "conda", "version",
               "module not found", "modulenotfound", "importerror", "token", "credentials")),
    ("logistics", ("deadline", "due", "submit", "submission", "schedule", "session", "when is",
                   "what time", "link to", "zoom", "calendar")),
    ("clarification", ("task", "assignment", "requirement", "rubric", "deliverable", "mean by",
                       "expected", "scope")),
    ("own_code", ("my model", "my code", "overfit", "accuracy", "loss", "why does", "why is my",
                  "explain", "concept", "gradient")),
]


class FakeLLM:
    def __init__(self, memory=None):
        self.memory = memory

    def classify(self, text: str, channel_name: str, channel_guide: str) -> Classification:
        t = text.lower().strip()
        is_q = ("?" in t or t.startswith(_Q_WORDS) or any(w in t for w in _ERR_WORDS)) and len(t) > 8
        if re.fullmatch(r"(\+1|same( here)?|thanks!?|thank you!?|ok|okay)[.! ]*", t):
            is_q = False
        cat, cconf = "other", 0.4
        for name, words in _CAT_RULES:
            if any(w in t for w in words):
                cat, cconf = name, 0.85
                break
        ch, chconf, multi = self._channel(t)
        topic = " ".join(re.findall(r"[a-z0-9]+", t)[:6])
        return Classification(is_q, 0.9 if is_q else 0.8, cat, cconf, topic, ch, chconf, multi,
                              model="fake", prompt_version="fake")

    def _channel(self, t: str):
        if not self.memory:
            return None, 0.0, False
        stop = {"the", "and", "for", "you", "your", "how", "what", "why", "does", "with", "when", "where", "is", "my"}
        tw = set(re.findall(r"[a-z0-9]{3,}", t)) - stop
        scores = []
        for c in self.memory.channels():
            words = set(re.findall(r"[a-z0-9]{3,}", (c.belongs + " " + " ".join(c.examples)).lower())) - stop
            hits = len(words & tw)
            scores.append((hits, c.name))
        scores.sort(reverse=True)
        if not scores or scores[0][0] == 0:
            return None, 0.0, False
        multi = len(scores) > 1 and scores[1][0] == scores[0][0]
        return scores[0][1], min(0.95, 0.6 + 0.12 * scores[0][0]), multi

    def draft(self, question: str, matches: list[dict], lessons: str, images=None) -> Draft:
        if not matches:
            return Draft(True, reason="no sources", model="fake", prompt_version="fake")
        best = matches[0]
        if "extension" in question.lower():
            return Draft(True, reason="admin question", model="fake", prompt_version="fake")
        text = best["text"].strip()
        text = re.sub(r"^##.*\n", "", text).strip()
        return Draft(False, answer=text[:600], sources_used=[f"S{best['id']}"],
                     confidence=round(min(0.99, best.get("score", 0.8)), 2),
                     model="fake", prompt_version="fake")


def build_llm(settings, memory):
    if settings.llm == "fake":
        return FakeLLM(memory)
    return AnthropicLLM(settings.anthropic_api_key, settings.classifier_model, settings.drafter_model,
                        settings.prompts_dir, auth_token=settings.anthropic_auth_token,
                        base_url=settings.anthropic_base_url)
