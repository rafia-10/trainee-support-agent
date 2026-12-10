import json
from types import SimpleNamespace

from app.llm import AnthropicLLM

from .conftest import ROOT


class FakeClient:
    def __init__(self, payload, stop_reason="end_turn"):
        self.payload = payload
        self.stop_reason = stop_reason
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason=self.stop_reason, stop_details=None,
                               content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])


def test_classify_parses_and_clamps():
    c = FakeClient({"is_question": True, "question_confidence": 1.4, "category": "nonsense",
                    "category_confidence": 0.7, "topic": "x", "suggested_channel": "#setup-help",
                    "channel_confidence": 0.9, "fits_multiple": False})
    llm = AnthropicLLM("", "small", "big", ROOT / "prompts", client=c)
    r = llm.classify("pip fails", "logistics", "## #setup-help")
    assert r.question_confidence == 1.0 and r.category == "other" and r.suggested_channel == "setup-help"
    call = c.calls[0]
    assert call["model"] == "small" and "tool_choice" not in call and "tools" not in call
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "## #setup-help" in call["system"] and r.prompt_version == "classify-v2"


def test_draft_rejects_uncited_or_invented_sources():
    m = [{"id": 7, "kind": "answers", "title": "q", "text": "a", "dated": "2026-12-01"}]
    llm = AnthropicLLM("", "small", "big", ROOT / "prompts",
                       client=FakeClient({"no_answer": False, "answer": "Do X", "sources_used": ["S99"],
                                          "confidence": 0.9, "reason": ""}))
    d = llm.draft("q?", m, "- lesson")
    assert d.no_answer, "a draft citing a source we did not give it must not go out"
    ok = AnthropicLLM("", "small", "big", ROOT / "prompts",
                      client=FakeClient({"no_answer": False, "answer": "Do X", "sources_used": ["S7"],
                                         "confidence": 0.9, "reason": ""}))
    d = ok.draft("q?", m, "- lesson", images=[("image/png", b"\x89PNG")])
    assert not d.no_answer and d.sources_used == ["S7"]
    content = ok.client.calls[0]["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[-1]["type"] == "text"
    assert "- lesson" in ok.client.calls[0]["system"]


def test_refusal_means_no_draft_and_not_a_question():
    llm = AnthropicLLM("", "small", "big", ROOT / "prompts", client=FakeClient({}, stop_reason="refusal"))
    m = [{"id": 7, "kind": "answers", "title": "q", "text": "a"}]
    assert llm.draft("q?", m, "").no_answer
    assert not llm.classify("hi", "logistics", "").is_question
