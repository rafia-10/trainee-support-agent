"""Settings, read once from the environment (and .env if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional in tests
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent

# Question types from the proposal's "Types of questions" table.
CATEGORIES = [
    "logistics",        # deadlines, where to submit -> answer from course facts
    "outage",           # platform down -> group, one tutor announcement
    "clarification",    # what does task 2 mean -> tutor writes first official answer
    "setup",            # pip/API key errors -> draft fix for tutor to approve
    "own_code",         # trainee's own code or concepts -> route only
    "personal_admin",   # extensions, grades, absences -> human only, never answered
    "other",
]
ROUTING = "routing"     # pseudo-category so routing nudges earn autonomy separately
ROUTE_ONLY = {"own_code"}
NEVER_ANSWER = {"personal_admin"}


def _bool(v: str | None, default: bool = False) -> bool:
    if v is None or v == "":
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _list(v: str | None) -> list[str]:
    return [x.strip() for x in (v or "").split(",") if x.strip()]


@dataclass
class Settings:
    slack_bot_token: str = ""
    slack_signing_secret: str = ""
    slack_app_token: str = ""
    anthropic_api_key: str = ""
    anthropic_auth_token: str = ""        # bearer token, e.g. an OpenRouter key
    anthropic_base_url: str = ""          # e.g. https://openrouter.ai/api (empty = Anthropic)
    database_url: str = "sqlite:///./tsa.db"
    review_channel_id: str = ""
    watched_channel_ids: list[str] = field(default_factory=list)
    tutor_user_ids: list[str] = field(default_factory=list)
    admin_user_ids: list[str] = field(default_factory=list)

    match_threshold: float = 0.80          # question-to-past-question similarity
    facts_threshold: float = 0.55          # question-to-fact-paragraph similarity
    question_min_confidence: float = 0.6
    routing_min_confidence: float = 0.80
    auto_post_min_confidence: float = 0.90
    flood_window_minutes: int = 60
    flood_min_askers: int = 3
    flood_similarity: float = 0.82
    draft_expiry_minutes: int = 240
    default_level: int = 0                 # 0 shadow, 1 gated, 2 trusted, 3 flood mode
    kill_switch: bool = False

    classifier_model: str = "claude-haiku-5-5"
    drafter_model: str = "claude-sonnet-5-5"
    llm: str = "anthropic"                 # anthropic | fake (offline heuristics)
    embedder: str = "fastembed"            # fastembed | hash (offline, tests)
    embed_model: str = "BAAI/bge-small-en-v1.5"

    memory_dir: Path = ROOT / "memory"
    prompts_dir: Path = ROOT / "prompts"
    memory_git_commit: bool = False
    report_hour: int = 8                   # local hour for the morning report
    report_tz: str = "UTC"
    worker_threads: int = 2
    env: str = "dev"                       # dev | prod

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        e = os.environ.get
        s = cls(
            slack_bot_token=e("SLACK_BOT_TOKEN", ""),
            slack_signing_secret=e("SLACK_SIGNING_SECRET", ""),
            slack_app_token=e("SLACK_APP_TOKEN", ""),
            anthropic_api_key=e("ANTHROPIC_API_KEY", ""),
            anthropic_auth_token=e("ANTHROPIC_AUTH_TOKEN", ""),
            anthropic_base_url=e("ANTHROPIC_BASE_URL", ""),
            database_url=e("DATABASE_URL", "sqlite:///./tsa.db"),
            review_channel_id=e("REVIEW_CHANNEL_ID", ""),
            watched_channel_ids=_list(e("WATCHED_CHANNEL_IDS")),
            tutor_user_ids=_list(e("TUTOR_USER_IDS")),
            admin_user_ids=_list(e("ADMIN_USER_IDS")),
            match_threshold=float(e("MATCH_THRESHOLD", "0.80")),
            facts_threshold=float(e("FACTS_THRESHOLD", "0.55")),
            question_min_confidence=float(e("QUESTION_MIN_CONFIDENCE", "0.6")),
            routing_min_confidence=float(e("ROUTING_MIN_CONFIDENCE", "0.80")),
            auto_post_min_confidence=float(e("AUTO_POST_MIN_CONFIDENCE", "0.90")),
            flood_window_minutes=int(e("FLOOD_WINDOW_MINUTES", "60")),
            flood_min_askers=int(e("FLOOD_MIN_ASKERS", "3")),
            flood_similarity=float(e("FLOOD_SIMILARITY", "0.82")),
            draft_expiry_minutes=int(e("DRAFT_EXPIRY_MINUTES", "240")),
            default_level=int(e("DEFAULT_LEVEL", "0")),
            kill_switch=_bool(e("KILL_SWITCH"), False),
            classifier_model=e("CLASSIFIER_MODEL", "claude-haiku-5-5"),
            drafter_model=e("DRAFTER_MODEL", "claude-sonnet-5-5"),
            llm=e("LLM", "anthropic"),
            embedder=e("EMBEDDER", "fastembed"),
            embed_model=e("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
            memory_dir=Path(e("MEMORY_DIR", str(ROOT / "memory"))),
            prompts_dir=Path(e("PROMPTS_DIR", str(ROOT / "prompts"))),
            memory_git_commit=_bool(e("MEMORY_GIT_COMMIT"), False),
            report_hour=int(e("REPORT_HOUR", "8")),
            report_tz=e("REPORT_TZ", "UTC"),
            worker_threads=int(e("WORKER_THREADS", "2")),
            env=e("ENV", "dev"),
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        return s

    def is_tutor(self, user_id: str | None) -> bool:
        return bool(user_id) and (user_id in self.tutor_user_ids or user_id in self.admin_user_ids)
