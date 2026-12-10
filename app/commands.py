"""/support slash command: pause, resume, level, demote, stats, help."""
from __future__ import annotations

from . import report
from .config import CATEGORIES, ROUTING
from .policy import LEVEL_NAMES

HELP = (
    "*/support* commands (tutors only)\n"
    "• `/support pause` stop everything: no cards, no posts (the kill switch)\n"
    "• `/support resume`\n"
    "• `/support level <category> <0-3>` set autonomy: 0 shadow, 1 gated, 2 trusted, 3 flood mode\n"
    "• `/support demote <category>` drop one level after a mistake\n"
    "• `/support stats` last 24h numbers and approval rates\n"
    f"Categories: {', '.join([*CATEGORIES, ROUTING])}"
)


def handle(agent, user: str, text: str) -> str:
    if (agent.s.tutor_user_ids or agent.s.admin_user_ids) and not agent.s.is_tutor(user):
        return "Only tutors can use /support."
    parts = (text or "").split()
    cmd = parts[0].lower() if parts else "help"
    p = agent.policy
    try:
        if cmd == "pause":
            p.pause(True)
            return ":double_vertical_bar: Support bot paused. Nothing will be carded or posted until `/support resume`."
        if cmd == "resume":
            p.pause(False)
            extra = " (KILL_SWITCH=true in the environment still blocks it)" if agent.s.kill_switch else ""
            return ":arrow_forward: Support bot resumed" + extra + "."
        if cmd == "level" and len(parts) == 3:
            lvl = p.set_level(parts[1], int(parts[2]))
            return f"`{parts[1]}` is now level {lvl} ({LEVEL_NAMES[lvl]})."
        if cmd == "demote" and len(parts) == 2:
            lvl = p.demote(parts[1])
            return f"`{parts[1]}` moved down to level {lvl} ({LEVEL_NAMES[lvl]})."
        if cmd == "stats":
            return report.render(report.collect(agent), title="Support bot stats")
    except ValueError as e:
        return f":warning: {e}"
    return HELP
