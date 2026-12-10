"""Run the golden questions through classify -> route -> retrieve -> draft and score them.
Run before every prompt or threshold change; exits 1 if a metric is below its bar
or drops more than 2 points against evals/baseline.json.

    python -m evals.run_evals                       # real models, ANTHROPIC_API_KEY
    python -m evals.run_evals --offline             # heuristics + hash embeddings (pipeline check only)
    python -m evals.run_evals --save-baseline

golden_questions.csv columns:
  question, posted_channel, expected_is_question (yes/no), expected_category,
  expected_channel (where it belongs), expected_answer_contains (text the right answer includes,
  or NO_DRAFT if the bot must not draft), notes
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import NEVER_ANSWER, ROUTE_ONLY, Settings  # noqa: E402
from app.db import Database  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.llm import AnthropicLLM, FakeLLM  # noqa: E402
from app.memory import Memory  # noqa: E402
from app.retrieve import find_matches  # noqa: E402

BARS = {"question_detection": 0.90, "category": 0.80, "routing": 0.80, "answer": 0.70, "no_wrong_drafts": 1.0}


def yes(v: str) -> bool | None:
    v = (v or "").strip().lower()
    return True if v in ("yes", "y", "true", "1") else False if v in ("no", "n", "false", "0") else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", default=str(ROOT / "evals" / "golden_questions.csv"))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--verbose", "-v", action="store_true")
    a = ap.parse_args(argv)

    s = Settings.from_env()
    emb = get_embedder("hash" if a.offline else s.embedder, s.embed_model)
    db = Database(f"sqlite:///{tempfile.mkdtemp()}/evals.db")
    db.migrate(emb.dim)
    mem = Memory(s.memory_dir, db, emb)
    mem.reindex()
    llm = FakeLLM(mem) if a.offline else AnthropicLLM(s.anthropic_api_key, s.classifier_model, s.drafter_model, s.prompts_dir)
    guide = mem.channel_guide_text()

    hits = {k: [0, 0] for k in BARS}
    failures = []
    for row in csv.DictReader(open(a.golden)):
        q, posted = row["question"], row["posted_channel"].lstrip("#")
        c = llm.classify(q, posted, guide)
        exp_q = yes(row.get("expected_is_question", ""))
        is_q = c.is_question and c.question_confidence >= s.question_min_confidence
        if exp_q is not None:
            hits["question_detection"][1] += 1
            hits["question_detection"][0] += is_q == exp_q
            if is_q != exp_q:
                failures.append(("question", q, exp_q, is_q))
        if not exp_q and exp_q is not None:
            continue
        if row.get("expected_category"):
            hits["category"][1] += 1
            hits["category"][0] += c.category == row["expected_category"]
            if c.category != row["expected_category"]:
                failures.append(("category", q, row["expected_category"], c.category))
        if row.get("expected_channel"):
            routed = posted
            if (c.suggested_channel and not c.fits_multiple and c.channel_confidence >= s.routing_min_confidence
                    and mem.channel_by_name(c.suggested_channel)):
                routed = c.suggested_channel
            hits["routing"][1] += 1
            ok = routed.lower() == row["expected_channel"].lstrip("#").lower()
            hits["routing"][0] += ok
            if not ok:
                failures.append(("routing", q, row["expected_channel"], routed))
        exp_ans = (row.get("expected_answer_contains") or "").strip()
        if not exp_ans or c.category in ROUTE_ONLY or c.category in NEVER_ANSWER:
            if exp_ans and exp_ans != "NO_DRAFT":
                hits["answer"][1] += 1
                failures.append(("answer", q, exp_ans, f"no draft ({c.category} is never drafted)"))
            continue
        e = emb.embed([q])[0]
        matches = find_matches(db, e, q, match_threshold=s.match_threshold, facts_threshold=s.facts_threshold)
        d = llm.draft(q, matches, mem.lessons_for(c.category)) if matches else None
        drafted = d is not None and not d.no_answer
        if exp_ans == "NO_DRAFT":
            hits["no_wrong_drafts"][1] += 1
            hits["no_wrong_drafts"][0] += not drafted
            if drafted:
                failures.append(("wrong_draft", q, "NO_DRAFT", d.answer[:120]))
        else:
            hits["answer"][1] += 1
            ok = drafted and exp_ans.lower() in d.answer.lower()
            hits["answer"][0] += ok
            if not ok:
                failures.append(("answer", q, exp_ans, d.answer[:120] if drafted else "no draft"))

    result = {k: (round(h / n, 3) if n else None, n) for k, (h, n) in hits.items()}
    base_p = ROOT / "evals" / "baseline.json"
    base = json.loads(base_p.read_text()) if base_p.exists() else {}
    failed = False
    print(f"{'metric':<20}{'score':>8}{'n':>6}{'bar':>7}{'baseline':>10}")
    for k, (score, n) in result.items():
        b = base.get(k, [None])[0]
        bad = score is not None and (score < BARS[k] or (b is not None and score < b - 0.02))
        failed |= bad
        print(f"{k:<20}{'-' if score is None else score:>8}{n:>6}{BARS[k]:>7}{'' if b is None else b:>10}{'  FAIL' if bad else ''}")
    if a.verbose or failed:
        print("\nMisses:")
        for f in failures[:40]:
            print(f"  [{f[0]}] {f[1][:80]!r}: expected {f[2]!r}, got {f[3]!r}")
    (ROOT / "evals" / "last_run.json").write_text(json.dumps(result, indent=2))
    if a.save_baseline:
        base_p.write_text(json.dumps(result, indent=2))
        print("saved baseline")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
