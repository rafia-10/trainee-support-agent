# Trainee Support agent

A Slack bot for the AI training workspace. It points questions posted in the wrong channel to the
right one, and drafts answers to questions tutors have already answered. **A tutor approves every
reply** until a category earns autonomy. Built from *Trainee Support Agent: problem and proposed
solution* and its pilot plan (10 Dec 2026).

```
trainee posts ─► classify (small Claude) ─► route? ─► flood? ─► find past answers (pgvector + keyword)
                                                                    │
                       #tutor-review card ◄── draft (stronger Claude, cites sources, reads lessons)
                       Approve · Edit · Reject · Take it
                                │
             reply in the trainee's thread ──► memory/ (answers, lessons) ──► next search
```

## Try it in two minutes (no Slack, no API key)

```bash
pip install -r requirements.txt
python -m scripts.simulate evals/sample_flood.csv --memory evals/demo_memory --approve-all
```

This prints the review cards tutors would see and the replies trainees would get, for a small
flood of sample messages, using offline heuristics and made-up demo facts. Add
`--llm anthropic --embedder fastembed` (with `ANTHROPIC_API_KEY`) to run the real models.

## Phase 0: measure before building (week 1)

1. **Export history.** Slack admin > Export data for the help channels, or use `--api` with a bot token.
2. **Measure a flood day** (try two or three):
   ```bash
   python -m scripts.analyze_flood --export ./slack-export --date 2026-12-03 --date 2026-12-08 \
       --channels logistics,setup-help,assignment-help --tutors U01ABC,U02DEF
   ```
   Writes `flood_report.md` (repeat rate, wrong-channel rate, share the agent can help with,
   biggest repeated questions, hours) and `flood_questions.csv` for a tutor to spot-check.
   Working rule: under ~20% helpable → simpler fixes first; over ~40% → build.
3. **Write the channel guide** in `memory/facts/channel-guide.md`: each channel, what belongs, 3
   examples, and its channel ID. Routing only ever points to channels listed here.
4. **Seed memory.** Replace `memory/facts/schedule.md` and `setup-faq.md`. Then
   ```bash
   python -m scripts.backfill_slack --export ./slack-export --tutors U01ABC,U02DEF
   ```
   puts every tutor-answered question in `memory/answers/_inbox/` (not used by the bot). A tutor keeps
   the good ones, sets `category:`, and moves them to `memory/answers/<category>/`.
5. **Golden set.** Label ~100 real questions from `evals/golden_candidates.csv` into
   `evals/golden_questions.csv` (the rows there now are examples), then
   `python -m evals.run_evals --save-baseline`. Run it again before every prompt or threshold change;
   it fails if routing or answer accuracy drops.

Files containing `EXAMPLE: replace` are never indexed, and `ENV=prod` refuses to start while any remain.

## Slack setup

1. https://api.slack.com/apps > Create New App > From a manifest > paste `slack_manifest.yaml`.
2. Install to the training workspace. Copy the bot token (`xoxb-`), signing secret, and for dev an
   app-level token with `connections:write` (`xapp-`).
3. Create a private `#tutor-review` channel. Invite the bot there and to the pilot help channels only.
4. `cp .env.example .env` and fill in tokens, `REVIEW_CHANNEL_ID`, `WATCHED_CHANNEL_IDS`, `TUTOR_USER_IDS`.

## Run

```bash
docker compose up -d db                # Postgres 16 + pgvector
python -m scripts.reindex              # embed memory/ into the index
python -m app.main                     # Socket Mode (dev)
```
Prod: `docker build` and run the image (gunicorn, Events API at `https://HOST/slack/events`,
health at `/healthz`), with a managed Postgres that has the `vector` extension. Set
`socket_mode_enabled: false` and your URL in the manifest. `sqlite:///./tsa.db` works for a laptop trial.

## How tutors use it

| Card | Buttons | What happens |
| :-- | :-- | :-- |
| Answer draft | **Approve** | Posts in the trainee's thread with links to the source, labelled as the bot. Saved to memory. |
| | **Edit and post** | Your text is posted and saved; the optional *lesson* goes to `memory/lessons/<category>.md`. |
| | **Reject** | Pick a reason, optional lesson. Nothing posts. |
| | **Take it** | Your own answer posts under your name and is saved for reuse. |
| Routing nudge | Approve / Edit / Reject | "This fits better in #setup-help…". Messages are never moved or deleted. |
| Needs a human | Take it / I'll reply myself | Extensions, grades, absences. The bot never drafts these. |
| Flood | Approve and reply to all / Edit / Dismiss | One answer to every asker (no one is answered twice), plus a suggested pinned post. |
| Shadow mode | Useful / Not useful | Level 0: nothing reaches trainees; marks tune thresholds. |

`/support pause` (kill switch) · `resume` · `level <category> <0-3>` · `demote <category>` · `stats`.
A morning report goes to `#tutor-review` at `REPORT_HOUR`: questions, repeats, wrong-channel
posts, top 5 topics, approval rates, and categories that meet the bar for level 2.

## Autonomy

Categories: `logistics`, `outage`, `clarification`, `setup`, `own_code` (route only), `personal_admin`
(never answered, capped at level 1), `other`, plus `routing` for nudges.

| Level | Posts on its own | Move up when |
| :-- | :-- | :-- |
| 0 Shadow | nothing | drafts look useful for a week (`DEFAULT_LEVEL=0` for phase 1) |
| 1 Gated | nothing | pilot default from week 2 |
| 2 Trusted | answers/nudges with confidence ≥ `AUTO_POST_MIN_CONFIDENCE` | 95% approval over 30+ drafts, no retractions (shown in the report) |
| 3 Flood mode | approved flood answer to later askers | tutors trust level 2 for 2+ weeks |

Auto-posted replies keep a card with **Retract**: it deletes the post and drops the category back to level 1.
Levels only go up by a tutor's command.

## Code map (vs the pilot plan)

| Plan | Here |
| :-- | :-- |
| `main.py` Slack Bolt app | `app/main.py` (+ `app/commands.py` for `/support`) |
| `ingest.py` | `app/ingest.py` (filters events, saves, enqueues) |
| `classify.py`, `draft.py` | `app/llm.py` (Claude calls with structured JSON output; a refusal means no draft) + `prompts/*.md` (versioned) |
| `retrieve.py` | `app/retrieve.py` (pgvector similarity + full-text keyword) |
| `review.py`, `post.py` | `app/review.py` (cards, buttons, modals), `app/post.py` |
| `flood.py`, `report.py`, `policy.py`, `memory.py` | same names in `app/` |
| job queue | `app/worker.py` (Postgres `jobs` table, `FOR UPDATE SKIP LOCKED`) |
| orchestration | `app/agent.py` (one pipeline run per question) |
| DB | `db/migrations/001_init.sql`; `app/db.py` also runs it on SQLite for dev/tests |

## Tests

```bash
pytest                                                    # SQLite
TEST_DATABASE_URL=postgresql://tsa:tsa@localhost:5432/tsa_test pytest   # also real Postgres (drops its schema!)
```
They cover the gate, shadow mode, edits and lessons, routing, admin escalation, auto-post and
retract, the kill switch, flood mode (one answer per asker), expiry, the report, and the real Bolt
listeners with synthetic Slack payloads.

## Not built yet (deliberately)

- The heavier wrong-channel options: one-click "Move my question" button, copy-to-channel, single ask channel.
- Follow-ups inside threads ("still not working") stay with tutors; the bot only reads top-level messages.
- A separate AI tutor for concept and debugging help.
- Slack's `message_changed` edits are ignored; a trainee who edits a question is not re-triaged.

## Before go-live

- Check the setup against the AI use policy: message text and screenshots from the pilot channels
  go to Anthropic's API; embeddings run locally; no DMs are read.
- Tell trainees about the bot at cohort start, and that it never deletes or moves messages.
- Thresholds in `.env.example` are starting points for `bge-small`; tune them on the golden set.
