<!-- EXAMPLE: replace with the real channels, IDs and examples agreed with tutors, then delete this line. -->
# Channel guide

Each channel, what belongs there, and three example questions. The classifier reads this
file on every message, and routing only ever points to channels listed here.
Add `id:` lines (right-click channel > Copy link, the C... part) so the bot does not need to look names up.

## #logistics
id:
Belongs: schedule, deadlines, where and how to submit, session links and times.
Examples:
- When is the week 2 assignment due?
- Where do I submit the project report?
- What time is Thursday's live session?

## #setup-help
id:
Belongs: installing packages, Python environments, API keys, access to tools and accounts.
Examples:
- pip install fails with a resolver error
- My API key returns 401 unauthorized
- ModuleNotFoundError after creating the venv

## #assignment-help
id:
Belongs: what an assignment or task asks for, scope, expected deliverables, rubric questions.
Examples:
- What does task 2 mean by "evaluate on a held-out set"?
- Do we need to submit the notebook or only the report?
- Is the bonus part required?

## #concepts
id:
Belongs: questions about how ideas and methods work, and about your own code's behaviour.
Examples:
- Why does my model overfit after epoch 3?
- What is the difference between RAG and fine-tuning?
- Why is my loss NaN?

## #platform-status
id:
Belongs: something is down or unreachable for you: the LMS, notebooks, the API, login.
Examples:
- Is the notebook server down?
- I cannot log in to the LMS
- The API returns 503 for everyone?
