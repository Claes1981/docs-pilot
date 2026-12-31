# Layout and boundaries

- `deploy/api`, `deploy/ingest`, `deploy/ui` are independent deployables, each with its own Dockerfile. `api` and `ingest` share no code and MUST NOT import each other; do not add a shared package unless shared code (e.g. an embedding helper) is actually needed by both.
- Python is stdlib-only (no `requirements.txt`). Tests use stdlib `unittest` — pytest is not available. Run from repo root: `python3 -m unittest discover -s tests`.

# Ingest and embeddings

- `ingest` is a one-shot job. With `EMBEDDING_SERVER_URL` set it embeds and writes `$DATA_DIR/embeddings.json`; without it, it only prints a chunking dry-run report. Preserve that fallback.
- The embedding model MUST be identical at index and query time. `embeddings.json` records model name and dimension — keep that, so a stale index from a different model is detectable.
- `docs/corpus` is attributed seed content (see `docs/corpus/ATTRIBUTION.md`); the chunker excludes `ATTRIBUTION.md` — do not re-add it.

# Docker

- This repo lives outside `$HOME`. Use the `docspilot` Colima profile; the default profile does not mount the repo, so `./docs/corpus` bind-mounts resolve to an empty directory inside the VM and ingest reports 0 documents.

# Commits

- Never commit, push, or open a PR. Draft messages with the `herald-staged-msg` skill into `dev/COMMIT/` (gitignored); the user commits manually.

# Course docs

- `docs/project-plan.md` and `docs/logbook.md` are graded course artifacts. A schedule slip is a plan change (dates moved), logged in the plan's Changes section — never as "plan kept". Logbook entries are newest-first and cover the project only; LIA internship searching appears only as the reason for a delay.

# Style

- Descriptive names; avoid abbreviations.
