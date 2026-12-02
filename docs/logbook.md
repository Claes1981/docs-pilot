# Logbook

## 2026-12-02

- **Done:** Built the Docker Compose skeleton: `docker-compose.yml` with three services (api on :8000, ui on :8080, one-shot ingest behind the `tools` profile), Dockerfiles in `deploy/{api,ui,ingest}`, and the `models/` + `docs/corpus/` directories. Verified that one `docker compose up -d --build` starts the whole stack, all endpoints respond, and the ingest one-shot runs and exits. What stopped me: nothing big — had to install `docker-compose-plugin` on Fedora, and one Docker Hub pull failed transiently (succeeded on retry).
- **Learned:** You can add .gitkeep files to keep directories tracked by Git, while gitignoring their content.
- **Next:** Ingestion pipeline (week 3 of the plan): pick 10–30 Markdown documents for the corpus, chunk with overlap, embed with Llama.cpp, store in sqlite-vec, top-5 retrieval. Also start writing my own retrieval test questions (Supervisor's tip).
- **Decision:** The Docker Compose skeleton was a week-2 item and is done in week 4 — the LIA internship search took weeks 2–3, which is the biggest risk in the plan. The plan itself is unchanged; the remaining weeks stand, with overflow moved to the holiday break.
