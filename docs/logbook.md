# Logbook

## 2026-12-27

- **Done:** Chose the corpus domain (Docker + Kubernetes) and fetched 19 Markdown documents — 8 Docker pages (Apache 2.0) and 11 Kubernetes concepts pages (CC BY 4.0) — plus `docs/corpus/ATTRIBUTION.md`; stripped YAML front matter and Hugo shortcodes. Committed as `baa2885`. Also found that the ingest one-shot saw an empty corpus because Colima's default mount only covers `$HOME` and the repo lives under `/file-systems`; set up a dedicated `docspilot` Colima profile mounting only the repo root so the bind mount resolves.
- **Learned:** What a doc corpus is.
- **Next:** Ingestion pipeline during the break: chunk with overlap, embed, store in sqlite-vec, top-5 retrieval; then `POST /ask` with cited answers. Start writing my own retrieval test questions too.
- **Decision:** Project work moved into the scheduled break (19 Dec–10 Jan) because no LIA internship has been found yet. The weeks 3–6 items now happen during the break, ahead of the week-7 report; items and order are unchanged, only the dates moved.

## 2026-12-02

- **Done:** Built the Docker Compose skeleton: `docker-compose.yml` with three services (api on :8000, ui on :8080, one-shot ingest behind the `tools` profile), Dockerfiles in `deploy/{api,ui,ingest}`, and the `models/` + `docs/corpus/` directories. Verified that one `docker compose up -d --build` starts the whole stack, all endpoints respond, and the ingest one-shot runs and exits. What stopped me: nothing big, had to install `docker-compose-plugin` on Fedora, and one Docker Hub pull failed transiently (succeeded on retry).
- **Learned:** You can add .gitkeep files to keep directories tracked by Git, while gitignoring their content.
- **Next:** Ingestion pipeline (week 3 of the plan): pick 10–30 Markdown documents for the corpus, chunk with overlap, embed with Llama.cpp, store in sqlite-vec, top-5 retrieval. Also start writing my own retrieval test questions (Supervisor's tip).
- **Decision:** The Docker Compose skeleton was a week-2 item and is done in week 4. The LIA internship search took weeks 2–3, which is the biggest risk in the plan. The plan itself is unchanged; the remaining weeks stand, with overflow moved to the holiday break.

## 2026-11-26

- **Done:**  No project build progress this week. Set up repo hygiene instead: added `.gitignore` so private notes (`.llm-wiki/`), model files, and build artifacts stay out of the repo.
- **Learned:** 
- **Next:** Start building: Docker Compose skeleton first, then the ingestion pipeline. Keep the remaining weeks tight; overflow moves to the holiday break.

## 2026-11-19

- **Done:** Wrote the project plan (`docs/project-plan.md`): RAG over a curated doc set with a local LLM, Docker Compose, and Bicep, and had it approved in the 10:00 supervision meeting with the Supervisor. Swapped Ollama for Llama.cpp (already known, faster on my laptop). Committed the repo with the filled plan.
- **Learned:** 
- **Decision:** Plan approved with the build starting week 2 instead of week 1. Week 1 was only idea exploration and direction approval. Logged in the plan's Changes section.
- **Next:** Week-2 plan item was the Docker Compose skeleton; the LIA search started taking over, so the build slips. Watch weeks 3–4 and push overflow into the holiday break.

## 2026-11-13

- **Done:** Course week 1: explored project ideas with Perplexity.ai and narrowed down to a local-first RAG assistant over documentation: cited answers, runs locally for free, shows both AI and cloud work. Got the Supervisor's approval of the direction on Discord ("Lagom stort, går att köra lokalt och visar både AI och molnbiten"). Added the project plan template to the repo.
- **Learned:** The Supervisor's bar is small-and-done over big-and-unfinished. The retrieval experiment is a stretch, the RAG app itself is the deliverable.
- **Next:** Fill in the plan by the 19 November deadline and get it approved in a supervision meeting.
