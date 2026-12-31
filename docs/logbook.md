# Logbook

## 2026-12-31

- **Done:** Committed `AGENTS.md` (created 30 Dec) as `0703692`. Updated `docs/logbook.md` and `docs/project-plan.md` to record the break work so far.
- **Learned:** When the RAG assistant generates answers, two different models are actually active to produce the answers: The embedding model translates the question into a vector. Another model, a generation LLM model, then generates the answer in text with the found chunks, and the user question, as inputs. The same embedding model must be used when building the index, as for embedding the question.
- **Next:** Vector DB storage (sqlite-vec) and top-5 retrieval over `embeddings.json`, then `POST /ask` with cited answers. Still to start: my own retrieval test questions.

## 2026-12-30

- **Done:** Implemented the embed step. New `deploy/ingest/embedder.py` (stdlib only): a llama-server `POST /v1/embeddings` client with batching (32), dimension/count validation, and model name + dimension recorded in `$DATA_DIR/embeddings.json`. `ingest` embeds and writes the file when `EMBEDDING_SERVER_URL` is set, otherwise keeps the chunking dry-run report. Added the `embedding` service to `docker-compose.yml` (`ghcr.io/ggml-org/llama.cpp:server`, `--embedding`, ingest `depends_on` it). Added 24 tests (53 total, all passing). Committed as `811674f`, `ef30b53`, and `b771f60`. Also created `AGENTS.md` at the repo root (committed 31 Dec as `0703692`): the `deploy/` unit boundaries, stdlib-only Python with the `unittest` command, the `EMBEDDING_SERVER_URL` fallback and same-model rule, the `docspilot` Colima profile, commit rules, course-doc rules, and descriptive naming.
- **Learned:**
- **Decision:** First embedding model: Qwen3-Embedding-0.6B (Q8_0 GGUF from Qwen's official repo) — 32K context against 512-token chunks, ~600 MB, Apache 2.0, native llama.cpp support. Switching later is a re-index via a different GGUF path; the ingest code is model-agnostic.

## 2026-12-29

- **Done:** Refactored `chunker.py`, `ingest.py`, and the API handler for Clean Code / SOLID: descriptive names and named constants throughout, JSON/404 responses behind shared helpers, and two latent bugs fixed (empty-corpus crash in the chunk report; `RuntimeError` not caught in the chunker `--file` mode). All 29 tests still pass. Committed as `866f1ce`. Also researched embedding and answer models for the laptop (Qwen3-Embedding 0.6B, EmbeddingGemma 2, BGE-M3 shortlist; Gemma 4 26B A4B as the balance pick for generation) and captured the laptop's `lshw` dump.
- **Learned:**
- **Next:** Embed step: llama-server `/v1/embeddings` client, batching, `embeddings.json` with model name and dimension.

## 2026-12-28

- **Done:** Implemented structural chunking for the corpus: `deploy/ingest/chunker.py` splits Markdown on headings (fenced code blocks ignored), prepends heading breadcrumbs, recursively splits oversized sections (paragraphs → sentences → words), and applies overlap. `ingest` now runs a dry-run chunk report instead of counting files. Result: 461 chunks from 19 files, median 225 tokens, max 511 against the 512 budget. Wrote the first test suite (`tests/`, stdlib `unittest`, 29 tests) covering chunker, ingest, and API. Committed as `dbb93b4` and `8ab39d3`.
- **Learned:**
- **Next:** Embed step with Llama.cpp, then vector DB storage and top-5 retrieval.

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
