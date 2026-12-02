# DocsPilot ingest — skeleton (course week 2).
# One-shot job: docker compose run --rm ingest
# Week 3: structural chunking on Markdown headers -> embed -> build the vector index.
FROM python:3.12-slim

WORKDIR /app

# TODO (week 3): requirements.txt (embedding runtime, vector store)

COPY deploy/ingest/ingest.py .

CMD ["python", "ingest.py"]
