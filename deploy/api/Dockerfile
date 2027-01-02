# DocsPilot API — skeleton (course week 2).
# Week 3: FastAPI + a llama.cpp server for the answer model.
FROM python:3.12-slim

WORKDIR /app

# TODO (week 3): requirements.txt with fastapi, uvicorn, llama.cpp bindings
# TODO (week 4): llama.cpp server binary (or image) for the answer model

COPY deploy/api/app.py deploy/api/retrieval.py ./

EXPOSE 8000

CMD ["python", "app.py"]
