"""DocsPilot ingest — chunking + embedding steps.

Pipeline:
  1. read the markdown corpus from /docs
  2. structural chunking on headers (chunker.chunk_corpus)
  3. embed the chunks (embedder.embed_corpus) — same embedding model
     as query time, via the llama-embed service (llama.cpp)
  4. write the vector index to /data (next step)

Without EMBEDDING_SERVER_URL this runs a dry-run chunking report only.
With EMBEDDING_SERVER_URL set, it embeds every chunk and writes
$DATA_DIR/embeddings.json (model name and dimension recorded in the
file, so a stale index from a different model is detectable).

Environment:
  DOCS_DIR                  corpus directory (default /docs)
  EMBEDDING_SERVER_URL      llama.cpp server base URL, e.g. http://llama-embed:8080
  EMBEDDING_MODEL_NAME      recorded in the output (default: Qwen3-Embedding-0.6B-Q8_0)
  EMBEDDING_DOCUMENT_PROMPT optional retrieval instruction prefix
  DATA_DIR                  output directory (default /data)
"""

import os
import sys

from chunker import DEFAULT_MAX_TOKENS, chunk_corpus, print_chunk_report
from embedder import (
    EMBEDDINGS_OUTPUT_FILENAME,
    EmbeddingError,
    build_embedding_client_from_environment,
    embed_corpus,
    embedding_model_name_from_environment,
    write_embedded_corpus,
)


def embed_and_write(corpus: dict) -> None:
    """Embed all chunks and write $DATA_DIR/embeddings.json."""
    try:
        client = build_embedding_client_from_environment()
        embedded = embed_corpus(
            corpus,
            client,
            embedding_model_name_from_environment(),
            document_prompt=os.environ.get("EMBEDDING_DOCUMENT_PROMPT", ""),
        )
        output_path = os.path.join(
            os.environ.get("DATA_DIR", "/data"), EMBEDDINGS_OUTPUT_FILENAME
        )
        write_embedded_corpus(output_path, embedded)
    except EmbeddingError as error:
        print(f"Error: {error}")
        sys.exit(1)
    print(
        f"Embedded {len(embedded.embedded_chunks)} chunk(s) with "
        f"{embedded.model_name} (dimension {embedded.dimension}) -> {output_path}"
    )


def main() -> None:
    docs_dir = os.environ.get("DOCS_DIR", "/docs")
    if not os.path.isdir(docs_dir):
        print(f"Error: corpus directory {docs_dir} not found.")
        sys.exit(1)
    try:
        corpus = chunk_corpus(docs_dir)
    except RuntimeError as error:
        print(f"Error: {error}")
        sys.exit(1)
    if os.environ.get("EMBEDDING_SERVER_URL", "").strip():
        embed_and_write(corpus)
    else:
        print_chunk_report(corpus, DEFAULT_MAX_TOKENS)
        print("Dry run only: set EMBEDDING_SERVER_URL to embed and write embeddings.json.")


if __name__ == "__main__":
    main()
