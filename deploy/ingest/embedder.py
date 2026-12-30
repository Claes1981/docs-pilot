"""DocsPilot embedder — step 2 of the ingestion pipeline.

Embeds the chunks produced by chunker.py through an embedding server and
persists the result as JSON, ready for the vector-index step (sqlite-vec).

Design notes (Clean Code / SOLID):

* `EmbeddingClient` is a Protocol: any object that turns texts into vectors
  satisfies it. The llama.cpp HTTP client is one implementation; tests use
  a fake. Swapping embedding backends never touches the pipeline code.
* The HTTP transport is injectable, so tests never touch the network.
* The embedding model must be identical at ingest and query time (see
  wiki source SRC-2026-12-30-002). The model name and vector dimension
  are therefore recorded in the output file, so a stale index built by a
  different model is detectable instead of silently wrong.
* Pure stdlib, like chunker.py — no embedding runtime dependency here.
  The model itself runs in the llama-embed container (llama-server).
"""

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

from chunker import Chunk

DEFAULT_EMBEDDING_BATCH_SIZE = 32
DEFAULT_EMBEDDING_REQUEST_TIMEOUT_SECONDS = 120
DEFAULT_EMBEDDING_MODEL_NAME = "Qwen3-Embedding-0.6B-Q8_0"
EMBEDDINGS_OUTPUT_FILENAME = "embeddings.json"


class EmbeddingError(RuntimeError):
    """Raised when embedding fails or the server response is malformed."""


class EmbeddingClient(Protocol):
    """Turns texts into vectors in one shared embedding space."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed each text; return one vector per text, in the same order."""
        ...


# A transport posts one JSON payload to a URL and returns the parsed JSON
# response. Injecting it keeps LlamaCppEmbeddingClient testable offline.
JsonTransport = Callable[[str, dict, float], dict]


def urllib_json_transport(url: str, payload: dict, timeout_seconds: float) -> dict:
    """Default transport: POST `payload` as JSON, return parsed JSON."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise EmbeddingError(f"embedding server request to {url} failed: {error}") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise EmbeddingError(f"embedding server returned invalid JSON from {url}") from error


class LlamaCppEmbeddingClient:
    """Embedding client for llama.cpp's OpenAI-compatible /v1/embeddings."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = DEFAULT_EMBEDDING_REQUEST_TIMEOUT_SECONDS,
        transport: JsonTransport = urllib_json_transport,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"input": texts, "encoding_format": "float"}
        response = self.transport(
            f"{self.base_url}/v1/embeddings", payload, self.timeout_seconds
        )
        return parse_embedding_response(response, len(texts))


def parse_embedding_response(response: dict, expected_count: int) -> list[list[float]]:
    """Extract vectors from an OpenAI-style embeddings response, in order.

    Validates the count and that every entry carries a non-empty vector;
    a malformed response must fail loudly, never silently misalign
    vectors with their chunks.
    """
    data_entries = response.get("data")
    if not isinstance(data_entries, list) or len(data_entries) != expected_count:
        raise EmbeddingError(
            f"embedding server returned {len(data_entries) if isinstance(data_entries, list) else 'no'} "
            f"embeddings, expected {expected_count}"
        )
    vectors_by_index: dict[int, list[float]] = {}
    for entry in data_entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("embedding"), list) \
                or not entry["embedding"]:
            raise EmbeddingError("embedding server returned an entry without a vector")
        index = entry.get("index")
        if not isinstance(index, int) or not 0 <= index < expected_count:
            raise EmbeddingError(f"embedding server returned invalid index {index!r}")
        vectors_by_index[index] = entry["embedding"]
    if len(vectors_by_index) != expected_count:
        raise EmbeddingError("embedding server returned duplicate or missing indexes")
    return [vectors_by_index[index] for index in range(expected_count)]


@dataclass
class EmbeddedChunk:
    source: str
    heading_path: tuple[str, ...]
    index: int
    text: str
    embedding: list[float] = field(default_factory=list)


@dataclass
class EmbeddedCorpus:
    model_name: str
    dimension: int
    embedded_chunks: list[EmbeddedChunk] = field(default_factory=list)

    def to_jsonable(self) -> dict:
        return {
            "model": self.model_name,
            "dimension": self.dimension,
            "chunk_count": len(self.embedded_chunks),
            "chunks": [
                {
                    "source": embedded.source,
                    "heading_path": list(embedded.heading_path),
                    "index": embedded.index,
                    "text": embedded.text,
                    "embedding": embedded.embedding,
                }
                for embedded in self.embedded_chunks
            ],
        }


def apply_document_prompt(text: str, document_prompt: str) -> str:
    """Prepend a retrieval instruction, if one is configured.

    Some embedding models (e.g. Qwen3-Embedding) are trained to expect a
    task instruction; others ignore or dislike one. Keep it a config
    choice, not a baked-in assumption.
    """
    return f"{document_prompt} {text}" if document_prompt else text


def flatten_chunks(chunks_by_file: dict[str, list[Chunk]]) -> list[Chunk]:
    """All chunks in file order (chunk_corpus yields files sorted)."""
    return [chunk for chunks in chunks_by_file.values() for chunk in chunks]


def embed_chunks(
    chunks: list[Chunk],
    client: EmbeddingClient,
    document_prompt: str = "",
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
) -> list[EmbeddedChunk]:
    """Embed chunks in batches; validate one consistent vector dimension."""
    embedded_chunks: list[EmbeddedChunk] = []
    expected_dimension: int | None = None
    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start:batch_start + batch_size]
        vectors = client.embed_texts(
            [apply_document_prompt(chunk.text, document_prompt) for chunk in batch]
        )
        if len(vectors) != len(batch):
            raise EmbeddingError(
                f"embedding client returned {len(vectors)} vectors for {len(batch)} chunks"
            )
        for chunk, vector in zip(batch, vectors):
            if expected_dimension is None:
                if not vector:
                    raise EmbeddingError("embedding client returned an empty vector")
                expected_dimension = len(vector)
            elif len(vector) != expected_dimension:
                raise EmbeddingError(
                    f"inconsistent embedding dimension: expected {expected_dimension}, "
                    f"got {len(vector)} for {chunk.source}[{chunk.index}]"
                )
            embedded_chunks.append(EmbeddedChunk(
                source=chunk.source,
                heading_path=chunk.heading_path,
                index=chunk.index,
                text=chunk.text,
                embedding=vector,
            ))
    return embedded_chunks


def embed_corpus(
    chunks_by_file: dict[str, list[Chunk]],
    client: EmbeddingClient,
    model_name: str,
    document_prompt: str = "",
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
) -> EmbeddedCorpus:
    embedded_chunks = embed_chunks(
        flatten_chunks(chunks_by_file), client, document_prompt, batch_size
    )
    if not embedded_chunks:
        raise EmbeddingError("no chunks to embed")
    return EmbeddedCorpus(
        model_name=model_name,
        dimension=len(embedded_chunks[0].embedding),
        embedded_chunks=embedded_chunks,
    )


def write_embedded_corpus(output_path: str, embedded_corpus: EmbeddedCorpus) -> None:
    """Write the embedded corpus as JSON, creating parent directories."""
    try:
        parent_directory = os.path.dirname(output_path)
        if parent_directory:
            os.makedirs(parent_directory, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as output_file:
            json.dump(embedded_corpus.to_jsonable(), output_file)
    except OSError as error:
        raise EmbeddingError(f"could not write {output_path}: {error}") from error


def build_embedding_client_from_environment() -> LlamaCppEmbeddingClient:
    """Build the llama.cpp client from EMBEDDING_SERVER_URL (required)."""
    base_url = os.environ.get("EMBEDDING_SERVER_URL", "").strip()
    if not base_url:
        raise EmbeddingError("EMBEDDING_SERVER_URL is not set")
    return LlamaCppEmbeddingClient(base_url)


def embedding_model_name_from_environment() -> str:
    return os.environ.get("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL_NAME).strip() \
        or DEFAULT_EMBEDDING_MODEL_NAME
