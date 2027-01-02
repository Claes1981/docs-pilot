"""DocsPilot retrieval — top-k search over the embedded corpus.

The ingest job writes $DATA_DIR/embeddings.json (model name, dimension,
and one vector per chunk). This module is the query side of the same
contract: load that file, embed the question with the same embedding
model, and rank chunks by cosine similarity.

Storage is deliberately plain JSON with brute-force cosine scoring: at
461 chunks a full scan runs in milliseconds, stays pure stdlib, and
needs no vector database. If the corpus grows far beyond that, swap
this module for sqlite-vec behind the same find_most_similar_chunks /
retrieve_top_chunks interface.

The api and ingest deployables share no code and never import each
other, so this module carries its own small llama.cpp embedding client
(mirroring deploy/ingest/embedder.py) rather than importing it.
"""

import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

DEFAULT_TOP_CHUNK_COUNT = 5
DEFAULT_EMBEDDING_REQUEST_TIMEOUT_SECONDS = 120
DEFAULT_EMBEDDING_MODEL_NAME = "Qwen3-Embedding-0.6B-Q8_0"
EMBEDDINGS_FILENAME = "embeddings.json"


class RetrievalError(RuntimeError):
    """Raised when the stored index or a query embedding is unusable."""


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


@dataclass
class ScoredChunk:
    chunk: EmbeddedChunk
    similarity_score: float


# ---------------------------------------------------------------------------
# Loading the stored index
# ---------------------------------------------------------------------------


def load_embedded_corpus(path: str) -> EmbeddedCorpus:
    """Load and validate an embeddings.json written by the ingest job.

    A malformed index must fail loudly here, never silently misalign
    vectors with their chunks at query time.
    """
    try:
        with open(path, encoding="utf-8") as input_file:
            payload = json.load(input_file)
    except OSError as error:
        raise RetrievalError(f"could not read embedded corpus at {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise RetrievalError(f"embedded corpus at {path} is not valid JSON: {error}") from error
    return parse_embedded_corpus(payload, path)


def parse_embedded_corpus(payload: dict, path: str = "<embeddings>") -> EmbeddedCorpus:
    """Validate a decoded embeddings.json payload into an EmbeddedCorpus."""
    if not isinstance(payload, dict):
        raise RetrievalError(f"embedded corpus at {path} is not a JSON object")
    model_name = payload.get("model")
    dimension = payload.get("dimension")
    raw_chunks = payload.get("chunks")
    if not isinstance(model_name, str) or not model_name:
        raise RetrievalError(f"embedded corpus at {path} has no model name")
    if not isinstance(dimension, int) or dimension <= 0:
        raise RetrievalError(f"embedded corpus at {path} has no valid dimension")
    if not isinstance(raw_chunks, list) or not raw_chunks:
        raise RetrievalError(f"embedded corpus at {path} contains no chunks")
    embedded_chunks = [
        parse_embedded_chunk(raw_chunk, dimension, chunk_position)
        for chunk_position, raw_chunk in enumerate(raw_chunks)
    ]
    return EmbeddedCorpus(
        model_name=model_name,
        dimension=dimension,
        embedded_chunks=embedded_chunks,
    )


def parse_embedded_chunk(raw_chunk: dict, expected_dimension: int, position: int) -> EmbeddedChunk:
    """Validate one chunk entry; every vector must match the recorded dimension."""
    if not isinstance(raw_chunk, dict):
        raise RetrievalError(f"chunk {position} is not a JSON object")
    source = raw_chunk.get("source")
    heading_path = raw_chunk.get("heading_path")
    index = raw_chunk.get("index")
    text = raw_chunk.get("text")
    embedding = raw_chunk.get("embedding")
    if not isinstance(source, str) or not source:
        raise RetrievalError(f"chunk {position} has no source")
    if not isinstance(heading_path, list) or not all(
        isinstance(heading, str) for heading in heading_path
    ):
        raise RetrievalError(f"chunk {position} ({source}) has an invalid heading_path")
    if not isinstance(index, int):
        raise RetrievalError(f"chunk {position} ({source}) has no valid index")
    if not isinstance(text, str):
        raise RetrievalError(f"chunk {position} ({source}) has no text")
    if not isinstance(embedding, list) or len(embedding) != expected_dimension:
        raise RetrievalError(
            f"chunk {position} ({source}) embedding dimension does not match "
            f"the recorded dimension {expected_dimension}"
        )
    return EmbeddedChunk(
        source=source,
        heading_path=tuple(heading_path),
        index=index,
        text=text,
        embedding=[float(component) for component in embedding],
    )


# ---------------------------------------------------------------------------
# Cosine ranking
# ---------------------------------------------------------------------------


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """Cosine similarity in [-1, 1]; magnitude does not matter, only direction."""
    if len(vector_a) != len(vector_b):
        raise RetrievalError(
            f"cannot compare vectors of different dimensions: "
            f"{len(vector_a)} vs {len(vector_b)}"
        )
    if not vector_a:
        raise RetrievalError("cannot compute cosine similarity of empty vectors")
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))
    if magnitude_a == 0.0 or magnitude_b == 0.0:
        raise RetrievalError("cannot compute cosine similarity for a zero vector")
    return dot_product / (magnitude_a * magnitude_b)


def find_most_similar_chunks(
    embedded_corpus: EmbeddedCorpus,
    query_vector: list[float],
    top_count: int = DEFAULT_TOP_CHUNK_COUNT,
) -> list[ScoredChunk]:
    """Rank every stored chunk by cosine similarity to the query vector."""
    if len(query_vector) != embedded_corpus.dimension:
        raise RetrievalError(
            f"query vector dimension {len(query_vector)} does not match the "
            f"index dimension {embedded_corpus.dimension} "
            f"(model {embedded_corpus.model_name}) — the query was embedded "
            f"with a different model than the index"
        )
    if top_count <= 0:
        raise RetrievalError(f"top_count must be positive, got {top_count}")
    scored_chunks = [
        ScoredChunk(
            chunk=embedded_chunk,
            similarity_score=cosine_similarity(query_vector, embedded_chunk.embedding),
        )
        for embedded_chunk in embedded_corpus.embedded_chunks
    ]
    # Python's sort is stable, so equal scores keep index-file order.
    scored_chunks.sort(key=lambda scored: scored.similarity_score, reverse=True)
    return scored_chunks[:top_count]


# ---------------------------------------------------------------------------
# Query-side embedding client (api-local; mirrors the ingest client)
# ---------------------------------------------------------------------------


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
        raise RetrievalError(f"embedding server request to {url} failed: {error}") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RetrievalError(f"embedding server returned invalid JSON from {url}") from error


class LlamaCppEmbeddingClient:
    """Query-side embedding client for llama.cpp's POST /v1/embeddings."""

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
    """Extract vectors from an OpenAI-style embeddings response, in order."""
    data_entries = response.get("data")
    if not isinstance(data_entries, list) or len(data_entries) != expected_count:
        raise RetrievalError(
            f"embedding server returned {len(data_entries) if isinstance(data_entries, list) else 'no'} "
            f"embeddings, expected {expected_count}"
        )
    vectors_by_index: dict[int, list[float]] = {}
    for entry in data_entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("embedding"), list) \
                or not entry["embedding"]:
            raise RetrievalError("embedding server returned an entry without a vector")
        index = entry.get("index")
        if not isinstance(index, int) or not 0 <= index < expected_count:
            raise RetrievalError(f"embedding server returned invalid index {index!r}")
        vectors_by_index[index] = entry["embedding"]
    if len(vectors_by_index) != expected_count:
        raise RetrievalError("embedding server returned duplicate or missing indexes")
    return [vectors_by_index[index] for index in range(expected_count)]


# ---------------------------------------------------------------------------
# End-to-end retrieval
# ---------------------------------------------------------------------------


def retrieve_top_chunks(
    question: str,
    embedding_client: EmbeddingClient,
    embedded_corpus: EmbeddedCorpus,
    top_count: int = DEFAULT_TOP_CHUNK_COUNT,
    query_prompt: str = "",
    expected_model_name: str | None = None,
) -> list[ScoredChunk]:
    """Embed the question with the index's model and return the top chunks.

    The embedding model must be identical at index and query time; when
    expected_model_name is given (e.g. from EMBEDDING_MODEL_NAME) a
    mismatch with the stored index fails loudly instead of returning
    meaningless rankings.
    """
    if expected_model_name and expected_model_name != embedded_corpus.model_name:
        raise RetrievalError(
            f"query embedding model {expected_model_name} does not match the "
            f"index model {embedded_corpus.model_name} — re-index or use the "
            f"same model at query time"
        )
    prompt_text = f"{query_prompt} {question}" if query_prompt else question
    query_vectors = embedding_client.embed_texts([prompt_text])
    if len(query_vectors) != 1:
        raise RetrievalError(
            f"embedding client returned {len(query_vectors)} vectors for one question"
        )
    return find_most_similar_chunks(embedded_corpus, query_vectors[0], top_count)


def build_embedding_client_from_environment() -> LlamaCppEmbeddingClient:
    """Build the llama.cpp client from EMBEDDING_SERVER_URL (required)."""
    base_url = os.environ.get("EMBEDDING_SERVER_URL", "").strip()
    if not base_url:
        raise RetrievalError("EMBEDDING_SERVER_URL is not set")
    return LlamaCppEmbeddingClient(base_url)


def embedding_model_name_from_environment() -> str:
    return os.environ.get("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL_NAME).strip() \
        or DEFAULT_EMBEDDING_MODEL_NAME


def default_embeddings_path() -> str:
    return os.path.join(os.environ.get("DATA_DIR", "/data"), EMBEDDINGS_FILENAME)
