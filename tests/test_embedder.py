"""Tests for deploy/ingest/embedder.py (embedding step).

Run from the repo root:  python3 -m unittest discover -s tests -v

No network is touched: the HTTP transport is injected, and the client
is replaced by a fake wherever the pipeline is exercised end to end.
"""

import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

INGEST_DIR = Path(__file__).resolve().parents[1] / "deploy" / "ingest"
sys.path.insert(0, str(INGEST_DIR))

from chunker import Chunk  # noqa: E402
from embedder import (  # noqa: E402
    EmbeddedChunk,
    EmbeddedCorpus,
    EmbeddingError,
    LlamaCppEmbeddingClient,
    build_embedding_client_from_environment,
    embed_chunks,
    embed_corpus,
    flatten_chunks,
    parse_embedding_response,
    urllib_json_transport,
    write_embedded_corpus,
)


def make_chunk(source="a.md", index=0, text="body text"):
    return Chunk(source=source, heading_path=("H",), index=index, text=text)


class FakeEmbeddingClient:
    """Deterministic client: one fixed-dimension vector per text."""

    def __init__(self, dimension=3, fail_on_call=None):
        self.dimension = dimension
        self.fail_on_call = fail_on_call
        self.calls = []

    def embed_texts(self, texts):
        self.calls.append(list(texts))
        if self.fail_on_call == len(self.calls):
            return [[0.0] * self.dimension for _ in texts][:-1]  # one short
        return [[float(len(text))] + [1.0] * (self.dimension - 1) for text in texts]


class ParseEmbeddingResponseTest(unittest.TestCase):
    def test_returns_vectors_in_index_order(self):
        response = {"data": [
            {"embedding": [3.0], "index": 2},
            {"embedding": [1.0], "index": 0},
            {"embedding": [2.0], "index": 1},
        ]}
        self.assertEqual(parse_embedding_response(response, 3), [[1.0], [2.0], [3.0]])

    def test_wrong_count_raises(self):
        with self.assertRaises(EmbeddingError):
            parse_embedding_response({"data": [{"embedding": [1.0], "index": 0}]}, 2)

    def test_missing_data_raises(self):
        with self.assertRaises(EmbeddingError):
            parse_embedding_response({}, 1)

    def test_entry_without_vector_raises(self):
        with self.assertRaises(EmbeddingError):
            parse_embedding_response({"data": [{"index": 0}]}, 1)

    def test_invalid_index_raises(self):
        with self.assertRaises(EmbeddingError):
            parse_embedding_response({"data": [{"embedding": [1.0], "index": 5}]}, 1)

    def test_duplicate_index_raises(self):
        response = {"data": [
            {"embedding": [1.0], "index": 0},
            {"embedding": [2.0], "index": 0},
        ]}
        with self.assertRaises(EmbeddingError):
            parse_embedding_response(response, 2)


class LlamaCppEmbeddingClientTest(unittest.TestCase):
    def test_posts_input_array_and_parses_response(self):
        seen = {}

        def fake_transport(url, payload, timeout):
            seen.update(url=url, payload=payload, timeout=timeout)
            return {"data": [
                {"embedding": [0.1, 0.2], "index": 0},
                {"embedding": [0.3, 0.4], "index": 1},
            ]}

        client = LlamaCppEmbeddingClient("http://embed:8080/", transport=fake_transport)
        self.assertEqual(client.embed_texts(["one", "two"]), [[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(seen["url"], "http://embed:8080/v1/embeddings")
        self.assertEqual(seen["payload"], {"input": ["one", "two"], "encoding_format": "float"})

    def test_empty_input_makes_no_request(self):
        def forbidden_transport(*_args):
            raise AssertionError("transport must not be called")

        client = LlamaCppEmbeddingClient("http://embed:8080", transport=forbidden_transport)
        self.assertEqual(client.embed_texts([]), [])


class UrllibJsonTransportTest(unittest.TestCase):
    def test_parses_json_response(self):
        class FakeResponse:
            def __init__(self, body):
                self._body = body

            def read(self):
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

        with mock.patch("urllib.request.urlopen", return_value=FakeResponse(b'{"data": []}')) as urlopen:
            self.assertEqual(urllib_json_transport("http://x/v1/embeddings", {}, 5), {"data": []})
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")

    def test_url_error_becomes_embedding_error(self):
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("connection refused")):
            with self.assertRaises(EmbeddingError):
                urllib_json_transport("http://x/v1/embeddings", {}, 5)


class EmbedChunksTest(unittest.TestCase):
    def test_batches_requests_and_preserves_metadata(self):
        client = FakeEmbeddingClient(dimension=3)
        chunks = [make_chunk(index=i, text=f"text {i}") for i in range(5)]
        embedded = embed_chunks(chunks, client, batch_size=2)
        self.assertEqual([len(call) for call in client.calls], [2, 2, 1])
        self.assertEqual(len(embedded), 5)
        self.assertEqual(embedded[3].index, 3)
        self.assertEqual(embedded[3].heading_path, ("H",))
        self.assertEqual(len(embedded[0].embedding), 3)

    def test_document_prompt_is_prepended(self):
        client = FakeEmbeddingClient()
        embed_chunks([make_chunk(text="body")], client, document_prompt="Represent:")
        self.assertEqual(client.calls, [["Represent: body"]])

    def test_no_prompt_leaves_text_unchanged(self):
        client = FakeEmbeddingClient()
        embed_chunks([make_chunk(text="body")], client)
        self.assertEqual(client.calls, [["body"]])

    def test_inconsistent_dimension_raises(self):
        class ShrinkingClient:
            def __init__(self):
                self.calls = 0

            def embed_texts(self, texts):
                self.calls += 1
                return [[0.0] * (3 if self.calls == 1 else 2) for _ in texts]

        with self.assertRaises(EmbeddingError):
            embed_chunks([make_chunk(index=0), make_chunk(index=1)], ShrinkingClient(),
                         batch_size=1)

    def test_short_client_result_raises(self):
        with self.assertRaises(EmbeddingError):
            embed_chunks([make_chunk(index=0), make_chunk(index=1)],
                         FakeEmbeddingClient(fail_on_call=1))


class EmbedCorpusTest(unittest.TestCase):
    def test_records_model_name_and_dimension(self):
        corpus = {"b.md": [make_chunk(source="b.md", index=0)],
                  "a.md": [make_chunk(source="a.md", index=0)]}
        embedded = embed_corpus(corpus, FakeEmbeddingClient(dimension=4),
                                model_name="test-model")
        self.assertEqual(embedded.model_name, "test-model")
        self.assertEqual(embedded.dimension, 4)
        self.assertEqual(len(embedded.embedded_chunks), 2)

    def test_empty_corpus_raises(self):
        with self.assertRaises(EmbeddingError):
            embed_corpus({}, FakeEmbeddingClient(), model_name="test-model")


class FlattenChunksTest(unittest.TestCase):
    def test_preserves_file_order(self):
        chunks = flatten_chunks({"b.md": [make_chunk(source="b.md")],
                                 "a.md": [make_chunk(source="a.md")]})
        self.assertEqual([chunk.source for chunk in chunks], ["b.md", "a.md"])


class WriteEmbeddedCorpusTest(unittest.TestCase):
    def test_round_trips_json_and_creates_parent_directories(self):
        embedded = EmbeddedCorpus(model_name="m", dimension=2, embedded_chunks=[
            EmbeddedChunk(source="a.md", heading_path=("H",), index=0,
                          text="t", embedding=[0.1, 0.2]),
        ])
        with tempfile.TemporaryDirectory() as d:
            output_path = os.path.join(d, "nested", "embeddings.json")
            write_embedded_corpus(output_path, embedded)
            with open(output_path, encoding="utf-8") as f:
                loaded = json.load(f)
        self.assertEqual(loaded["model"], "m")
        self.assertEqual(loaded["dimension"], 2)
        self.assertEqual(loaded["chunk_count"], 1)
        self.assertEqual(loaded["chunks"][0]["heading_path"], ["H"])
        self.assertEqual(loaded["chunks"][0]["embedding"], [0.1, 0.2])

    def test_unwritable_path_raises_embedding_error(self):
        with self.assertRaises(EmbeddingError):
            write_embedded_corpus("/nonexistent/definitely-missing/x.json",
                                  EmbeddedCorpus(model_name="m", dimension=1))


class EnvironmentClientTest(unittest.TestCase):
    def test_missing_url_raises(self):
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(EmbeddingError):
            build_embedding_client_from_environment()

    def test_builds_client_from_url(self):
        with mock.patch.dict(os.environ, {"EMBEDDING_SERVER_URL": "http://embed:8080"}):
            client = build_embedding_client_from_environment()
        self.assertEqual(client.base_url, "http://embed:8080")


if __name__ == "__main__":
    unittest.main()
