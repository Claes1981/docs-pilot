"""Tests for deploy/api/retrieval.py (cosine top-k over embeddings.json).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "api"))

from retrieval import (  # noqa: E402
    EmbeddedChunk,
    EmbeddedCorpus,
    LlamaCppEmbeddingClient,
    RetrievalError,
    cosine_similarity,
    find_most_similar_chunks,
    load_embedded_corpus,
    parse_embedded_corpus,
    parse_embedding_response,
    retrieve_top_chunks,
)


def sample_corpus() -> EmbeddedCorpus:
    """Three chunks: two axis-aligned, one diagonal."""
    return EmbeddedCorpus(
        model_name="test-model",
        dimension=2,
        embedded_chunks=[
            EmbeddedChunk("docker-engine.md", ("Engine",), 0, "x axis", [1.0, 0.0]),
            EmbeddedChunk("k8s-pods.md", ("Pods",), 0, "y axis", [0.0, 1.0]),
            EmbeddedChunk("docker-compose.md", ("Compose",), 1, "diagonal", [1.0, 1.0]),
        ],
    )


class FakeEmbeddingClient:
    """Returns one fixed vector per call, regardless of the input text."""

    def __init__(self, vector):
        self.vector = vector
        self.seen_texts = []

    def embed_texts(self, texts):
        self.seen_texts.extend(texts)
        return [list(self.vector) for _ in texts]


class CosineSimilarityTest(unittest.TestCase):
    def test_identical_direction_scores_one(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0)

    def test_orthogonal_vectors_score_zero(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_opposite_vectors_score_minus_one(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)

    def test_mismatched_dimensions_raise(self):
        with self.assertRaises(RetrievalError):
            cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])

    def test_zero_vector_raises(self):
        with self.assertRaises(RetrievalError):
            cosine_similarity([0.0, 0.0], [1.0, 0.0])

    def test_empty_vectors_raise(self):
        with self.assertRaises(RetrievalError):
            cosine_similarity([], [])


class FindMostSimilarChunksTest(unittest.TestCase):
    def test_ranks_by_similarity_descending(self):
        ranked = find_most_similar_chunks(sample_corpus(), [1.0, 0.0], top_count=3)
        self.assertEqual(
            [scored.chunk.source for scored in ranked],
            ["docker-engine.md", "docker-compose.md", "k8s-pods.md"],
        )
        self.assertGreater(ranked[0].similarity_score, ranked[1].similarity_score)

    def test_top_count_limits_results(self):
        ranked = find_most_similar_chunks(sample_corpus(), [1.0, 0.0], top_count=2)
        self.assertEqual(len(ranked), 2)

    def test_top_count_larger_than_corpus_returns_all(self):
        ranked = find_most_similar_chunks(sample_corpus(), [1.0, 0.0], top_count=10)
        self.assertEqual(len(ranked), 3)

    def test_query_dimension_mismatch_raises(self):
        with self.assertRaises(RetrievalError):
            find_most_similar_chunks(sample_corpus(), [1.0, 0.0, 0.0])

    def test_non_positive_top_count_raises(self):
        with self.assertRaises(RetrievalError):
            find_most_similar_chunks(sample_corpus(), [1.0, 0.0], top_count=0)


class LoadEmbeddedCorpusTest(unittest.TestCase):
    def _payload(self):
        return {
            "model": "test-model",
            "dimension": 2,
            "chunk_count": 1,
            "chunks": [
                {
                    "source": "docker-engine.md",
                    "heading_path": ["Engine", "Install"],
                    "index": 3,
                    "text": "body text",
                    "embedding": [0.5, 0.5],
                }
            ],
        }

    def test_parses_valid_payload(self):
        corpus = parse_embedded_corpus(self._payload())
        self.assertEqual(corpus.model_name, "test-model")
        self.assertEqual(corpus.dimension, 2)
        chunk = corpus.embedded_chunks[0]
        self.assertEqual(chunk.heading_path, ("Engine", "Install"))
        self.assertEqual(chunk.index, 3)

    def test_loads_from_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "embeddings.json"
            path.write_text(json.dumps(self._payload()), encoding="utf-8")
            corpus = load_embedded_corpus(str(path))
        self.assertEqual(len(corpus.embedded_chunks), 1)

    def test_missing_file_raises(self):
        with self.assertRaises(RetrievalError):
            load_embedded_corpus("/nonexistent/embeddings.json")

    def test_chunk_dimension_mismatch_raises(self):
        payload = self._payload()
        payload["chunks"][0]["embedding"] = [0.5, 0.5, 0.5]
        with self.assertRaises(RetrievalError):
            parse_embedded_corpus(payload)

    def test_empty_chunk_list_raises(self):
        payload = self._payload()
        payload["chunks"] = []
        with self.assertRaises(RetrievalError):
            parse_embedded_corpus(payload)

    def test_missing_model_raises(self):
        payload = self._payload()
        del payload["model"]
        with self.assertRaises(RetrievalError):
            parse_embedded_corpus(payload)


class ParseEmbeddingResponseTest(unittest.TestCase):
    def test_returns_vectors_in_index_order(self):
        response = {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        }
        self.assertEqual(parse_embedding_response(response, 2), [[1.0, 0.0], [0.0, 1.0]])

    def test_wrong_count_raises(self):
        with self.assertRaises(RetrievalError):
            parse_embedding_response({"data": [{"index": 0, "embedding": [1.0]}]}, 2)


class LlamaCppEmbeddingClientTest(unittest.TestCase):
    def test_posts_to_embeddings_endpoint(self):
        captured = {}

        def fake_transport(url, payload, timeout_seconds):
            captured["url"] = url
            captured["payload"] = payload
            return {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}

        client = LlamaCppEmbeddingClient("http://embedding:8080/", transport=fake_transport)
        vectors = client.embed_texts(["how do I run a container?"])
        self.assertEqual(vectors, [[1.0, 0.0]])
        self.assertEqual(captured["url"], "http://embedding:8080/v1/embeddings")
        self.assertEqual(captured["payload"]["input"], ["how do I run a container?"])


class RetrieveTopChunksTest(unittest.TestCase):
    def test_embeds_question_and_returns_top_chunks(self):
        client = FakeEmbeddingClient([1.0, 0.0])
        ranked = retrieve_top_chunks("question", client, sample_corpus(), top_count=2)
        self.assertEqual(client.seen_texts, ["question"])
        self.assertEqual(ranked[0].chunk.source, "docker-engine.md")
        self.assertEqual(len(ranked), 2)

    def test_query_prompt_is_prepended(self):
        client = FakeEmbeddingClient([1.0, 0.0])
        retrieve_top_chunks("question", client, sample_corpus(), query_prompt="Instruct: search")
        self.assertEqual(client.seen_texts, ["Instruct: search question"])

    def test_expected_model_mismatch_raises(self):
        client = FakeEmbeddingClient([1.0, 0.0])
        with self.assertRaises(RetrievalError):
            retrieve_top_chunks(
                "question", client, sample_corpus(), expected_model_name="other-model"
            )

    def test_expected_model_match_passes(self):
        client = FakeEmbeddingClient([1.0, 0.0])
        ranked = retrieve_top_chunks(
            "question", client, sample_corpus(), expected_model_name="test-model"
        )
        self.assertEqual(len(ranked), 3)


if __name__ == "__main__":
    unittest.main()
