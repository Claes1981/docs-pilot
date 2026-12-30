"""Tests for deploy/ingest/ingest.py (the dry-run entry point).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

INGEST_DIR = Path(__file__).resolve().parents[1] / "deploy" / "ingest"
sys.path.insert(0, str(INGEST_DIR))

import ingest  # noqa: E402
from embedder import EmbeddingError  # noqa: E402


class FakeEmbeddingClient:
    def embed_texts(self, texts):
        return [[0.1, 0.2] for _ in texts]


class IngestMainTest(unittest.TestCase):
    def test_reports_chunk_stats_for_corpus(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.md"), "w", encoding="utf-8") as f:
                f.write("# H\n\nbody\n")
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"DOCS_DIR": d}), redirect_stdout(out):
                ingest.main()
        self.assertIn("a.md: 1 chunk(s)", out.getvalue())
        self.assertIn("Dry run only", out.getvalue())

    def test_embeds_and_writes_embeddings_json_when_server_url_set(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.md"), "w", encoding="utf-8") as f:
                f.write("# H\n\nbody\n")
            with tempfile.TemporaryDirectory() as data_dir:
                out = io.StringIO()
                with mock.patch.dict(os.environ, {
                        "DOCS_DIR": d, "DATA_DIR": data_dir,
                        "EMBEDDING_SERVER_URL": "http://embed:8080"}), \
                     mock.patch.object(ingest, "build_embedding_client_from_environment",
                                       return_value=FakeEmbeddingClient()), \
                     redirect_stdout(out):
                    ingest.main()
                self.assertIn("Embedded 1 chunk(s)", out.getvalue())
                with open(os.path.join(data_dir, "embeddings.json"),
                          encoding="utf-8") as f:
                    loaded = __import__("json").load(f)
                self.assertEqual(loaded["chunk_count"], 1)
                self.assertEqual(loaded["chunks"][0]["embedding"], [0.1, 0.2])

    def test_embedding_failure_exits_with_error(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.md"), "w", encoding="utf-8") as f:
                f.write("# H\n\nbody\n")
            out = io.StringIO()
            with mock.patch.dict(os.environ, {
                    "DOCS_DIR": d, "EMBEDDING_SERVER_URL": "http://embed:8080"}), \
                 mock.patch.object(ingest, "build_embedding_client_from_environment",
                                   side_effect=EmbeddingError("no server")), \
                 redirect_stdout(out), \
                 self.assertRaises(SystemExit) as ctx:
                ingest.main()
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn("Error: no server", out.getvalue())

    def test_missing_docs_dir_exits_with_error(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"DOCS_DIR": "/nonexistent/definitely-missing"}), \
                redirect_stdout(out), \
                self.assertRaises(SystemExit) as ctx:
            ingest.main()
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Error: corpus directory", out.getvalue())


if __name__ == "__main__":
    unittest.main()
