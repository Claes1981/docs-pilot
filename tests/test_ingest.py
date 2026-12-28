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
