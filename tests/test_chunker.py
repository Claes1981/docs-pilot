"""Tests for deploy/ingest/chunker.py.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "ingest"))

import chunker  # noqa: E402


class EstimateTokensTest(unittest.TestCase):
    def test_empty_text_is_zero(self):
        self.assertEqual(chunker.estimate_tokens(""), 0)

    def test_about_four_characters_per_token(self):
        self.assertEqual(chunker.estimate_tokens("abcd"), 1)
        self.assertEqual(chunker.estimate_tokens("abcdefgh"), 2)

    def test_short_text_never_zero(self):
        self.assertEqual(chunker.estimate_tokens("ab"), 1)


class SplitSectionsTest(unittest.TestCase):
    def test_splits_on_headers_with_nested_breadcrumb(self):
        text = "# Top\n\nbody one\n\n## Sub\n\nbody two\n\n# Next\n\nbody three\n"
        sections = chunker.split_sections(text)
        self.assertEqual(
            [s.heading_path for s in sections],
            [("Top",), ("Top", "Sub"), ("Next",)],
        )
        self.assertEqual([s.body for s in sections], ["body one", "body two", "body three"])

    def test_preamble_before_first_heading_has_empty_path(self):
        sections = chunker.split_sections("intro text\n\n# Title\n\nbody\n")
        self.assertEqual(sections[0].heading_path, ())
        self.assertEqual(sections[0].body, "intro text")

    def test_header_inside_fenced_code_block_is_body(self):
        text = "# Real\n\n```\n# not a heading\n```\n\nstill body\n"
        sections = chunker.split_sections(text)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading_path, ("Real",))
        self.assertIn("# not a heading", sections[0].body)

    def test_empty_heading_keeps_body_with_previous_section(self):
        text = "## Heading\n\nbody\n\n## \n\nmore body\n"
        sections = chunker.split_sections(text)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading_path, ("Heading",))
        self.assertIn("more body", sections[0].body)

    def test_hugo_anchor_suffix_is_stripped(self):
        sections = chunker.split_sections(
            "## Why Kubernetes {#why-you-need-kubernetes}\n\nbody\n"
        )
        self.assertEqual(sections[0].heading_path, ("Why Kubernetes",))

    def test_trailing_closing_hashes_are_stripped(self):
        sections = chunker.split_sections("## Title ##\n\nbody\n")
        self.assertEqual(sections[0].heading_path, ("Title",))

    def test_empty_document_has_no_sections(self):
        self.assertEqual(chunker.split_sections(""), [])


class ChunkFileTest(unittest.TestCase):
    def _write(self, directory, name, text):
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_metadata_breadcrumb_and_indices(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "doc.md", "# Title\n\nbody one\n\n## Sub\n\nbody two\n")
            chunks = chunker.chunk_file(path)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].source, "doc.md")
        self.assertEqual(chunks[0].heading_path, ("Title",))
        self.assertEqual(chunks[0].index, 0)
        self.assertTrue(chunks[0].text.startswith("Title\n\nbody one"))
        self.assertEqual(chunks[1].heading_path, ("Title", "Sub"))
        self.assertEqual(chunks[1].index, 1)

    def test_preamble_chunk_has_no_breadcrumb_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "doc.md", "intro only\n")
            chunks = chunker.chunk_file(path)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].heading_path, ())
        self.assertEqual(chunks[0].text, "intro only")

    def test_missing_file_raises_runtime_error(self):
        with self.assertRaises(RuntimeError):
            chunker.chunk_file("/nonexistent/definitely-missing.md")

    def test_oversized_section_respects_budget(self):
        body = "\n\n".join(f"Paragraph {i} with some words in it." for i in range(40))
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "doc.md", f"# Big\n\n{body}\n")
            chunks = chunker.chunk_file(path, max_tokens=128, overlap_tokens=0)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk.tokens, 128)

    def test_single_long_sentence_is_word_split(self):
        words = " ".join(f"word{i}" for i in range(200))
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "doc.md", f"# Big\n\n{words}\n")
            chunks = chunker.chunk_file(path, max_tokens=128, overlap_tokens=0)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk.tokens, 128)
        # No words lost or duplicated by the hard split.
        recovered = " ".join(c.text.split("\n\n", 1)[1] for c in chunks).split()
        self.assertEqual(recovered, words.split())

    def test_overlap_carries_tail_into_next_chunk(self):
        paragraphs = [f"aaaa bbbb cccc dddd {i}" for i in range(16)]
        body = "\n\n".join(paragraphs)
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "doc.md", f"# Big\n\n{body}\n")
            chunks = chunker.chunk_file(path, max_tokens=64, overlap_tokens=16)
        self.assertGreater(len(chunks), 1)
        # The last paragraph of the first chunk must reappear in the second.
        last_of_first = chunks[0].text.rsplit("\n\n", 1)[-1]
        self.assertIn(last_of_first, chunks[1].text)


class ChunkCorpusTest(unittest.TestCase):
    def test_sorted_excludes_attribution_and_non_markdown(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("b.md", "a.md", "ATTRIBUTION.md", "notes.txt"):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write("# H\n\nbody\n")
            corpus = chunker.chunk_corpus(d)
        self.assertEqual(list(corpus), ["a.md", "b.md"])

    def test_missing_directory_raises_runtime_error(self):
        with self.assertRaises(RuntimeError):
            chunker.chunk_corpus("/nonexistent/definitely-missing")

    def test_empty_directory_returns_empty_corpus(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(chunker.chunk_corpus(d), {})


class ReportAndMainTest(unittest.TestCase):
    def test_report_prints_per_file_and_summary(self):
        corpus = {"a.md": [chunker.Chunk(source="a.md", text="hello world")]}
        out = io.StringIO()
        with redirect_stdout(out):
            chunker.print_chunk_report(corpus, 512)
        self.assertIn("a.md: 1 chunk(s)", out.getvalue())
        self.assertIn("1 file(s), 1 chunk(s) total", out.getvalue())
        self.assertIn("(budget 512)", out.getvalue())

    def test_report_handles_empty_corpus(self):
        out = io.StringIO()
        with redirect_stdout(out):
            chunker.print_chunk_report({}, 512)
        self.assertIn("0 file(s), 0 chunk(s) total", out.getvalue())

    def test_main_report_mode(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.md"), "w", encoding="utf-8") as f:
                f.write("# H\n\nbody\n")
            out = io.StringIO()
            with mock.patch.object(sys, "argv", ["chunker.py", "--docs-dir", d]), \
                    redirect_stdout(out):
                chunker.main()
        self.assertIn("a.md: 1 chunk(s)", out.getvalue())

    def test_main_file_mode_prints_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a.md"), "w", encoding="utf-8") as f:
                f.write("# H\n\nbody text\n")
            out = io.StringIO()
            with mock.patch.object(
                sys, "argv", ["chunker.py", "--docs-dir", d, "--file", "a.md"]
            ), redirect_stdout(out):
                chunker.main()
        self.assertIn("--- a.md [0] H", out.getvalue())
        self.assertIn("body text", out.getvalue())


if __name__ == "__main__":
    unittest.main()
