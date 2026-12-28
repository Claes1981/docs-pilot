"""DocsPilot ingest — week 3, chunking step.

Pipeline:
  1. read the markdown corpus from /docs
  2. structural chunking on headers (chunker.chunk_corpus)
  3. embed the chunks (same embedding model as query time!)  <- next
  4. write the vector index to /data                          <- next

For now this runs a dry-run chunking report only: no embeddings,
no vector index. See chunker.py --help for tuning knobs.
"""

import os
import sys

from chunker import _report, chunk_corpus


def main() -> None:
    docs_dir = os.environ.get("DOCS_DIR", "/docs")
    if not os.path.isdir(docs_dir):
        print(f"Error: corpus directory {docs_dir} not found.")
        sys.exit(1)
    try:
        corpus = chunk_corpus(docs_dir)
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)
    _report(corpus, 512)
    print("Dry run only: chunk -> embed -> index (embed/index next).")


if __name__ == "__main__":
    main()
