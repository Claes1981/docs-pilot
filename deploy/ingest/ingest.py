"""DocsPilot ingest — skeleton (course week 2).

Week 3 replaces this with the real ingestion pipeline:
  1. read the markdown corpus from /docs
  2. structural chunking on headers
  3. embed the chunks (same embedding model as query time!)
  4. write the vector index to /data
"""

import os


def main():
    docs_dir = os.environ.get("DOCS_DIR", "/docs")
    count = 0
    if os.path.isdir(docs_dir):
        try:
            count = sum(1 for f in os.listdir(docs_dir) if f.endswith(".md"))
        except OSError as e:
            print(f"Warning: could not list {docs_dir}: {e}")

    print(f"Ingest skeleton: found {count} markdown document(s) in {docs_dir}.")
    print("Week 3: chunk -> embed -> index.")


if __name__ == "__main__":
    main()
