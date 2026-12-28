"""DocsPilot chunker — structural (header-aware) Markdown chunking.

Week 3, step 1 of the ingestion pipeline. Pure stdlib, no embedding or
vector-DB dependency, so it can be tested and tuned on its own:

    python3 chunker.py --docs-dir ../../docs/corpus          # dry-run report
    python3 chunker.py --docs-dir ../../docs/corpus --file docker-volumes.md

Strategy (see .llm-wiki/wiki/concepts/rag-chunking.md):
  * Split on Markdown headers; keep the heading breadcrumb so a retrieved
    chunk still knows where it came from.
  * Sections that exceed the token budget are split recursively:
    paragraphs -> sentences -> words.
  * Consecutive chunks within a section overlap, so a fact sitting on a
    chunk boundary is not lost from both halves.

Token counts are an approximation (~4 chars/token). Good enough for
budgeting against a context window; exact counting is an embedding-model
concern, not a chunking one.
"""

import argparse
import os
import re
import statistics
from dataclasses import dataclass

DEFAULT_MAX_TOKENS = 512
DEFAULT_OVERLAP_FRACTION = 0.15
# Provenance metadata, not answerable content.
EXCLUDED_FILES = {"ATTRIBUTION.md"}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_ANCHOR_RE = re.compile(r"\s*\{#[^}]*\}\s*$")  # Hugo-style {#anchor} suffixes
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""
    if not text:
        return 0
    return max(1, len(text) // 4)


@dataclass
class Chunk:
    source: str  # file name, e.g. "docker-volumes.md"
    heading_path: tuple = ()  # e.g. ("Docker volumes", "When to use volumes")
    index: int = 0  # sequential within the source file
    text: str = ""  # heading breadcrumb + body (when a heading exists)

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class Section:
    heading_path: tuple = ()
    body: str = ""


def _is_fence(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(("```", "~~~"))


def split_sections(text: str) -> list[Section]:
    """Split Markdown into sections on ATX headers, ignoring fenced code."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading text)
    body_lines: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(body_lines).strip()
        if body:
            sections.append(Section(heading_path=tuple(h for _, h in stack), body=body))

    for line in text.splitlines():
        if _is_fence(line):
            in_fence = not in_fence
            body_lines.append(line)
            continue
        match = None if in_fence else _HEADING_RE.match(line)
        heading = _ANCHOR_RE.sub("", match.group(2)).strip() if match else ""
        if match and heading:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            body_lines = []
        else:
            # Empty headings ("## " in the source) are junk: keep the body
            # with the current section instead of starting a new one.
            body_lines.append(line)
    flush()
    return sections


def _split_blocks(body: str) -> list[str]:
    """Split a section body into paragraph-sized blocks, keeping fenced
    code blocks intact."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in body.splitlines():
        if _is_fence(line):
            in_fence = not in_fence
            current.append(line)
            continue
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def _split_words(text: str, limit: int) -> list[str]:
    """Hard-split a single oversized sentence into word groups."""
    groups, current = [], []
    for word in text.split():
        candidate = " ".join(current + [word])
        if current and estimate_tokens(candidate) > limit:
            groups.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        groups.append(" ".join(current))
    return groups


def _make_units(body: str, limit: int) -> list[str]:
    """Break a section body into units that each fit the token limit:
    paragraphs, then sentences, then word groups."""
    units: list[str] = []
    for block in _split_blocks(body):
        if estimate_tokens(block) <= limit:
            units.append(block)
            continue
        for sentence in _SENTENCE_RE.split(block):
            sentence = sentence.strip()
            if not sentence:
                continue
            if estimate_tokens(sentence) <= limit:
                units.append(sentence)
            else:
                units.extend(_split_words(sentence, limit))
    return units


def _overlap_tail(units: list[str], overlap_tokens: int) -> list[str]:
    """Trailing units of a chunk worth carrying into the next one."""
    if overlap_tokens <= 0:
        return []
    tail, total = [], 0
    for unit in reversed(units):
        total += estimate_tokens(unit)
        if total > overlap_tokens:
            break
        tail.append(unit)
    tail.reverse()
    # Never duplicate the whole previous chunk.
    while len(tail) > 1 and sum(estimate_tokens(u) for u in tail) >= sum(
        estimate_tokens(u) for u in units
    ):
        tail.pop(0)
    return tail


def _pack_units(units: list[str], limit: int, overlap_tokens: int) -> list[str]:
    """Greedily pack units into chunks of at most `limit` tokens, carrying
    an overlap tail from each chunk into the next."""
    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        # Measure the joined text, not the sum of unit estimates: the
        # "\n\n" separators and floor-rounding push the joined estimate
        # above the sum (by up to ~1 token per unit).
        if current and estimate_tokens("\n\n".join(current + [unit])) > limit:
            chunks.append("\n\n".join(current))
            current = _overlap_tail(current, overlap_tokens)
            while current and estimate_tokens("\n\n".join(current + [unit])) > limit:
                current.pop(0)
        current.append(unit)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_section(section: Section, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Chunk one section, reserving room in the budget for its breadcrumb."""
    prefix = " > ".join(section.heading_path)
    # Reserve 2 tokens for the "\n\n" join between breadcrumb and body.
    body_limit = max_tokens - estimate_tokens(prefix) - 2 if prefix else max_tokens
    body_limit = max(64, body_limit)
    bodies = _pack_units(_make_units(section.body, body_limit), body_limit, overlap_tokens)
    if prefix:
        return [f"{prefix}\n\n{body}" for body in bodies]
    return bodies


def chunk_file(path: str, max_tokens: int = DEFAULT_MAX_TOKENS,
               overlap_tokens: int | None = None) -> list[Chunk]:
    if overlap_tokens is None:
        overlap_tokens = int(max_tokens * DEFAULT_OVERLAP_FRACTION)
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        raise RuntimeError(f"could not read {path}: {e}") from e
    chunks: list[Chunk] = []
    for section in split_sections(text):
        for chunk_text in chunk_section(section, max_tokens, overlap_tokens):
            chunks.append(Chunk(
                source=os.path.basename(path),
                heading_path=section.heading_path,
                index=len(chunks),
                text=chunk_text,
            ))
    return chunks


def chunk_corpus(docs_dir: str, max_tokens: int = DEFAULT_MAX_TOKENS,
                 overlap_tokens: int | None = None) -> dict[str, list[Chunk]]:
    """Chunk every .md file in `docs_dir`, sorted by file name."""
    result: dict[str, list[Chunk]] = {}
    try:
        names = sorted(os.listdir(docs_dir))
    except OSError as e:
        raise RuntimeError(f"could not list {docs_dir}: {e}") from e
    for name in names:
        if not name.endswith(".md") or name in EXCLUDED_FILES:
            continue
        path = os.path.join(docs_dir, name)
        if os.path.isfile(path):
            try:
                result[name] = chunk_file(path, max_tokens, overlap_tokens)
            except RuntimeError as e:
                print(f"Warning: {e}")
    return result


def _report(corpus: dict[str, list[Chunk]], max_tokens: int) -> None:
    total_chunks, all_tokens = 0, []
    for name, chunks in corpus.items():
        tokens = [c.tokens for c in chunks]
        all_tokens.extend(tokens)
        total_chunks += len(chunks)
        print(
            f"{name}: {len(chunks)} chunk(s), "
            f"min {min(tokens)} / median {int(statistics.median(tokens))} / "
            f"max {max(tokens)} tokens"
        )
    print(
        f"\n{len(corpus)} file(s), {total_chunks} chunk(s) total, "
        f"median {int(statistics.median(all_tokens))} tokens, "
        f"max {max(all_tokens)} tokens (budget {max_tokens})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run structural chunking report.")
    parser.add_argument("--docs-dir", default=os.environ.get("DOCS_DIR", "/docs"))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=None,
                        help="default: 15 percent of --max-tokens")
    parser.add_argument("--file", default=None,
                        help="print all chunks of this one file instead of the report")
    args = parser.parse_args()

    if args.file:
        try:
            chunks = chunk_file(os.path.join(args.docs_dir, args.file),
                                args.max_tokens, args.overlap_tokens)
        except OSError as e:
            raise SystemExit(f"Error: could not read {args.file}: {e}") from e
        for chunk in chunks:
            print(f"--- {chunk.source} [{chunk.index}] "
                  f"{' > '.join(chunk.heading_path) or '(preamble)'} "
                  f"({chunk.tokens} tokens) ---")
            print(chunk.text)
            print()
    else:
        _report(chunk_corpus(args.docs_dir, args.max_tokens, args.overlap_tokens),
                args.max_tokens)


if __name__ == "__main__":
    main()
