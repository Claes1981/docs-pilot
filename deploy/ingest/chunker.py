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
# A section body never gets a budget below this, even when a long
# breadcrumb eats most of the chunk budget.
MINIMUM_BODY_TOKENS = 64
# Tokens reserved for the "\n\n" join between breadcrumb and body.
BREADCRUMB_JOIN_TOKEN_RESERVE = 2
CHUNK_SEPARATOR = "\n\n"
BREADCRUMB_SEPARATOR = " > "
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
    heading_path: tuple[str, ...] = ()  # e.g. ("Docker volumes", "When to use volumes")
    index: int = 0  # sequential within the source file
    text: str = ""  # heading breadcrumb + body (when a heading exists)

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class Section:
    heading_path: tuple[str, ...] = ()
    body: str = ""


def is_code_fence_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(("```", "~~~"))


def split_sections(text: str) -> list[Section]:
    """Split Markdown into sections on ATX headers, ignoring fenced code."""
    sections: list[Section] = []
    heading_stack: list[tuple[int, str]] = []  # (heading level, heading text)
    current_body_lines: list[str] = []
    inside_fenced_code_block = False

    def append_current_section() -> None:
        body = "\n".join(current_body_lines).strip()
        if body:
            heading_path = tuple(heading_text for _, heading_text in heading_stack)
            sections.append(Section(heading_path=heading_path, body=body))

    for line in text.splitlines():
        if is_code_fence_line(line):
            inside_fenced_code_block = not inside_fenced_code_block
            current_body_lines.append(line)
            continue
        match = None if inside_fenced_code_block else _HEADING_RE.match(line)
        heading = _ANCHOR_RE.sub("", match.group(2)).strip() if match else ""
        if match and heading:
            append_current_section()
            heading_level = len(match.group(1))
            while heading_stack and heading_stack[-1][0] >= heading_level:
                heading_stack.pop()
            heading_stack.append((heading_level, heading))
            current_body_lines = []
        else:
            # Empty headings ("## " in the source) are junk: keep the body
            # with the current section instead of starting a new one.
            current_body_lines.append(line)
    append_current_section()
    return sections


def split_body_into_blocks(body: str) -> list[str]:
    """Split a section body into paragraph-sized blocks, keeping fenced
    code blocks intact."""
    paragraph_blocks: list[str] = []
    current_block_lines: list[str] = []
    inside_fenced_code_block = False
    for line in body.splitlines():
        if is_code_fence_line(line):
            inside_fenced_code_block = not inside_fenced_code_block
            current_block_lines.append(line)
            continue
        if not line.strip() and not inside_fenced_code_block:
            if current_block_lines:
                paragraph_blocks.append("\n".join(current_block_lines).strip())
                current_block_lines = []
        else:
            current_block_lines.append(line)
    if current_block_lines:
        paragraph_blocks.append("\n".join(current_block_lines).strip())
    return [block for block in paragraph_blocks if block]


def split_sentence_into_word_groups(sentence: str, token_limit: int) -> list[str]:
    """Hard-split a single oversized sentence into word groups."""
    word_groups: list[str] = []
    current_words: list[str] = []
    for word in sentence.split():
        candidate = " ".join(current_words + [word])
        if current_words and estimate_tokens(candidate) > token_limit:
            word_groups.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)
    if current_words:
        word_groups.append(" ".join(current_words))
    return word_groups


def make_sized_units(body: str, token_limit: int) -> list[str]:
    """Break a section body into units that each fit the token limit:
    paragraphs, then sentences, then word groups."""
    sized_units: list[str] = []
    for block in split_body_into_blocks(body):
        if estimate_tokens(block) <= token_limit:
            sized_units.append(block)
            continue
        for sentence in _SENTENCE_RE.split(block):
            sentence = sentence.strip()
            if not sentence:
                continue
            if estimate_tokens(sentence) <= token_limit:
                sized_units.append(sentence)
            else:
                sized_units.extend(split_sentence_into_word_groups(sentence, token_limit))
    return sized_units


def estimate_total_tokens(units: list[str]) -> int:
    """Sum of the per-unit token estimates (approximation only)."""
    return sum(estimate_tokens(unit) for unit in units)


def join_chunk_units(units: list[str]) -> str:
    return CHUNK_SEPARATOR.join(units)


def select_overlap_tail(chunk_units: list[str], overlap_tokens: int) -> list[str]:
    """Trailing units of a chunk worth carrying into the next one."""
    if overlap_tokens <= 0:
        return []
    tail_units: list[str] = []
    accumulated_tokens = 0
    for unit in reversed(chunk_units):
        accumulated_tokens += estimate_tokens(unit)
        if accumulated_tokens > overlap_tokens:
            break
        tail_units.append(unit)
    tail_units.reverse()
    # Never duplicate the whole previous chunk.
    while len(tail_units) > 1 and estimate_total_tokens(tail_units) >= estimate_total_tokens(chunk_units):
        tail_units.pop(0)
    return tail_units


def pack_units_into_chunk_texts(units: list[str], token_limit: int, overlap_tokens: int) -> list[str]:
    """Greedily pack units into chunks of at most `token_limit` tokens,
    carrying an overlap tail from each chunk into the next."""
    chunk_texts: list[str] = []
    current_units: list[str] = []
    for unit in units:
        # Measure the joined text, not the sum of unit estimates: the
        # "\n\n" separators and floor-rounding push the joined estimate
        # above the sum (by up to ~1 token per unit).
        if current_units and estimate_tokens(join_chunk_units(current_units + [unit])) > token_limit:
            chunk_texts.append(join_chunk_units(current_units))
            current_units = select_overlap_tail(current_units, overlap_tokens)
            while current_units and estimate_tokens(join_chunk_units(current_units + [unit])) > token_limit:
                current_units.pop(0)
        current_units.append(unit)
    if current_units:
        chunk_texts.append(join_chunk_units(current_units))
    return chunk_texts


def chunk_section(section: Section, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Chunk one section, reserving room in the budget for its breadcrumb."""
    breadcrumb = BREADCRUMB_SEPARATOR.join(section.heading_path)
    body_limit = (
        max_tokens - estimate_tokens(breadcrumb) - BREADCRUMB_JOIN_TOKEN_RESERVE
        if breadcrumb
        else max_tokens
    )
    body_limit = max(MINIMUM_BODY_TOKENS, body_limit)
    body_texts = pack_units_into_chunk_texts(
        make_sized_units(section.body, body_limit), body_limit, overlap_tokens
    )
    if breadcrumb:
        return [f"{breadcrumb}{CHUNK_SEPARATOR}{body_text}" for body_text in body_texts]
    return body_texts


def chunk_file(file_path: str, max_tokens: int = DEFAULT_MAX_TOKENS,
               overlap_tokens: int | None = None) -> list[Chunk]:
    if overlap_tokens is None:
        overlap_tokens = int(max_tokens * DEFAULT_OVERLAP_FRACTION)
    try:
        with open(file_path, encoding="utf-8") as markdown_file:
            text = markdown_file.read()
    except OSError as error:
        raise RuntimeError(f"could not read {file_path}: {error}") from error
    chunks: list[Chunk] = []
    for section in split_sections(text):
        for chunk_text in chunk_section(section, max_tokens, overlap_tokens):
            chunks.append(Chunk(
                source=os.path.basename(file_path),
                heading_path=section.heading_path,
                index=len(chunks),
                text=chunk_text,
            ))
    return chunks


def chunk_corpus(docs_dir: str, max_tokens: int = DEFAULT_MAX_TOKENS,
                 overlap_tokens: int | None = None) -> dict[str, list[Chunk]]:
    """Chunk every .md file in `docs_dir`, sorted by file name."""
    chunks_by_file: dict[str, list[Chunk]] = {}
    try:
        file_names = sorted(os.listdir(docs_dir))
    except OSError as error:
        raise RuntimeError(f"could not list {docs_dir}: {error}") from error
    for file_name in file_names:
        if not file_name.endswith(".md") or file_name in EXCLUDED_FILES:
            continue
        file_path = os.path.join(docs_dir, file_name)
        if os.path.isfile(file_path):
            try:
                chunks_by_file[file_name] = chunk_file(file_path, max_tokens, overlap_tokens)
            except RuntimeError as error:
                print(f"Warning: {error}")
    return chunks_by_file


def print_chunk_report(chunks_by_file: dict[str, list[Chunk]], max_tokens: int) -> None:
    total_chunk_count = 0
    all_token_counts: list[int] = []
    for file_name, chunks in chunks_by_file.items():
        token_counts = [chunk.tokens for chunk in chunks]
        if not token_counts:
            print(f"{file_name}: 0 chunk(s)")
            continue
        all_token_counts.extend(token_counts)
        total_chunk_count += len(chunks)
        print(
            f"{file_name}: {len(chunks)} chunk(s), "
            f"min {min(token_counts)} / median {int(statistics.median(token_counts))} / "
            f"max {max(token_counts)} tokens"
        )
    if not all_token_counts:
        print(f"\n{len(chunks_by_file)} file(s), 0 chunk(s) total (budget {max_tokens})")
        return
    print(
        f"\n{len(chunks_by_file)} file(s), {total_chunk_count} chunk(s) total, "
        f"median {int(statistics.median(all_token_counts))} tokens, "
        f"max {max(all_token_counts)} tokens (budget {max_tokens})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run structural chunking report.")
    parser.add_argument("--docs-dir", default=os.environ.get("DOCS_DIR", "/docs"))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=None,
                        help="default: 15 percent of --max-tokens")
    parser.add_argument("--file", default=None,
                        help="print all chunks of this one file instead of the report")
    parsed_arguments = parser.parse_args()

    if parsed_arguments.file:
        try:
            chunks = chunk_file(
                os.path.join(parsed_arguments.docs_dir, parsed_arguments.file),
                parsed_arguments.max_tokens,
                parsed_arguments.overlap_tokens,
            )
        except RuntimeError as error:
            raise SystemExit(f"Error: {error}") from error
        for chunk in chunks:
            breadcrumb = BREADCRUMB_SEPARATOR.join(chunk.heading_path) or "(preamble)"
            print(f"--- {chunk.source} [{chunk.index}] {breadcrumb} "
                  f"({chunk.tokens} tokens) ---")
            print(chunk.text)
            print()
    else:
        print_chunk_report(
            chunk_corpus(parsed_arguments.docs_dir, parsed_arguments.max_tokens,
                         parsed_arguments.overlap_tokens),
            parsed_arguments.max_tokens,
        )


if __name__ == "__main__":
    main()
