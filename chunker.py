import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from transformers import AutoTokenizer

from config import CHUNK_OVERLAP, CHUNK_SIZE, HEADERS, INPUT_DIR, MIN_CHUNK_SIZE, MODEL_NAME

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[。！？.!?])\s+")
LIST_LINE_PATTERN = re.compile(r"^\s{0,3}(?:[-*+]|\d+[.)])\s+")
TABLE_LINE_PATTERN = re.compile(r"^\s*\|.*\|\s*$")
FENCE_START_PATTERN = re.compile(r"^\s*(```+|~~~+)")
MARKDOWN_HEADER_PATTERN = re.compile(r"^\s{0,3}#{1,6}\s+\S", re.MULTILINE)

BOOK_HEADER_PATTERNS = (
    re.compile(r"^\s*(?:part|book)\s+(?:[ivxlcdm]+|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b.*$", re.IGNORECASE),
    re.compile(r"^\s*chapter\s+(?:[ivxlcdm]+|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b.*$", re.IGNORECASE),
    re.compile(r"^\s*(?:prologue|epilogue|preface|introduction|appendix)\b.*$", re.IGNORECASE),
)

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=HEADERS,
    strip_headers=False,
)


def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def has_markdown_headers(text: str) -> bool:
    return bool(MARKDOWN_HEADER_PATTERN.search(text))


def looks_like_book_header(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False

    for pattern in BOOK_HEADER_PATTERNS:
        if pattern.match(stripped):
            return True

    if len(stripped) > 80:
        return False

    letters = [ch for ch in stripped if ch.isalpha()]
    if len(letters) < 4:
        return False

    word_count = len(stripped.split())
    if word_count > 10:
        return False

    return stripped == stripped.upper()


def build_header_path(metadata: dict[str, Any], fallback: str) -> str:
    headers = []
    for key in ("H1", "H2", "H3", "H4"):
        value = str(metadata.get(key, "")).strip()
        if value:
            headers.append(value)

    if headers:
        return " > ".join(headers)

    book_section = str(metadata.get("BOOK_SECTION", "")).strip()
    if book_section:
        return book_section

    return fallback


def token_sliding_window_split(text: str) -> list[str]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    total = len(token_ids)
    if total <= CHUNK_SIZE:
        return [text]
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    chunks: list[str] = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    start = 0

    while start < total:
        end = min(start + CHUNK_SIZE, total)
        chunk_text = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= total:
            break
        start += step

    return chunks


def is_code_fence_end(line: str, fence: str) -> bool:
    marker = fence[0]
    required = len(fence)
    return bool(re.match(rf"^\s*{re.escape(marker)}{{{required},}}\s*$", line))


def extract_markdown_blocks(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    i = 0

    while i < len(lines):
        line = lines[i]

        if not line.strip():
            i += 1
            continue

        fence_match = FENCE_START_PATTERN.match(line)
        if fence_match:
            fence = fence_match.group(1)
            start = i
            i += 1
            while i < len(lines) and not is_code_fence_end(lines[i], fence):
                i += 1
            if i < len(lines):
                i += 1
            blocks.append(("code", "\n".join(lines[start:i]).strip()))
            continue

        if TABLE_LINE_PATTERN.match(line):
            start = i
            i += 1
            while i < len(lines) and lines[i].strip() and TABLE_LINE_PATTERN.match(lines[i]):
                i += 1
            blocks.append(("table", "\n".join(lines[start:i]).strip()))
            continue

        if LIST_LINE_PATTERN.match(line):
            start = i
            i += 1
            while i < len(lines):
                current = lines[i]
                if not current.strip():
                    break
                if LIST_LINE_PATTERN.match(current) or re.match(r"^\s{2,}\S", current):
                    i += 1
                    continue
                break
            blocks.append(("list", "\n".join(lines[start:i]).strip()))
            continue

        start = i
        i += 1
        while i < len(lines):
            current = lines[i]
            if not current.strip():
                break
            if (
                FENCE_START_PATTERN.match(current)
                or TABLE_LINE_PATTERN.match(current)
                or LIST_LINE_PATTERN.match(current)
            ):
                break
            i += 1
        blocks.append(("paragraph", "\n".join(lines[start:i]).strip()))

    return [block for block in blocks if block[1]]


def extract_plain_text_blocks(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n+", text.strip())
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]


def split_paragraph_by_sentence(paragraph: str) -> list[str]:
    if count_tokens(paragraph) <= CHUNK_SIZE:
        return [paragraph]

    sentence_parts = [part.strip() for part in SENTENCE_SPLIT_PATTERN.split(paragraph.strip()) if part.strip()]
    if len(sentence_parts) <= 1:
        return token_sliding_window_split(paragraph)

    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for sentence in sentence_parts:
        sentence_tokens = count_tokens(sentence)

        if sentence_tokens > CHUNK_SIZE:
            if current_parts:
                chunks.append(" ".join(current_parts).strip())
                current_parts = []
                current_tokens = 0
            chunks.extend(token_sliding_window_split(sentence))
            continue

        if current_tokens + sentence_tokens <= CHUNK_SIZE:
            current_parts.append(sentence)
            current_tokens += sentence_tokens
        else:
            chunks.append(" ".join(current_parts).strip())
            current_parts = [sentence]
            current_tokens = sentence_tokens

    if current_parts:
        chunks.append(" ".join(current_parts).strip())

    return [chunk for chunk in chunks if chunk]


def split_block_recursively(block_type: str, block_text: str) -> list[str]:
    if count_tokens(block_text) <= CHUNK_SIZE:
        return [block_text]

    if block_type in {"code", "table", "list"}:
        return [block_text]

    sentence_chunks = split_paragraph_by_sentence(block_text)
    final_chunks: list[str] = []
    for chunk in sentence_chunks:
        if count_tokens(chunk) <= CHUNK_SIZE:
            final_chunks.append(chunk)
        else:
            final_chunks.extend(token_sliding_window_split(chunk))
    return final_chunks


def merge_small_chunks(chunks: list[str]) -> list[str]:
    if len(chunks) <= 1:
        return chunks

    merged: list[str] = []
    for chunk in chunks:
        if merged and count_tokens(chunk) < MIN_CHUNK_SIZE:
            candidate = f"{merged[-1]}\n\n{chunk}"
            if count_tokens(candidate) <= CHUNK_SIZE:
                merged[-1] = candidate
            else:
                merged.append(chunk)
        else:
            merged.append(chunk)
    return merged


def compose_chunks_from_blocks(blocks: list[tuple[str, str]]) -> list[str]:
    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    def flush_current() -> None:
        nonlocal current_parts, current_tokens
        if current_parts:
            chunks.append("\n\n".join(current_parts).strip())
            current_parts = []
            current_tokens = 0

    for block_type, block_text in blocks:
        split_blocks = split_block_recursively(block_type, block_text)

        for piece in split_blocks:
            piece_tokens = count_tokens(piece)

            if piece_tokens > CHUNK_SIZE:
                flush_current()
                chunks.append(piece)
                continue

            if current_tokens + piece_tokens <= CHUNK_SIZE:
                current_parts.append(piece)
                current_tokens += piece_tokens
            else:
                flush_current()
                current_parts.append(piece)
                current_tokens = piece_tokens

    flush_current()
    return merge_small_chunks([chunk for chunk in chunks if chunk])


def build_markdown_section_chunks(section_text: str) -> list[str]:
    blocks = extract_markdown_blocks(section_text)
    if not blocks:
        return []
    return compose_chunks_from_blocks(blocks)


def build_plain_text_section_chunks(section_text: str) -> list[str]:
    paragraph_blocks = [("paragraph", paragraph) for paragraph in extract_plain_text_blocks(section_text)]
    if not paragraph_blocks:
        return []
    return compose_chunks_from_blocks(paragraph_blocks)


def split_plain_text_sections(text: str, fallback_title: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []

    current_title = fallback_title
    current_lines: list[str] = []

    for line in lines:
        if looks_like_book_header(line):
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line.strip()
            current_lines = [line.strip()]
            continue

        current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_title, "\n".join(current_lines).strip()))

    if not sections and text.strip():
        sections.append((fallback_title, text.strip()))

    return sections


def build_chunk_metadata(
    file_path: Path,
    structure_type: str,
    header_path: str,
    section_index: int,
    section_chunk_index: int,
    file_chunk_index: int,
    content: str,
) -> dict[str, Any]:
    return {
        "file_name": file_path.name,
        "source_path": str(file_path),
        "structure_type": structure_type,
        "header_path": header_path,
        "section_index": section_index,
        "section_chunk_index": section_chunk_index,
        "chunk_id": file_chunk_index,
        "token_count": count_tokens(content),
    }


def add_prev_next_links(documents: list[Document]) -> None:
    for index, doc in enumerate(documents):
        doc.metadata["prev_chunk"] = index - 1 if index > 0 else None
        doc.metadata["next_chunk"] = index + 1 if index < len(documents) - 1 else None


def process_markdown_text(file_path: Path, text: str) -> list[Document]:
    sections = header_splitter.split_text(text)
    documents: list[Document] = []
    file_chunk_index = 0

    for section_index, section in enumerate(sections):
        header_path = build_header_path(section.metadata, fallback=file_path.stem)
        section_chunks = build_markdown_section_chunks(section.page_content)

        for section_chunk_index, chunk in enumerate(section_chunks):
            metadata = build_chunk_metadata(
                file_path=file_path,
                structure_type="markdown",
                header_path=header_path,
                section_index=section_index,
                section_chunk_index=section_chunk_index,
                file_chunk_index=file_chunk_index,
                content=chunk,
            )
            documents.append(Document(page_content=chunk, metadata=metadata))
            file_chunk_index += 1

    add_prev_next_links(documents)
    return documents


def process_plain_text(file_path: Path, text: str) -> list[Document]:
    sections = split_plain_text_sections(text, fallback_title=file_path.stem)
    documents: list[Document] = []
    file_chunk_index = 0

    for section_index, (section_title, section_text) in enumerate(sections):
        section_chunks = build_plain_text_section_chunks(section_text)

        for section_chunk_index, chunk in enumerate(section_chunks):
            metadata = build_chunk_metadata(
                file_path=file_path,
                structure_type="plain_text",
                header_path=section_title,
                section_index=section_index,
                section_chunk_index=section_chunk_index,
                file_chunk_index=file_chunk_index,
                content=chunk,
            )
            documents.append(Document(page_content=chunk, metadata=metadata))
            file_chunk_index += 1

    add_prev_next_links(documents)
    return documents


def process_file(file_path: str | Path) -> list[Document]:
    file_path = Path(file_path)
    text = file_path.read_text(encoding="utf-8")
    if has_markdown_headers(text):
        return process_markdown_text(file_path, text)
    return process_plain_text(file_path, text)


def process_all_documents(input_dir: str | Path = INPUT_DIR) -> list[Document]:
    input_dir = Path(input_dir)
    suffixes = {".md", ".markdown", ".txt", ".text"}
    files = sorted(path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)

    all_documents: list[Document] = []
    for file_path in files:
        all_documents.extend(process_file(file_path))
    return all_documents


def process_all_markdown(input_dir: str | Path = INPUT_DIR) -> list[Document]:
    # Backward-compatible name for ingest.py.
    return process_all_documents(input_dir)


if __name__ == "__main__":
    docs = process_all_documents()
    print("=" * 80)
    print("Total Chunks:", len(docs))
    print("=" * 80)
    for doc in docs[:3]:
        print(doc.metadata)
        print(doc.page_content[:300])
        print("-" * 80)
