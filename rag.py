import math
import re
from pathlib import Path

import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"
DATA_DIR = Path(__file__).resolve().parent / "data"
CHUNK_SIZE = 120
CHUNK_OVERLAP = 30

FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping word windows while preserving original formatting."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and 0 <= overlap < size")
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []

    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        end = min(start + size, len(words))
        chunks.append(text[words[start].start():words[end - 1].end()])
        if end == len(words):
            break
    return chunks


def chunk_with_header(
    body: str,
    header: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Chunk body text and prepend a topic/location header to every resulting chunk."""
    if not body.strip():
        return []
    if not header:
        return split_text(body, size=size, overlap=overlap)
    body_size = max(size - len(header.split()), overlap + 1)
    return [f"{header}\n{piece}" for piece in split_text(body, size=body_size, overlap=overlap)]


def chunk_text_file(path: Path) -> list[str]:
    """Load a plain-text file and split it into overlapping chunks with source header."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return chunk_with_header(text, f"[{path.name}]")


def chunk_markdown_file(path: Path) -> list[str]:
    """Split a Markdown file by headings (ignoring fenced code) and carry heading breadcrumbs."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    chunks: list[str] = []
    stack: list[tuple[int, str]] = []
    body_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    def flush_section() -> None:
        body = "\n".join(body_lines)
        trail = " > ".join(heading for _, heading in stack)
        header = f"[{path.name} | {trail}]" if trail else f"[{path.name}]"
        chunks.extend(chunk_with_header(body, header))

    for line in text.splitlines():
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char, fence_len = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                fence_char, fence_len = None, 0
            body_lines.append(line)
            continue

        heading_match = HEADING_RE.match(line) if fence_char is None else None
        if heading_match:
            flush_section()
            body_lines.clear()
            level = len(heading_match.group(1))
            heading = f"{heading_match.group(1)} {heading_match.group(2).strip()}"
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            continue

        body_lines.append(line)

    flush_section()
    return chunks


def extract_pdf_headings(reader: PdfReader) -> dict[int, list[str]]:
    """Map 1-based PDF page numbers to active outline/bookmark breadcrumbs."""
    try:
        outline = reader.outline
    except Exception:
        return {}
    if not outline:
        return {}

    events: list[tuple[int, list[str]]] = []

    def walk(items, trail: list[str]) -> None:
        last_title: str | None = None
        for item in items:
            if isinstance(item, list):
                sub_trail = [*trail, last_title] if last_title else trail
                walk(item, sub_trail)
                continue
            title = getattr(item, "title", None)
            if not title:
                continue
            clean_title = " ".join(str(title).split())
            last_title = clean_title
            try:
                page_idx = reader.get_destination_page_number(item)
            except Exception:
                page_idx = None
            if page_idx is not None and page_idx >= 0:
                events.append((page_idx + 1, [*trail, clean_title]))

    walk(outline, [])
    if not events:
        return {}

    events.sort(key=lambda e: e[0])
    by_page: dict[int, list[str]] = {}
    active_trail: list[str] = []
    idx = 0
    for page_num in range(1, len(reader.pages) + 1):
        while idx < len(events) and events[idx][0] == page_num:
            active_trail = events[idx][1]
            idx += 1
        if active_trail:
            by_page[page_num] = active_trail
    return by_page


def chunk_pdf_file(path: Path) -> list[str]:
    """Chunk a PDF per page with page numbers and bookmark headings (when present)."""
    reader = PdfReader(path)
    headings = extract_pdf_headings(reader)
    chunks: list[str] = []
    for page_num, page in enumerate(reader.pages, 1):
        page_text = (page.extract_text() or "").replace("\r\n", "\n")
        trail = " > ".join(headings.get(page_num, []))
        header = f"[{path.name} | Page {page_num} | {trail}]" if trail else f"[{path.name} | Page {page_num}]"
        chunks.extend(chunk_with_header(page_text, header))
    return chunks


LOADERS = {
    ".txt": chunk_text_file,
    ".md": chunk_markdown_file,
    ".pdf": chunk_pdf_file,
}


# 1. LOAD + CHUNK: recursively read files in data/ (read-only) with section/page boundaries
def load_chunks(data_dir: Path = DATA_DIR) -> list[str]:
    """Recursively load supported files from data_dir into overlapping, topic-labeled chunks."""
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Directory '{data_dir}' was not found. Created an empty folder.")
        return []
    if not data_dir.is_dir():
        print(f"Error: '{data_dir}' exists but is not a directory.")
        return []

    chunks = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            continue
        try:
            chunks.extend(loader(path))
        except Exception as exc:
            print(f"Warning: skipping {path}: {exc}")
            continue
    return chunks


# 2. EMBED: turn text into a list of numbers that captures its meaning
def embed(text):
    return ollama.embed(model=EMBED_MODEL, input=text)["embeddings"][0]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


# 3. RETRIEVE: find the chunks closest in meaning to the question
def retrieve(question, index, k=2):
    q = embed("search_query: " + question)
    ranked = sorted(index, key=lambda item: cosine(q, item[1]), reverse=True)
    return [chunk for chunk, _ in ranked[:k]]


# 4. GENERATE: ask the LLM to answer using only those chunks
def answer(question, chunks):
    context = "\n\n".join(chunks)
    prompt = (
        "Answer using only the context below. "
        "If the answer is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    reply = ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}])
    return reply["message"]["content"]


def main():
    chunks = load_chunks()
    if not chunks:
        print(f"No readable content found. Add .txt, .md, or .pdf files to '{DATA_DIR}' and re-run.")
        return
    index = [(c, embed("search_document: " + c)) for c in chunks]
    print(f"Indexed {len(index)} chunks. Type 'exit' to quit.")

    while True:
        question = input("\nAsk: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        found = retrieve(question, index)
        print("\n--- retrieved ---")
        for c in found:
            print("-", c[:80])
        print("\n--- answer ---")
        print(answer(question, found))


if __name__ == "__main__":
    main()
