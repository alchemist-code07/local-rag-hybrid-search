import re
from functools import lru_cache
from pathlib import Path

import chromadb
import ollama
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "docs"
CHUNK_SIZE = 120
CHUNK_OVERLAP = 40
CANDIDATE_K = 10
RRF_K = 60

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


def format_source(source: str, page: int = 0, heading: str = "") -> str:
    """Format a human-readable location label for headers and printed citations."""
    parts = [source]
    if page > 0:
        parts.append(f"Page {page}")
    if heading:
        parts.append(heading)
    return " | ".join(parts)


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


def make_chunk_dicts(body: str, source: str, page: int = 0, heading: str = "") -> list[dict]:
    """Split a section/page body and wrap each slice with source/page/heading metadata."""
    label = format_source(source, page=page, heading=heading)
    pieces = chunk_with_header(body, f"[{label}]")
    return [
        {"source": source, "page": page, "heading": heading, "text": piece}
        for piece in pieces
    ]


def chunk_text_file(path: Path, source: str | None = None) -> list[dict]:
    """Load a plain-text file and split it into overlapping chunk dictionaries."""
    src = source or path.name
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    return make_chunk_dicts(text, source=src)


def chunk_markdown_file(path: Path, source: str | None = None) -> list[dict]:
    """Split a Markdown file by headings (ignoring fenced code) and carry heading breadcrumbs."""
    src = source or path.name
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    chunks: list[dict] = []
    stack: list[tuple[int, str]] = []
    body_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    def flush_section() -> None:
        body = "\n".join(body_lines)
        trail = " > ".join(heading for _, heading in stack)
        chunks.extend(make_chunk_dicts(body, source=src, heading=trail))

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


def chunk_pdf_file(path: Path, source: str | None = None) -> list[dict]:
    """Chunk a PDF per page with page numbers and bookmark headings (when present)."""
    src = source or path.name
    reader = PdfReader(path)
    headings = extract_pdf_headings(reader)
    chunks: list[dict] = []
    for page_num, page in enumerate(reader.pages, 1):
        page_text = (page.extract_text() or "").replace("\r\n", "\n")
        trail = " > ".join(headings.get(page_num, []))
        chunks.extend(make_chunk_dicts(page_text, source=src, page=page_num, heading=trail))
    return chunks


LOADERS = {
    ".txt": chunk_text_file,
    ".md": chunk_markdown_file,
    ".pdf": chunk_pdf_file,
}


# 1. LOAD + CHUNK: recursively read files in data/ (read-only) with section/page boundaries
def load_chunks(data_dir: Path = DATA_DIR) -> list[dict]:
    """Recursively load supported files from data_dir into chunk dictionaries with unique IDs."""
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Directory '{data_dir}' was not found. Created an empty folder.")
        return []
    if not data_dir.is_dir():
        print(f"Error: '{data_dir}' exists but is not a directory.")
        return []

    chunks: list[dict] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            continue
        rel_source = path.relative_to(data_dir).as_posix()
        try:
            file_chunks = loader(path, rel_source)
        except Exception as exc:
            print(f"Warning: skipping {path}: {exc}")
            continue
        page_counts: dict[int, int] = {}
        for chunk in file_chunks:
            page = chunk["page"]
            idx = page_counts.get(page, 0)
            page_counts[page] = idx + 1
            chunk["id"] = f"{rel_source}:{page}:{idx}"
            chunks.append(chunk)
    return chunks


# 2. EMBED + STORE: compute vectors once and persist them in ChromaDB
def embed(text: str) -> list[float]:
    return ollama.embed(model=EMBED_MODEL, input=text)["embeddings"][0]


def build_index(data_dir: Path = DATA_DIR, db_path: Path = DB_PATH):
    """Sync chunks from data_dir into a persistent ChromaDB collection."""
    chunks = load_chunks(data_dir)
    if not chunks:
        return None

    client = chromadb.PersistentClient(path=str(db_path))
    col = client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    stored = col.get(include=["documents", "metadatas"])
    old_docs = dict(zip(stored["ids"], stored["documents"]))
    old_meta = dict(zip(stored["ids"], stored["metadatas"]))

    stale_ids = list(set(old_docs) - {c["id"] for c in chunks})
    if stale_ids:
        col.delete(ids=stale_ids)

    to_upsert = []
    for c in chunks:
        meta = {"source": c["source"], "page": c["page"], "heading": c["heading"]}
        if old_docs.get(c["id"]) == c["text"] and old_meta.get(c["id"]) == meta:
            continue
        to_upsert.append((c, meta))

    for start in range(0, len(to_upsert), 64):
        batch = to_upsert[start:start + 64]
        embeddings = ollama.embed(
            model=EMBED_MODEL,
            input=["search_document: " + c["text"] for c, _ in batch],
        )["embeddings"]
        col.upsert(
            ids=[c["id"] for c, _ in batch],
            documents=[c["text"] for c, _ in batch],
            embeddings=embeddings,
            metadatas=[meta for _, meta in batch],
        )
    return col


# 3. RETRIEVE: combine vector similarity and BM25 keyword matches via RRF
def vector_search(question: str, index, k: int = 3) -> list[dict]:
    count = index.count()
    if count == 0 or k <= 0:
        return []
    res = index.query(
        query_embeddings=[embed("search_query: " + question)],
        n_results=min(k, count),
    )
    return [
        {
            "id": chunk_id,
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "heading": meta["heading"],
        }
        for chunk_id, doc, meta in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0]
        )
    ]


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word/number tokens for BM25 matching."""
    return re.findall(r"\w+", text.lower())


def all_chunks(index) -> list[dict]:
    """Fetch all stored chunks and metadata from ChromaDB for keyword scoring."""
    res = index.get(include=["documents", "metadatas"])
    return [
        {
            "id": chunk_id,
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "heading": meta["heading"],
        }
        for chunk_id, doc, meta in zip(
            res["ids"], res["documents"], res["metadatas"]
        )
    ]


def keyword_search(question: str, chunks: list[dict], k: int) -> list[dict]:
    """Rank chunks with BM25 and drop results with zero question-word overlap."""
    if not chunks or k <= 0:
        return []
    words = set(tokenize(question))
    if not words:
        return []
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    scores = bm25.get_scores(tokenize(question))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in order if words & set(tokenize(chunks[i]["text"]))][:k]


def fuse(result_lists: list[list[dict]], k: int, c: int = RRF_K) -> list[dict]:
    """Reciprocal Rank Fusion: combine rankings using positions only."""
    scores: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for results in result_lists:
        for rank, chunk in enumerate(results, 1):
            scores[chunk["id"]] = scores.get(chunk["id"], 0.0) + 1 / (c + rank)
            by_id[chunk["id"]] = chunk
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [by_id[i] for i in best]


def hybrid_search(question: str, index, k: int = 3, wide: int = CANDIDATE_K) -> list[dict]:
    """Fuse vector search and BM25 keyword search candidates with RRF."""
    pool = max(wide, k)
    return fuse(
        [
            vector_search(question, index, pool),
            keyword_search(question, all_chunks(index), pool),
        ],
        k,
    )


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load the local CrossEncoder model once on first query."""
    return CrossEncoder(RERANK_MODEL)


def rerank(question: str, chunks: list[dict], k: int) -> list[dict]:
    """Score (question, chunk) pairs together with a CrossEncoder and keep top k."""
    if not chunks or k <= 0:
        return []
    scores = get_reranker().predict([(question, c["text"]) for c in chunks])
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in order[:k]]


def retrieve(question: str, index, k: int = 3, wide: int = CANDIDATE_K) -> list[dict]:
    """Fetch top hybrid candidates, then rerank them carefully down to k."""
    pool = max(wide, k)
    return rerank(question, hybrid_search(question, index, k=pool, wide=pool), k)


# 4. GENERATE: ask the LLM to answer using only those chunks
def answer(question, chunks):
    context = "\n\n".join(c["text"] for c in chunks)
    prompt = (
        "Answer using only the context below. "
        "If the answer is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    reply = ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}])
    return reply["message"]["content"]


def print_sources(chunks: list[dict]) -> None:
    """Print deduplicated file, page, and heading locations directly from chunk metadata."""
    labels = list(dict.fromkeys(
        format_source(c["source"], page=c["page"], heading=c["heading"])
        for c in chunks
    ))
    print("\n--- sources ---")
    for n, label in enumerate(labels, 1):
        print(f"[{n}] {label}")


def main():
    index = build_index()
    if index is None:
        print(f"No readable content found. Add .txt, .md, or .pdf files to '{DATA_DIR}' and re-run.")
        return
    print(f"Ready: {index.count()} chunks in '{DB_PATH.name}/'. Type 'exit' to quit.")

    while True:
        question = input("\nAsk: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        found = retrieve(question, index)
        print("\n--- retrieved ---")
        for c in found:
            print("-", c["text"][:80].replace("\n", " "))
        print("\n--- answer ---")
        print(answer(question, found))
        print_sources(found)


if __name__ == "__main__":
    main()
