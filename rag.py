import math
from pathlib import Path

import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"
DATA_DIR = Path(__file__).resolve().parent / "data"


def read_text_file(path: Path) -> str:
    """Read a UTF-8 plain-text or Markdown file."""
    return path.read_text(encoding="utf-8")


def read_pdf_file(path: Path) -> str:
    """Extract text from all pages of a PDF file."""
    reader = PdfReader(path)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


READERS = {
    ".txt": read_text_file,
    ".md": read_text_file,
    ".pdf": read_pdf_file,
}


# 1. LOAD + CHUNK: recursively read files in data/ (read-only) and split paragraphs into chunks
def load_chunks(data_dir: Path = DATA_DIR) -> list[str]:
    """Recursively load supported files from data_dir and split them into paragraph chunks."""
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
        reader = READERS.get(path.suffix.lower())
        if reader is None:
            continue
        try:
            text = reader(path).replace("\r\n", "\n")
        except Exception as exc:
            print(f"Warning: skipping {path}: {exc}")
            continue
        chunks.extend(p.strip() for p in text.split("\n\n") if p.strip())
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
