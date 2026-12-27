"""Score plain vector search on the hard questions. Needs ollama and pypdf.
Usage: python hard_eval.py"""
import json
import math
from pathlib import Path

import ollama
from pypdf import PdfReader

HERE = Path(__file__).parent
MODEL = "nomic-embed-text"
SIZE, OVERLAP = 120, 40


def load_chunks():
    chunks = []
    for path in sorted((HERE / "docs").iterdir()):
        if path.suffix == ".pdf":
            pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        else:
            pages = [path.read_text(encoding="utf-8")]
        for text in pages:
            words = text.split()
            for start in range(0, len(words), SIZE - OVERLAP):
                chunks.append((path.name, " ".join(words[start:start + SIZE])))
                if start + SIZE >= len(words):
                    break
    return chunks


def embed(text):
    return ollama.embed(model=MODEL, input=text)["embeddings"][0]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def main():
    cases = json.loads((HERE / "hard_questions.json").read_text(encoding="utf-8"))
    chunks = load_chunks()
    vectors = [embed("search_document: " + text) for _, text in chunks]
    ranked = []
    for case in cases:
        q = embed("search_query: " + case["question"])
        order = sorted(range(len(chunks)), key=lambda i: cosine(q, vectors[i]), reverse=True)
        ranked.append([chunks[i] for i in order])

    for k in (3, 6):
        passed = 0
        print(f"\nTop {k}:")
        for case, order in zip(cases, ranked):
            missing = [e for e in case["evidence"] if not any(e in t for _, t in order[:k])]
            if missing:
                print(f"  MISS ({case['trap']}): {case['question']}")
            else:
                passed += 1
        print(f"  all evidence found: {passed}/{len(cases)} ({len(chunks)} chunks)")


if __name__ == "__main__":
    main()
