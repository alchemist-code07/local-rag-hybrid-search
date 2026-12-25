import math
import ollama

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


# 1. LOAD + CHUNK: each paragraph (separated by a blank line) is one chunk
def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [p.strip() for p in f.read().split("\n\n") if p.strip()]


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
    chunks = load_chunks("notes.txt")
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
