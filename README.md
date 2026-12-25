# simple-rag

A minimal RAG app in plain Python that runs locally with Ollama. No frameworks, no vector database.

## How it works
load notes -> split into paragraphs -> embed -> retrieve closest -> LLM answers

## Run
1. Install Ollama from https://ollama.com
2. `ollama pull nomic-embed-text` and `ollama pull llama3.2:3b`
3. `pip install -r requirements.txt`
4. `python rag.py`

## Roadmap
- [ ] Load multiple files and PDFs
- [ ] Better chunking with overlap
- [ ] Save embeddings in a vector database (Chroma)
- [ ] Show sources in answers
- [ ] Hybrid search (BM25 + vectors)
- [ ] Evaluation set for retrieval
- [ ] Web UI
