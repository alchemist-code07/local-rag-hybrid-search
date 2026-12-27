# simple-rag

A minimal RAG app in plain Python that runs locally with Ollama. No frameworks, no vector database.

## How it works
load notes -> split into paragraphs -> embed -> retrieve closest -> LLM answers

## Run
1. Install Ollama from https://ollama.com
2. `ollama pull nomic-embed-text` and `ollama pull llama3.2:3b`
3. `pip install -r requirements.txt`
4. `python rag.py`
5. Or launch the web UI: `streamlit run app.py`

## Roadmap
- [x] Load multiple files and PDFs
- [x] Better chunking with overlap
- [x] Save embeddings in a vector database (Chroma)
- [x] Show sources in answers
- [x] Hybrid search (BM25 + vectors)
- [x] Evaluation set for retrieval
- [x] Web UI

## Retrieval Benchmark

Measured via `python evaluate.py` across 110 indexed chunks in ChromaDB (`nomic-embed-text`):

| Method | Standard k=3 | Standard k=6 | Hard k=3 | Hard k=6 | Exact k=3 | Exact k=6 |
|---|---|---|---|---|---|---|
| Vector search (ChromaDB) | 24/24 (1.00), MRR 0.93 | 24/24 (1.00), MRR 0.93 | 12/17 (0.71), MRR 0.58 | 17/17 (1.00), MRR 0.64 | 8/12 (0.67), MRR 0.57 | 11/12 (0.92), MRR 0.62 |
| Hybrid search (BM25 + RRF, wide=10) | 22/24 (0.92), MRR 0.88 | 24/24 (1.00), MRR 0.90 | 11/17 (0.65), MRR 0.44 | 13/17 (0.76), MRR 0.47 | 12/12 (1.00), MRR 0.81 | 12/12 (1.00), MRR 0.81 |
| Hybrid + Reranker (`ms-marco-MiniLM-L-6-v2`, k=10 pool) | 24/24 (1.00), MRR 0.96 | 24/24 (1.00), MRR 0.96 | 9/17 (0.53), MRR 0.38 | 14/17 (0.82), MRR 0.45 | 12/12 (1.00), MRR 0.96 | 12/12 (1.00), MRR 0.96 |
