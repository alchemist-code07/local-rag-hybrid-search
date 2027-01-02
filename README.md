# Local RAG with hybrid search and reranking

Ask questions about your own PDF, Markdown and text files, and see which passages the answer was based on. The models run on your machine through Ollama and sentence-transformers, so no API key is needed.

## How it works

```mermaid
flowchart LR
    A[PDF, Markdown, text] --> B[Chunks with source, page, heading]
    B --> C[(ChromaDB)]
    Q[Question] --> D[Vector search]
    Q --> E[BM25 keyword search]
    C --> D
    C --> E
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[Cross-encoder reranker]
    G --> H[llama3.2:3b answers from the top 3]
```

- **Chunking:** 120-word windows with 40 words of overlap. Markdown is split by heading first, PDFs page by page.
- **Embeddings:** `nomic-embed-text`, stored in ChromaDB. Only new or changed chunks are embedded again.
- **Retrieval:** vector search and BM25, combined with Reciprocal Rank Fusion, then reranked with `ms-marco-MiniLM-L-6-v2`.
- **Interface:** a command line chat and a Streamlit web app with file upload and sources.

## Run it

1. Install [Ollama](https://ollama.com).
2. `ollama pull nomic-embed-text`
3. `ollama pull llama3.2:3b`
4. `pip install -r requirements.txt`
5. `streamlit run app.py` (or `python rag.py` for the command line)

The reranker model is downloaded on the first question.

## Retrieval benchmark

Run with `python evaluate.py` over 110 chunks. The test documents in `data/` describe fictional products.

| Method | Standard k=3 | Hard k=3 | Hard k=6 | Exact k=3 |
|---|---|---|---|---|
| Vector search | 24/24 | 11/17 | 16/17 | 8/12 |
| Hybrid (BM25 + RRF) | 22/24 | 11/17 | 13/17 | 12/12 |
| Hybrid + reranker | 24/24 | 9/17 | 13/17 | 12/12 |

`k` is the number of chunks retrieved.

**What this shows:** keyword search helped on exact-term questions. On the hard set at k=3, adding the reranker dropped two paraphrased questions that hybrid search alone passed. Four questions that need two separate passages failed with all three methods. The app currently uses hybrid search with the reranker.

## Limitations

- The benchmark checks retrieval only, not whether the final answer is correct.
- The test sets are small and use made-up documents.
- `eval/hard_eval.py` expects an `eval/docs/` folder that is not in the repository. Use `evaluate.py`.
- Scanned PDFs are not read, because there is no OCR.
