# Graph RAG Explorer

A Graph RAG (graph retrieval-augmented generation) app in Python. It extracts entities and relationships from your documents, stores them in a Neo4j knowledge graph, and answers questions by walking that graph. A LangChain vector RAG pipeline runs alongside it, so you can compare the two approaches.

**Live demo:** https://graph-rag-explorer.vercel.app

## Features

- **Knowledge graph extraction** with LangChain's `LLMGraphTransformer` and Groq
- **Multi-hop graph traversal** in Neo4j for questions that connect several facts
- **Global search** using Louvain community detection and map-reduce over community reports
- **Query router** that sends each question to vector, local graph or global search
- **Hybrid vector search** with Voyage AI embeddings, Qdrant, BM25 and reranking
- **Interactive graph view** in the browser
- **RAG evaluation** for retrieval and answer quality

## Tech stack

Python, Flask, LangChain, Groq, Neo4j, NetworkX, Qdrant, Voyage AI, Supabase, JavaScript

## Run locally

```bash
git clone https://github.com/massssssssssna/graph-rag-explorer.git
cd graph-rag-explorer
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Then open http://127.0.0.1:5000.

Set these in `.env`:

| Variable | Used for |
|---|---|
| `GROQ_API_KEY` | LLM answers and graph extraction |
| `VOYAGE_API_KEY` | Embeddings |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` | Knowledge graph |
| `QDRANT_URL`, `QDRANT_API_KEY` | Vector store (falls back to memory) |
| `SUPABASE_URL`, `SUPABASE_KEY` | Document metadata (optional) |

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/ingest` | Add a document to the graph |
| POST | `/api/query` | Ask a question |
| POST | `/api/query/routed` | Ask with automatic routing |
| GET | `/api/graph` | Get the graph |
| GET | `/api/communities` | Get detected communities |
| POST | `/api/lc/ingest`, `/api/lc/query` | Vector RAG pipeline |

[ROUTES.md](ROUTES.md) compares the retrievers on sample questions, including where the router gets it wrong.

## Author

[Massna Ijaz](https://github.com/massssssssssna), Machine Learning Engineer and Computer Vision Researcher
