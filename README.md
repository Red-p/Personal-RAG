# Personal RAG

**Ask questions to your own documents, without them ever leaving your PC.**

I had years of PDFs scattered across folders: bills, contracts, payslips, manuals, scanned receipts, half in Italian and half in English. Finding "how much did I pay for electricity last March?" meant opening twenty files. Uploading all of that to a cloud chatbot was not an option.

So I built this: a fully **local, offline** agentic RAG that runs on a consumer laptop GPU (6 GB of VRAM) and answers questions about my documents, citing where it found the answer.

## Stack

- **LLM:** Nemotron-3.5-Bolt-E4B, quantized to GGUF Q3_K_XL and served with `llama-server`. I picked it because it's small enough to fit next to the embedder and reranker on 6 GB and still good at tool calling.
- **Agent:** LangGraph, with conversation memory, so follow-up questions like "and the year before?" work. To save context, past turns keep only the question, the answer and a note of which tools were called and which files were read.
- **Vector store:** Local Qdrant.
- **Embeddings:** bge-m3, which gives both dense (1024-d) and sparse vectors in one pass. Dense catches meaning, sparse catches exact words like invoice numbers, tax codes and names.
- **Reranker:** bge-reranker-v2-m3, which does the final sort before anything reaches the model.
- **OCR:** Tesseract (ita + eng) for scanned PDFs.

## Data pipeline (medallion)

I borrowed the bronze/silver/gold pattern from data engineering, because re-embedding everything every time I added one bill got old fast.

- 🥉 **Bronze:** a registry of every PDF with its sha256. It's how the pipeline knows what's new, changed or deleted.
- 🥈 **Silver:** text extracted page by page. Pages with poor text (usually scans) go through OCR. The LLM then classifies each document by **type, date, issuer and amount**, which makes questions like "all invoices from 2024" possible. The folder wiki is built from here.
- 🥇 **Gold:** chunks and embeddings stored as Parquet. Qdrant is synced from here incrementally and can be rebuilt from scratch at any time, so the vector DB is disposable and gold is the source of truth for the chunks.

Everything is incremental. Change a file and only that file gets rebuilt. Bump the chunker or embedder version and only what depends on it gets reprocessed.

## Retrieval

**Chunking.** About 1500 characters per chunk with 200 of overlap. The chunker cuts at the last paragraph or sentence break in the second half of the window, and falls back to a hard cut at 1500 characters.

**Hybrid search.** Dense and sparse queries run together in Qdrant and are fused with RRF into 30 candidates. The cross-encoder reranks them, scores are normalized to 0–1, anything below 30% of the top score is dropped, and at most 5 chunks reach the model. Fewer, better chunks mean a small model gets confused less.

**Cross-language.** Ask in Italian, find English documents, and vice versa. That was a must for my mixed archive.

**Two layers.** Besides the chunks, every folder gets an auto-generated summary wiki. Broad questions ("what's in my insurance folder?") hit the wiki, and precise ones hit the chunks.

## Usage

```bash
python run_all.py                                  # full ingestion
.venv\Scripts\python.exe -m streamlit run app.py   # chat UI
```

## What's next

1. **Smarter chunking:** split by document structure and meaning instead of fixed length. A bill and a contract shouldn't be cut the same way.
2. **MCP server:** expose the agent's tools (search, wiki, documents) so any MCP client can use my archive.
3. **Multi-user:** Keycloak for login and roles, permissions applied as Qdrant filters, and MCP tools that require a valid token.
4. **Image generation, just for fun:** Z-Image-Turbo on stable-diffusion.cpp, with the text encoder on the CPU so everything still fits in 6 GB.
