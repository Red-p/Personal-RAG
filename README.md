# Personal RAG

**Local, offline** agentic RAG over your own PDF documents (Italian and English).

## Stack

The model used is Nemotron-3.5-Bolt-E4B, quantized to GGUF Q3_K_XL and served locally with `llama-server`. The agent is built with LangGraph and keeps a memory of the conversation.

For retrieval, documents are indexed in Qdrant (running in local mode). Embeddings come from bge-m3, which produces both 1024-dimension dense vectors and sparse ones, so search can match on meaning and on exact keywords. Results then go through bge-reranker-v2-m3, which sorts them by relevance before they reach the model.

Tesseract handles OCR for scanned PDFs and images, set up for Italian and English.

## Data pipeline (medallion)

The pipeline has three layers. The bronze layer is a registry of all the PDFs with their sha256 hashes, used to spot files that are new, changed or deleted. The silver layer extracts the text page by page, runs OCR on pages where the extracted text is poor, and uses the LLM to classify each document by type, date, issuer and amount. The gold layer holds the chunks and their embeddings, stored as Parquet. Qdrant is synced from gold incrementally and can be rebuilt from it at any time.

Processing is incremental, so only what changed gets rebuilt: a file, its metadata, or everything that depends on a new version of the chunker or the embedder.

## Retrieval

Documents are split into chunks of about 1500 characters, with 200 characters of overlap between one chunk and the next. The split doesn't land exactly on character 1500: the chunker looks for the nearest paragraph break, then the nearest end of a sentence, and only cuts mid-sentence if it finds neither.
Search is hybrid. Dense and sparse vectors are queried together in Qdrant and fused with RRF, which returns 30 candidates. A cross-encoder then reranks them, scores are normalized from 0 to 1, and anything below 30% of the top score is discarded. This also works across languages, so Italian queries find English documents and the other way around.

Retrieval works on two layers: the document chunks, and a summary wiki generated for each folder.

## Usage

```bash
python run_all.py                                  # full ingestion
.venv\Scripts\python.exe -m streamlit run app.py   # UI
```

Requirements: Windows, NVIDIA GPU (≥ 6 GB), Tesseract, PyTorch with CUDA installed separately.

## Future development

The first priority is better chunking, splitting documents by their structure or meaning instead of at a fixed length. At the same level is an MCP server that exposes the agent's tools (search, wiki, documents) so any MCP client can use them. After that comes multi-user support, with Keycloak handling login and roles, user permissions applied as Qdrant filters, and MCP tools that need a valid token. Image generation comes last: Z-Image-Turbo on stable-diffusion.cpp, with the text encoder on the CPU so it all fits in 6 GB of VRAM.
