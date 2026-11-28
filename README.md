# 🧠 RAGEverything

**Local, offline** agentic RAG over your own PDF documents (Italian and English).

## 🧰 Stack

- **LLM**: NVIDIA Nemotron-3.5-Bolt-E4B (GGUF Q3_K_XL) on `llama-server` (llama.cpp) in router mode, with sleep mode (KV cache saved to disk, VRAM freed)
- **Agent**: LangGraph (agent ↔ tools) with conversation memory
- **Vector DB**: Qdrant in local mode (no server, no Docker)
- **Embeddings**: BAAI/bge-m3, dense (1024 dim) + sparse
- **Reranker**: BAAI/bge-reranker-v2-m3 (cross-encoder)
- **OCR**: Tesseract (ita+eng)
- **UI**: Streamlit

## 🥉🥈🥇 Data pipeline (medallion)

- **Bronze**: registry of the PDFs with sha256 hashes, to detect new, changed or deleted files
- **Silver**: per-page text; OCR on pages with low-quality text; LLM document classification (type, date, issuer, amount)
- **Gold**: chunks + embeddings stored as Parquet
- **Qdrant**: incremental sync from gold, rebuildable at any time

Processing is incremental: only what changed is rebuilt (files, metadata, chunker or embedder version).

## 🔎 Retrieval

- **Chunking**: 1500 characters with 200 overlap, cut at paragraph or sentence boundaries, metadata header in every chunk
- **Hybrid search**: dense + sparse vectors fused with **RRF** in Qdrant (30 candidates)
- **Reranking**: cross-encoder, scores normalized 0-1, results below 30% of the top score discarded
- **Cross-lingual**: Italian queries on English documents and vice versa
- **Filters**: folder, file, language
- **Context expansion**: chunks adjacent to the matched one
- **Two layers**: document chunks + a summary wiki generated per folder (totals, counts, summaries); changes proposed by the agent require approval

## 🔒 Privacy

- No external calls: telemetry disabled, Hugging Face in offline mode
- The agent can only access the data folder

## 🚀 Usage

```bash
python run_all.py                                  # full ingestion
.venv\Scripts\python.exe -m streamlit run app.py   # UI
```

Requirements: Windows, NVIDIA GPU (≥ 6 GB), Tesseract, PyTorch with CUDA installed separately.

## 🚧 In progress / to verify

- Configurable paths (currently hardcoded)
- Structure-aware or semantic chunking
- Retrieval evaluation (recall, MRR)
- Support for formats beyond PDF
- Automated tests
- Delta/Iceberg table format instead of plain Parquet

## 🔮 Future development

- 🎨 **Image generation**: Z-Image-Turbo (GGUF) via stable-diffusion.cpp, with Qwen3-4B as text encoder (turns the prompt into embeddings) and the FLUX.1 VAE; text encoder on CPU to fit in 6 GB of VRAM
- 🔌 **MCP server**: expose the agent tools (search, wiki, documents) through the Model Context Protocol, so any MCP client can call them
- 👥 **Access control and multi-user**: Keycloak (self-hosted, OpenID Connect) for login, roles and tokens; per-user/role permissions applied as Qdrant filters on folders and documents; MCP tools callable only with a valid token
