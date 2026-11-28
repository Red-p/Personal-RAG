"""Percorsi del progetto. Tutti i dati restano dentro DATA_ROOT."""
from pathlib import Path

DATA_ROOT = Path(r"Z:\Database")          # cartella dei PDF (l'unica a cui l'agente ha accesso)
RAG_DIR = DATA_ROOT / ".rag"              # dati generati: database, wiki, stato ingestione
QDRANT_PATH = RAG_DIR / "qdrant"          # Qdrant in modalità locale (niente server, niente Docker)
WIKI_DIR = RAG_DIR / "wiki"
PROPOSALS_DIR = WIKI_DIR / "_proposte"
INGEST_STATE = RAG_DIR / "ingest_state.json"  # vecchio stato (prima del lakehouse): usato solo per migrare

# --- lakehouse: bronze (registro file) -> silver (testo + metadati) -> gold (chunk + embedding) ---
BRONZE_FILES = RAG_DIR / "bronze" / "files.parquet"
SILVER_PAGES_DIR = RAG_DIR / "silver" / "pages"          # un parquet per documento: testo per pagina
SILVER_DOCS = RAG_DIR / "silver" / "documents.parquet"   # una riga per documento: classificazione
GOLD_CHUNKS_DIR = RAG_DIR / "gold" / "chunks"            # un parquet per documento: chunk + vettori
GOLD_QDRANT_STATE = RAG_DIR / "gold" / "_qdrant_state.json"  # cosa del gold è già in Qdrant

COLLECTION = "rag"

# --- modelli locali (caricati direttamente dai file, senza API Hugging Face) ---
PROJECT_DIR = Path(__file__).parent
MODELS_DIR = PROJECT_DIR / "models"
EMBED_MODEL_DIR = MODELS_DIR / "bge-m3"
RERANK_MODEL_DIR = MODELS_DIR / "bge-reranker-v2-m3"
LLM_MODEL_PATH = MODELS_DIR / "image" / "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf"
FILE_EXTENSIONS = {".pdf"}                # solo PDF

# --- OCR (Tesseract, offline) ---
TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
TESSDATA_DIR = MODELS_DIR / "tessdata"    # ita + eng
OCR_LANGS = "ita+eng"
OCR_DPI = 300

# --- versioni: se cambiano, build_gold.py rigenera i chunk/embedding interessati ---
CHUNKER_VERSION = "chars1500-ov200-header1"
EMBEDDER_VERSION = "bge-m3"

# device di embedding (bge-m3) e reranker DURANTE LA CHAT. "cuda": più veloce ma condivide i 6 GB
# di VRAM con Nemotron (se si satura, il driver sposta memoria in RAM e tutto rallenta). "cpu": sicuro.
INFER_DEVICE = "cuda"


def rel(path: Path) -> str:
    """Percorso relativo a DATA_ROOT, con '/' (usato come `source` in Qdrant)."""
    return Path(path).resolve().relative_to(DATA_ROOT.resolve()).as_posix()


def inside_data_root(path: Path) -> bool:
    try:
        Path(path).resolve().relative_to(DATA_ROOT.resolve())
        return True
    except ValueError:
        return False
