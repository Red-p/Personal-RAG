"""Utilità del lakehouse locale: tabelle Parquet, hash, qualità del testo, OCR.

Strati (tutti in Z:\\Database\\.rag):
  bronze/files.parquet         registro dei PDF: percorso, dimensione, data, sha256, cancellati
  silver/pages/<doc_id>.parquet testo per pagina (pypdf oppure OCR) con punteggio di qualità
  silver/documents.parquet     una riga per documento: stato e classificazione
  gold/chunks/<doc_id>.parquet chunk + testo per l'embedding + vettori denso/sparso
Con DuckDB si interrogano direttamente, es.:
  duckdb.sql("SELECT method, count(*) FROM 'Z:/Database/.rag/silver/pages/*.parquet' GROUP BY 1")
"""
from __future__ import annotations

import hashlib
import os
import re
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import config


# ------------------------------------------------------------------ tabelle
def read_rows(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    return pq.read_table(path).to_pylist()


def write_rows(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> None:
    """Scrittura atomica (file temporaneo + rename): un'interruzione non lascia file corrotti."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema) if rows or schema else pa.table({})
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def doc_id(source: str) -> str:
    """Identificativo stabile di un documento (dal percorso): nome dei suoi file silver/gold."""
    return uuid.uuid5(uuid.NAMESPACE_URL, source).hex


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------- qualità testo
_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]{2,}")
_NUM = re.compile(r"^[\d.,/:%€$£+\-()]+$")


def text_quality(text: str) -> float:
    """Stima 0-1 di quanto il testo estratto è "sano".
    Abbassano il punteggio: parole con lettere e cifre mescolate ("mensi1e", "6S0"),
    caratteri strani, frammenti di una sola lettera. Testo vuoto o quasi = 0."""
    tokens = text.split()
    if sum(len(t) for t in tokens) < 30:
        return 0.0
    good = 0
    for t in tokens:
        core = t.strip(".,;:!?\"'()[]«»“”‘’-–—*")
        if not core:
            good += 1  # punteggiatura isolata
        elif _WORD.fullmatch(core) or _NUM.match(core):
            good += 1
        elif re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ]+['’][A-Za-zÀ-ÖØ-öø-ÿ]+", core):
            good += 1  # l'avvocato, dell'anno
        elif re.fullmatch(r"[A-Za-z]{1,3}[.\d/\-]+\w*", core) and len(core) <= 12:
            good += 0.5  # sigle e codici brevi (art.3, n.4471, ecc.)
    weird = sum(1 for c in text if not (c.isalnum() or c.isspace() or c in ".,;:!?\"'()[]«»“”‘’-–—/%€$£+*&@#°_=<>|"))
    return max(0.0, good / len(tokens) - weird / max(len(text), 1))


# ------------------------------------------------------------------- OCR
_ocr_ready = False


def _setup_ocr() -> None:
    global _ocr_ready
    if _ocr_ready:
        return
    import pytesseract

    if not config.TESSERACT_EXE.is_file():
        raise FileNotFoundError(f"Tesseract non trovato: {config.TESSERACT_EXE}")
    os.environ["TESSDATA_PREFIX"] = str(config.TESSDATA_DIR)
    pytesseract.pytesseract.tesseract_cmd = str(config.TESSERACT_EXE)
    _ocr_ready = True


def ocr_pages(pdf_path: Path, page_numbers: list[int]) -> dict[int, str]:
    """OCR delle pagine indicate (numerate da 1): {pagina: testo}."""
    import pypdfium2 as pdfium
    import pytesseract

    _setup_ocr()
    out: dict[int, str] = {}
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for n in page_numbers:
            image = pdf[n - 1].render(scale=config.OCR_DPI / 72, grayscale=True).to_pil()
            out[n] = pytesseract.image_to_string(image, lang=config.OCR_LANGS)
    finally:
        pdf.close()
    return out
