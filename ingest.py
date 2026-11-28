"""Ingestione: PDF di Z:\\Database -> BRONZE (registro) -> SILVER (testo + classificazione).

Per ogni PDF nuovo o modificato (sha256 del contenuto):
  1. estrae il testo pagina per pagina (pypdf) e ne misura la qualità
  2. OCR (Tesseract, ita+eng) sulle pagine vuote o con testo scadente; tiene il testo migliore
  3. classifica il documento con Nemotron (tipo, data, emittente, importo, titolo) leggendo l'inizio
  4. salva silver/pages/<doc_id>.parquet e la riga in silver/documents.parquet
I file cancellati vengono segnati nel bronze e tolti dal silver.
Embedding e Qdrant NON sono qui: li fa build_gold.py a partire dal silver.

Uso:
  .venv\\Scripts\\python.exe ingest.py                  # file nuovi/modificati
  .venv\\Scripts\\python.exe ingest.py --rebuild        # rifà tutto il silver (riusa le vecchie classificazioni se possibile)
  .venv\\Scripts\\python.exe ingest.py --only casa      # solo una sottocartella
  .venv\\Scripts\\python.exe ingest.py --no-classify    # senza Nemotron
  .venv\\Scripts\\python.exe ingest.py --no-ocr         # senza OCR
  .venv\\Scripts\\python.exe ingest.py --retry-errors   # ritenta i file finiti in errore
  .venv\\Scripts\\python.exe ingest.py --status         # solo conteggi, non modifica nulla
"""
from __future__ import annotations

import privacy  # noqa: F401  (prima di ogni altra libreria)

import argparse
import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import requests

import config
import lake

CHUNK_CHARS = 1500       # usati da build_gold.py
CHUNK_OVERLAP = 200
CLASSIFY_CHARS = 2500
QUALITY_MIN = 0.70       # sotto questa qualità una pagina viene rifatta con l'OCR
LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"

DOC_TYPES = ["bolletta", "fattura", "contratto", "ricevuta", "estratto_conto", "busta_paga",
             "documento_identita", "certificato", "lettera", "modulo", "dispensa_universitaria",
             "articolo", "manuale", "preventivo", "altro"]

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "doc_type": {"type": "string", "enum": DOC_TYPES},
        "date": {"type": "string", "description": "data principale del documento, formato YYYY-MM-DD, o vuoto"},
        "issuer": {"type": "string", "description": "chi ha emesso il documento (azienda, ente, persona), o vuoto"},
        "amount": {"type": ["number", "null"], "description": "importo totale in euro, o null"},
        "title": {"type": "string", "description": "descrizione breve del documento (max 15 parole)"},
    },
    "required": ["doc_type", "date", "issuer", "amount", "title"],
}
META_KEYS = ("doc_type", "date", "issuer", "amount", "title")


# ------------------------------------------------------------------ file
def scan(only: str | None) -> list[Path]:
    root = config.DATA_ROOT / only if only else config.DATA_ROOT
    files = []
    for p in root.rglob("*"):
        if config.RAG_DIR in p.parents or not p.is_file():
            continue
        if p.suffix.lower() in config.FILE_EXTENSIONS:
            files.append(p)
    return sorted(files)


def fingerprint(p: Path) -> str:
    """Impronta veloce (dimensione-data): decide se ricalcolare lo sha256. Usata anche dalla wiki."""
    st = p.stat()
    return f"{st.st_size}-{int(st.st_mtime)}"


def folder_prefixes(relpath: str) -> list[str]:
    parts = relpath.split("/")[:-1]
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


# ------------------------------------------------------------ estrazione
def extract_pages(p: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(p))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return pages


def clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_pages(pages: list[str]) -> list[tuple[str, int]]:
    """[(testo_chunk, pagina_iniziale)] con pagine numerate da 1."""
    full, starts = "", []
    for i, t in enumerate(pages, 1):
        starts.append((len(full), i))
        full += clean(t) + "\n\n"
    chunks, pos = [], 0
    while pos < len(full):
        end = min(pos + CHUNK_CHARS, len(full))
        if end < len(full):  # taglia su fine paragrafo/frase se possibile
            cut = max(full.rfind("\n\n", pos, end), full.rfind(". ", pos, end))
            if cut > pos + CHUNK_CHARS // 2:
                end = cut + 1
        text = full[pos:end].strip()
        if len(text) > 50:
            page = max((pg for off, pg in starts if off <= pos), default=1)
            chunks.append((text, page))
        if end >= len(full):
            break
        pos = max(end - CHUNK_OVERLAP, pos + 1)
    return chunks


def read_pages(p: Path, use_ocr: bool) -> list[dict]:
    """Testo di ogni pagina con metodo e qualità; OCR dove pypdf dà testo vuoto o scadente."""
    raw = [clean(t) for t in extract_pages(p)]
    rows = [{"page": i, "method": "pypdf", "pypdf_quality": lake.text_quality(t),
             "quality": lake.text_quality(t), "text": t} for i, t in enumerate(raw, 1)]
    bad = [r["page"] for r in rows if r["quality"] < QUALITY_MIN]
    if use_ocr and bad:
        for n, text in lake.ocr_pages(p, bad).items():
            text = clean(text)
            q = lake.text_quality(text)
            r = rows[n - 1]
            if q > r["quality"]:  # tiene il testo migliore tra pypdf e OCR
                r.update(method="ocr", quality=q, text=text)
    return rows


# ---------------------------------------------------------- classificazione
_DATE_RE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_AMOUNT_RE = re.compile(r"(?:€|EUR)\s*([0-9]{1,3}(?:\.[0-9]{3})*,[0-9]{2})|([0-9]{1,3}(?:\.[0-9]{3})*,[0-9]{2})\s*(?:€|EUR)")


def classify(text: str, relpath: str) -> dict:
    prompt = (
        f"Percorso del file: {relpath}\n\nInizio del documento:\n\"\"\"\n{text[:CLASSIFY_CHARS]}\n\"\"\"\n\n"
        "Classifica il documento e restituisci SOLO il JSON richiesto. "
        "Non inventare: lascia vuoto o null ciò che non è scritto."
    )
    try:
        r = requests.post(LLM_URL, json={
            "model": "nemotron",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 300,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "doc", "schema": CLASSIFY_SCHEMA}},
        }, timeout=180)
        r.raise_for_status()
        meta = json.loads(r.json()["choices"][0]["message"]["content"])
        if meta.get("doc_type") not in DOC_TYPES:
            meta["doc_type"] = "altro"
        return meta
    except Exception as e:
        print(f"    classificazione non riuscita ({e}); uso solo regole")
        return {}


def normalize_meta(meta: dict) -> dict:
    """Date in YYYY-MM-DD, niente valori 'null'/'none' come testo, importi numerici."""
    out = {}
    for k, v in meta.items():
        if isinstance(v, str):
            v = v.strip()
            if v.lower() in ("", "null", "none", "n/a", "nd", "-"):
                continue
        if v is None:
            continue
        out[k] = v
    d = out.get("date")
    if isinstance(d, str):
        m = _DATE_RE.search(d)
        if m:
            dd, mo, y = m.groups()
            out["date"] = f"{y}-{int(mo):02d}-{int(dd):02d}" if 1 <= int(mo) <= 12 else d
        elif not re.match(r"^\d{4}-\d{2}-\d{2}$", d):
            m2 = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", d)
            out["date"] = f"{m2.group(1)}-{int(m2.group(2)):02d}-{int(m2.group(3)):02d}" if m2 else d
    if isinstance(out.get("amount"), str):
        try:
            out["amount"] = float(out["amount"].replace("€", "").replace(".", "").replace(",", ".").strip())
        except ValueError:
            out.pop("amount")
    if isinstance(out.get("amount"), int):
        out["amount"] = float(out["amount"])
    return out


def regex_meta(text: str) -> dict:
    meta = {}
    m = _DATE_RE.search(text)
    if m:
        d, mo, y = m.groups()
        if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            meta["date"] = f"{y}-{int(mo):02d}-{int(d):02d}"
    m = _AMOUNT_RE.search(text)
    if m:
        meta["amount"] = float((m.group(1) or m.group(2)).replace(".", "").replace(",", "."))
    return meta


# --------------------------------------------------------- bronze / silver
def load_bronze() -> dict[str, dict]:
    return {r["source"]: r for r in lake.read_rows(config.BRONZE_FILES)}


def load_docs() -> dict[str, dict]:
    return {r["source"]: r for r in lake.read_rows(config.SILVER_DOCS)}


def save_docs(docs: dict[str, dict]) -> None:
    lake.write_rows(config.SILVER_DOCS, sorted(docs.values(), key=lambda r: r["source"]))


def save_bronze(bronze: dict[str, dict]) -> None:
    lake.write_rows(config.BRONZE_FILES, sorted(bronze.values(), key=lambda r: r["source"]))


def update_bronze(files: list[Path], bronze: dict[str, dict], only: str | None) -> list[str]:
    """Aggiorna il registro (sha256 ricalcolato solo se dimensione/data cambiano).
    Restituisce i source cancellati dal disco."""
    now = datetime.now().isoformat(timespec="seconds")
    present = set()
    for p in files:
        src = config.rel(p)
        present.add(src)
        fp = fingerprint(p)
        old = bronze.get(src)
        if old and old.get("fingerprint") == fp and old.get("sha256") and not old.get("deleted_at"):
            continue
        st = p.stat()
        bronze[src] = {
            "source": src, "doc_id": lake.doc_id(src), "fingerprint": fp, "size": st.st_size,
            "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            "sha256": lake.sha256_file(p),
            "first_seen": (old or {}).get("first_seen") or now, "deleted_at": None,
        }
    prefix = only.strip("/\\") + "/" if only else ""
    removed = [s for s, r in bronze.items()
               if s not in present and not r.get("deleted_at") and s.startswith(prefix)]
    for s in removed:
        bronze[s]["deleted_at"] = now
    return removed


def old_classifications() -> dict[str, dict]:
    """Classificazioni del vecchio ingest_state.json (pre-lakehouse), per non richiamare l'LLM."""
    if not config.INGEST_STATE.is_file():
        return {}
    state = json.loads(config.INGEST_STATE.read_text(encoding="utf-8"))
    return {s: i for s, i in state.items() if i.get("status") == "ok" and i.get("meta")}


def pending(only: str | None = None) -> int:
    """PDF ancora da portare nel silver (senza modificare nulla)."""
    docs = load_docs()
    bronze = load_bronze()
    n = 0
    for p in scan(only):
        src = config.rel(p)
        b = bronze.get(src)
        if not b or b.get("fingerprint") != fingerprint(p):
            n += 1
        elif docs.get(src, {}).get("sha256") != b.get("sha256"):
            n += 1
    return n


# ------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="sottocartella di Z:\\Database (es. casa)")
    ap.add_argument("--rebuild", action="store_true", help="rifà tutto il silver")
    ap.add_argument("--no-classify", action="store_true", help="non usare Nemotron per classificare")
    ap.add_argument("--no-ocr", action="store_true", help="non usare l'OCR")
    ap.add_argument("--retry-errors", action="store_true", help="ritenta i file finiti in errore")
    ap.add_argument("--status", action="store_true", help="mostra solo i conteggi")
    args = ap.parse_args()

    if args.status:
        docs = load_docs()
        by_status: dict[str, int] = {}
        for d in docs.values():
            k = d["status"] if not str(d["status"]).startswith("error") else "error"
            by_status[k] = by_status.get(k, 0) + 1
        print(f"Silver: {len(docs)} documenti {by_status} | da indicizzare: {pending(args.only)}")
        return

    files = scan(args.only)
    bronze = load_bronze()
    docs = load_docs()
    removed = update_bronze(files, bronze, args.only)
    save_bronze(bronze)

    if args.rebuild and config.INGEST_STATE.is_file() and not config.INGEST_STATE.with_suffix(".json.bak").is_file():
        shutil.copy2(config.INGEST_STATE, config.INGEST_STATE.with_suffix(".json.bak"))
    old_meta = old_classifications() if args.rebuild or not docs else {}

    def needs(src: str) -> bool:
        d = docs.get(src)
        if args.rebuild or d is None:
            return True
        if args.retry_errors and str(d.get("status", "")).startswith("error"):
            return True
        return d.get("sha256") != bronze[src]["sha256"]

    todo = [p for p in files if needs(config.rel(p))]
    print(f"PDF trovati: {len(files)} | da indicizzare: {len(todo)} | rimossi: {len(removed)}")

    for s in removed:  # via dal silver (gold e Qdrant li toglie build_gold.py)
        docs.pop(s, None)
        (config.SILVER_PAGES_DIR / f"{lake.doc_id(s)}.parquet").unlink(missing_ok=True)
    save_docs(docs)
    if not todo:
        return

    classify_on = not args.no_classify
    if classify_on:
        try:
            requests.get("http://127.0.0.1:8080/health", timeout=3).raise_for_status()
        except Exception:
            print("llama-server non raggiungibile: proseguo senza classificazione LLM")
            classify_on = False
    use_ocr = not args.no_ocr
    if use_ocr and not config.TESSERACT_EXE.is_file():
        print(f"Tesseract non trovato ({config.TESSERACT_EXE}): proseguo senza OCR")
        use_ocr = False

    t0, n_ocr, n_reused = time.time(), 0, 0
    for i, p in enumerate(todo, 1):
        src = config.rel(p)
        b = bronze[src]
        did = b["doc_id"]
        folders = folder_prefixes(src)
        row = {"source": src, "doc_id": did, "sha256": b["sha256"], "filename": p.name,
               "folder": folders[-1] if folders else "", "category": folders[0] if folders else "",
               "pages": 0, "ocr_pages": 0, "quality": 0.0, "status": "ok",
               "doc_type": None, "date": None, "issuer": None, "amount": None, "title": None,
               "classified_by": None, "processed_at": datetime.now().isoformat(timespec="seconds")}
        print(f"[{i}/{len(todo)}] {src}")
        try:
            pages = read_pages(p, use_ocr)
            text_pages = [r for r in pages if r["text"]]
            ocr_count = sum(r["method"] == "ocr" for r in pages)
            row.update(pages=len(pages), ocr_pages=ocr_count,
                       quality=round(sum(r["quality"] for r in pages) / max(len(pages), 1), 3))
            lake.write_rows(config.SILVER_PAGES_DIR / f"{did}.parquet",
                            [{"source": src, "doc_id": did, "sha256": b["sha256"], **r} for r in pages])
            if not text_pages or not chunk_pages([r["text"] for r in pages]):
                row["status"] = "no_text"
                print("    nessun testo utilizzabile (nemmeno con OCR) -> saltato")
            else:
                head = clean("\n".join(r["text"] for r in pages[:2]))
                meta = regex_meta(head)
                old = old_meta.get(src)
                # riusa la classificazione vecchia se il file è lo stesso e il testo non è cambiato (niente OCR)
                if old and old.get("fp") == fingerprint(p) and ocr_count == 0:
                    meta.update({k: v for k, v in old["meta"].items() if k in META_KEYS and v not in ("", None)})
                    row["classified_by"] = "reused"
                    n_reused += 1
                elif classify_on:
                    meta.update({k: v for k, v in classify(head, src).items() if v not in ("", None)})
                    row["classified_by"] = "nemotron"
                else:
                    row["classified_by"] = "regex"
                meta = normalize_meta(meta)
                row.update({k: meta.get(k) for k in META_KEYS})
                n_ocr += ocr_count > 0
            print(f"    {len(pages)} pag. ({ocr_count} OCR, qualità {row['quality']:.2f}) | "
                  f"{row['doc_type'] or '?'} | {row['date'] or ''} | {row['issuer'] or ''} | "
                  f"{row['amount'] if row['amount'] is not None else ''} | {row['classified_by']}")
        except Exception as e:
            print(f"    ERRORE: {e}")
            row["status"] = f"error: {e}"
        docs[src] = row
        save_docs(docs)

    dt = time.time() - t0
    print(f"\nFatto: {len(todo)} file in {dt / 60:.1f} min | {n_ocr} con OCR | "
          f"{n_reused} classificazioni riusate")


if __name__ == "__main__":
    main()
