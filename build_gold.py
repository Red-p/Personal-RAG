"""SILVER -> GOLD (chunk + embedding) -> QDRANT.

Per ogni documento "ok" del silver:
  1. divide il testo delle pagine in chunk (~1500 caratteri, sovrapposizione 200)
  2. prepara il testo per l'embedding con un'intestazione di contesto:
       [cartella · file · tipo · emittente · data · titolo] + testo del chunk
     (all'LLM arriva solo il testo del chunk; l'intestazione aiuta solo la ricerca)
  3. calcola gli embedding denso + sparso (bge-m3) e salva gold/chunks/<doc_id>.parquet
  4. sincronizza Qdrant (kind="chunk") applicando solo le differenze
Un documento viene rigenerato se cambiano: sha256 del PDF, classificazione, versione del chunker
o del modello di embedding (config.CHUNKER_VERSION / EMBEDDER_VERSION).

Uso:
  .venv\\Scripts\\python.exe build_gold.py               # solo ciò che è cambiato
  .venv\\Scripts\\python.exe build_gold.py --rebuild     # ricrea la collection Qdrant (vuota) e la ricarica
                                                       # dal gold, ricalcolando solo gli embedding mancanti
  .venv\\Scripts\\python.exe build_gold.py --reembed     # ricalcola tutti gli embedding
  .venv\\Scripts\\python.exe build_gold.py --device cpu  # embedding su CPU (default: cuda se c'è)

NB: --rebuild cancella anche la wiki da Qdrant: dopo va lanciato build_wiki.py --sync-only --full.
    Qdrant locale ammette un solo processo: chiudere l'app Streamlit prima.
"""
from __future__ import annotations

import privacy  # noqa: F401  (prima di ogni altra libreria)

import argparse
import hashlib
import json
import time
import uuid

import config
import lake
from ingest import chunk_pages


def meta_hash(doc: dict) -> str:
    """Impronta di ciò che entra nei chunk: se cambia (es. nuova classificazione), si rigenera."""
    keys = ("sha256", "folder", "filename", "doc_type", "date", "issuer", "amount", "title")
    raw = json.dumps({k: doc.get(k) for k in keys}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(f"{raw}|{config.CHUNKER_VERSION}|{config.EMBEDDER_VERSION}".encode()).hexdigest()


def header(doc: dict) -> str:
    amount = f"{doc['amount']:.2f} €" if isinstance(doc.get("amount"), (int, float)) else None
    parts = [doc.get("folder"), doc.get("filename"), doc.get("doc_type"), doc.get("issuer"),
             doc.get("date"), amount, doc.get("title")]
    return "[" + " · ".join(str(p) for p in parts if p) + "]"


def point_id(source: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk|{source}|{chunk_index}"))


def build_doc_chunks(doc: dict, retr) -> list[dict]:
    from retriever import detect_lang

    pages =sorted(lake.read_rows(config.SILVER_PAGES_DIR / f"{doc['doc_id']}.parquet"), key=lambda r: r["page"])
    chunks = chunk_pages([r["text"] for r in pages])
    if not chunks:
        return []
    by_page = {r["page"]: r for r in pages}
    head = header(doc)
    embed_texts = [f"{head}\n{t}" for t, _ in chunks]
    dense, sparse = retr.encode_texts(embed_texts)
    mh = meta_hash(doc)
    folders = [p for p in doc.get("folder", "").split("/") if p]
    rows = []
    for ci, ((text, page), et, dv, sv) in enumerate(zip(chunks, embed_texts, dense, sparse)):
        rows.append({
            "id": point_id(doc["source"], ci), "doc_id": doc["doc_id"], "source": doc["source"],
            "chunk_index": ci, "page": page, "text": text, "embed_text": et, "header": head,
            "method": by_page.get(page, {}).get("method", "pypdf"),
            "filename": doc.get("filename"), "folder": doc.get("folder"), "category": doc.get("category"),
            "folders": ["/".join(folders[: i + 1]) for i in range(len(folders))],
            "pages": doc.get("pages"), "doc_type": doc.get("doc_type"), "date": doc.get("date"),
            "issuer": doc.get("issuer"), "amount": doc.get("amount"), "title": doc.get("title"),
            "lang": detect_lang(text), "meta_hash": mh, "chunker": config.CHUNKER_VERSION,
            "embedder": config.EMBEDDER_VERSION, "dense": dv, "sparse": sv,
        })
    return rows


def to_points(rows: list[dict]) -> list[dict]:
    """Righe gold -> punti Qdrant (payload senza embed_text né campi interni)."""
    drop = {"embed_text", "meta_hash", "chunker", "embedder", "doc_id"}
    return [{k: v for k, v in r.items() if k not in drop and v is not None} for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="ricrea la collection Qdrant e la ricarica dal gold")
    ap.add_argument("--reembed", action="store_true", help="ricalcola tutti gli embedding")
    ap.add_argument("--device", default=None, help="cuda o cpu (default: cuda se c'è)")
    args = ap.parse_args()

    import torch

    from retriever import Retriever

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Embedding su: {device}")
    retr = Retriever(device=device)

    docs = {r["doc_id"]: r for r in lake.read_rows(config.SILVER_DOCS) if r.get("status") == "ok"}
    config.GOLD_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    gold_files = {p.stem: p for p in config.GOLD_CHUNKS_DIR.glob("*.parquet")}

    state: dict[str, str] = {}
    if args.rebuild:
        print("Ricreo la collection Qdrant (vuota)…")
        retr.recreate_collection()
    elif config.GOLD_QDRANT_STATE.is_file():
        state = json.loads(config.GOLD_QDRANT_STATE.read_text(encoding="utf-8"))

    def save_state():
        tmp = config.GOLD_QDRANT_STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=0), encoding="utf-8")
        tmp.replace(config.GOLD_QDRANT_STATE)

    # documenti spariti dal silver (cancellati, o diventati no_text/error): via da gold e Qdrant
    gone = (set(gold_files) | set(state)) - set(docs)
    for did in gone:
        rows = lake.read_rows(gold_files[did]) if did in gold_files else []
        src = rows[0]["source"] if rows else None
        if src:
            retr.delete_source(src, kind="chunk")
        if did in gold_files:
            gold_files[did].unlink()
        state.pop(did, None)
    save_state()

    todo_embed, todo_sync = [], []
    for did, doc in docs.items():
        mh = meta_hash(doc)
        current = False
        if did in gold_files and not args.reembed:
            try:
                first = lake.read_rows(gold_files[did])[:1]
                current = bool(first) and first[0].get("meta_hash") == mh
            except Exception:
                current = False
        if not current:
            todo_embed.append(did)
        elif state.get(did) != mh:
            todo_sync.append(did)
    print(f"Documenti nel silver: {len(docs)} | da (ri)calcolare: {len(todo_embed)} | "
          f"solo da caricare in Qdrant: {len(todo_sync)} | rimossi: {len(gone)}")

    t0, n_chunks = time.time(), 0
    for i, did in enumerate(todo_embed, 1):
        doc = docs[did]
        print(f"[{i}/{len(todo_embed)}] {doc['source']}")
        try:
            rows = build_doc_chunks(doc, retr)
            lake.write_rows(config.GOLD_CHUNKS_DIR / f"{did}.parquet", rows)
            retr.delete_source(doc["source"], kind="chunk")
            if rows:
                retr.upsert_vectors(to_points(rows), kind="chunk")
            state[did] = meta_hash(doc)
            n_chunks += len(rows)
            print(f"    {len(rows)} chunk")
        except Exception as e:
            print(f"    ERRORE: {e}")
        save_state()

    for i, did in enumerate(todo_sync, 1):
        rows = lake.read_rows(config.GOLD_CHUNKS_DIR / f"{did}.parquet")
        retr.delete_source(docs[did]["source"], kind="chunk")
        if rows:
            retr.upsert_vectors(to_points(rows), kind="chunk")
        state[did] = meta_hash(docs[did])
        n_chunks += len(rows)
        if i % 50 == 0 or i == len(todo_sync):
            print(f"  caricati in Qdrant {i}/{len(todo_sync)} documenti dal gold")
            save_state()
    save_state()
    print(f"\nFatto: {n_chunks} chunk in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
