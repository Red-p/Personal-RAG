"""Genera la wiki in Z:\\Database\\.rag\\wiki a partire dai documenti già indicizzati,
poi la indicizza in Qdrant (kind="wiki") divisa in sezioni.

Pagine (file .md, sempre interi su disco):
  - una pagina per cartella (es. "casa/Curiel/contratti"), con
      * numeri calcolati in Python (quanti documenti, periodo, totali/medie degli importi, per tipo)
      * elenco dei documenti (data, tipo, emittente, importo, file)
      * una breve sintesi scritta da Nemotron a partire da quei dati (non inventa numeri)
  - le cartelle con più di MAX_DOCS_PER_PAGE documenti diventano una pagina di riepilogo
    + una sottopagina per anno (es. "casa/bollette/2024"), così ogni pagina resta piccola
Le pagine in cui compare "<!-- manuale -->" non vengono sovrascritte (le hai modificate tu).

Indicizzazione in Qdrant (sync_wiki):
  - ogni pagina è divisa in sezioni (titoli #/##/###, tabelle lunghe a blocchi di righe)
  - il front matter non viene indicizzato; a ogni sezione si antepone il percorso della pagina
  - incrementale: si reindicizzano solo le pagine cambiate (stato in .rag\\wiki_state.json)
  - l'agente legge la wiki SOLO da Qdrant: le pagine vengono ricomposte intere dalle sezioni

Uso:
  .venv\\Scripts\\python.exe build_wiki.py               # tutte le cartelle
  .venv\\Scripts\\python.exe build_wiki.py --only casa    # solo una parte
  .venv\\Scripts\\python.exe build_wiki.py --no-llm       # senza sintesi testuale
  .venv\\Scripts\\python.exe build_wiki.py --sync-only    # solo reindicizzazione (dopo modifiche a mano)
  .venv\\Scripts\\python.exe build_wiki.py --sync-only --full   # reindicizza tutte le pagine
  .venv\\Scripts\\python.exe build_wiki.py --no-sync      # solo pagine .md (es. con l'LLM acceso, embedding dopo)
I dati dei documenti vengono dal silver (silver/documents.parquet).

NB: Qdrant locale ammette un solo processo alla volta: chiudere l'app Streamlit prima.
"""
from __future__ import annotations

import privacy  # noqa: F401

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import requests

import config
import lake
from ingest import fingerprint

LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"
MIN_DOCS = 1
MAX_DOCS_PER_PAGE = 40      # oltre: pagina di riepilogo + una sottopagina per anno
MANUAL_MARK = "<!-- manuale -->"

WIKI_STATE = config.RAG_DIR / "wiki_state.json"
SECTION_CHARS = 1500        # dimensione massima di una sezione indicizzata (~400 token)
TABLE_ROWS = 20             # righe di tabella per sezione


def slug(folder: str) -> str:
    s = re.sub(r"[^\w\-/]", "_", folder.lower()).replace("/", "__")
    return re.sub(r"_+", "_", s).strip("_") or "radice"


def fmt_eur(x: float) -> str:
    return f"{x:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")


def group_docs(rows: list[dict], only: str | None) -> dict[str, list[dict]]:
    """Documenti del silver (silver/documents.parquet) raggruppati per cartella."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok":
            continue
        if only and not r["source"].startswith(only.strip("/\\") + "/"):
            continue
        meta = {k: v for k, v in r.items() if v is not None}  # campi vuoti = assenti
        groups[meta.get("folder") or "radice"].append(meta)
    return groups


def stats(docs: list[dict]) -> dict:
    dates = sorted(d["date"] for d in docs if d.get("date"))
    amounts = [d["amount"] for d in docs if isinstance(d.get("amount"), (int, float))]
    by_year: dict[str, float] = defaultdict(float)
    for d in docs:
        if d.get("date") and isinstance(d.get("amount"), (int, float)):
            by_year[d["date"][:4]] += d["amount"]
    return {
        "n": len(docs),
        "types": Counter(d.get("doc_type", "altro") for d in docs).most_common(),
        "issuers": Counter(d["issuer"] for d in docs if d.get("issuer")).most_common(5),
        "first": dates[0] if dates else None,
        "last": dates[-1] if dates else None,
        "n_amounts": len(amounts),
        "total": sum(amounts),
        "mean": sum(amounts) / len(amounts) if amounts else 0,
        "max": max(amounts) if amounts else 0,
        "by_year": dict(sorted(by_year.items())),
    }


def facts_text(folder: str, st: dict) -> str:
    lines = [f"Cartella: {folder}", f"Documenti: {st['n']}"]
    lines.append("Tipi: " + ", ".join(f"{t} ({n})" for t, n in st["types"]))
    if st["issuers"]:
        lines.append("Emittenti principali: " + ", ".join(f"{i} ({n})" for i, n in st["issuers"]))
    if st["first"]:
        lines.append(f"Periodo: dal {st['first']} al {st['last']}")
    if st["n_amounts"]:
        lines.append(f"Importi presenti in {st['n_amounts']} documenti: totale {fmt_eur(st['total'])}, "
                     f"medio {fmt_eur(st['mean'])}, massimo {fmt_eur(st['max'])}")
        if st["by_year"]:
            lines.append("Totale per anno: " + ", ".join(f"{y}: {fmt_eur(v)}" for y, v in st["by_year"].items()))
    return "\n".join(lines)


def llm_summary(facts: str, docs: list[dict]) -> str:
    titles = "\n".join(f"- {d.get('date', '')} {d.get('title') or d.get('filename')}" for d in docs[:40])
    prompt = (f"{facts}\n\nAlcuni documenti:\n{titles}\n\n"
              "Scrivi in italiano 2-4 frasi che descrivono cosa contiene questa cartella e a cosa si riferiscono "
              "i documenti. Usa SOLO le informazioni sopra, non aggiungere numeri nuovi.")
    try:
        r = requests.post(LLM_URL, json={
            "model": "nemotron", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=180)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"    sintesi non riuscita ({e})")
        return ""


def render_page(title: str, docs: list[dict], st: dict, summary: str,
                children: list[tuple[str, str]] | None = None) -> str:
    """children: [(titolo, slug)] delle sottopagine; se presenti, al posto della tabella c'è il loro elenco."""
    docs = sorted(docs, key=lambda d: d.get("date") or "", reverse=True)
    out = [
        "---",
        f"titolo: {title}",
        f"fonti: [{', '.join(d['source'] for d in docs[:50])}{', …' if len(docs) > 50 else ''}]",
        f"aggiornata: {date.today().isoformat()}",
        "origine: build_wiki",
        "---",
        f"# {title}",
        "",
    ]
    if summary:
        out += [summary, ""]
    out += ["## In numeri", "", *[f"- {l}" for l in facts_text(title, st).splitlines()[1:]], ""]
    if children:
        out += ["## Sottopagine", "", *[f"- [[{s}]] — {t}" for t, s in children], ""]
    else:
        out += ["## Documenti", "", "| Data | Tipo | Emittente | Importo | File |", "|---|---|---|---|---|"]
        for d in docs:
            amt = fmt_eur(d["amount"]) if isinstance(d.get("amount"), (int, float)) else ""
            out.append(f"| {d.get('date', '')} | {d.get('doc_type', '')} | {d.get('issuer', '')} | {amt} | {d['source']} |")
    return "\n".join(out) + "\n"


def plan_pages(folder: str, docs: list[dict]) -> list[dict]:
    """Pagine da scrivere per una cartella: una sola, oppure riepilogo + una per anno."""
    if len(docs) <= MAX_DOCS_PER_PAGE:
        return [{"title": folder, "docs": docs, "children": None, "llm": True}]
    by_year: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_year[(d.get("date") or "")[:4] or "senza_data"].append(d)
    years = sorted(by_year, reverse=True)
    children = [(f"{folder}/{y}", slug(f"{folder}/{y}")) for y in years]
    pages = [{"title": folder, "docs": docs, "children": children, "llm": True}]
    pages += [{"title": f"{folder}/{y}", "docs": by_year[y], "children": None, "llm": False} for y in years]
    return pages


def write_page(page: dict, use_llm: bool) -> str:
    path = config.WIKI_DIR / f"{slug(page['title'])}.md"
    if path.is_file() and MANUAL_MARK in path.read_text(encoding="utf-8"):
        return f"{page['title']}: modificata a mano, non la tocco"
    st = stats(page["docs"])
    summary = llm_summary(facts_text(page["title"], st), page["docs"]) if use_llm and page["llm"] else ""
    path.write_text(render_page(page["title"], page["docs"], st, summary, page["children"]), encoding="utf-8")
    return f"{page['title']}: {len(page['docs'])} documenti -> {path.name}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--sync-only", action="store_true",
                    help="non rigenera le pagine: reindicizza in Qdrant la wiki così com'è su disco")
    ap.add_argument("--full", action="store_true", help="reindicizza tutte le pagine, anche quelle invariate")
    ap.add_argument("--device", default=None, help="cuda o cpu per gli embedding (default: cuda se c'è)")
    ap.add_argument("--no-sync", action="store_true",
                    help="genera solo le pagine .md, senza indicizzarle in Qdrant")
    args = ap.parse_args()

    if args.sync_only:
        sync_wiki(full=args.full, device=args.device)
        return

    groups = {f: d for f, d in group_docs(lake.read_rows(config.SILVER_DOCS), args.only).items()
              if len(d) >= MIN_DOCS}
    if not groups:
        print("Nessun documento nel silver: lancia prima ingest.py")
        return
    config.WIKI_DIR.mkdir(parents=True, exist_ok=True)

    use_llm = not args.no_llm
    if use_llm:
        try:
            requests.get("http://127.0.0.1:8080/health", timeout=3).raise_for_status()
        except Exception:
            print("llama-server non raggiungibile: pagine senza sintesi testuale")
            use_llm = False

    for i, (folder, docs) in enumerate(sorted(groups.items()), 1):
        for page in plan_pages(folder, docs):
            print(f"[{i}/{len(groups)}] {write_page(page, use_llm)}")

    # index.md: tutte le pagine (anche quelle generate in passato). Serve a te, non all'agente.
    all_pages = sorted(p for p in config.WIKI_DIR.glob("*.md") if p.name != "index.md")
    index = ["# Indice della wiki", ""]
    for p in all_pages:
        m = re.search(r"^titolo: (.+)$", p.read_text(encoding="utf-8"), re.M)
        index.append(f"- [[{p.stem}]] — {m.group(1) if m else p.stem}")
    (config.WIKI_DIR / "index.md").write_text("\n".join(index) + "\n", encoding="utf-8")

    if not args.no_sync:
        sync_wiki(full=args.full, device=args.device)


# ------------------------------------------------------------ indicizzazione
def split_front_matter(text: str) -> tuple[dict, str]:
    """Separa il front matter (--- ... ---) dal corpo della pagina."""
    meta: dict[str, str] = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            return meta, text[end + 4:].lstrip("\n")
    return meta, text


def _split_long(lines: list[str]) -> list[tuple[list[str], list[str]]]:
    """Divide le righe di una sezione in blocchi. Restituisce [(righe, intestazione_tabella)]:
    l'intestazione serve solo all'embedding dei blocchi di tabella successivi al primo."""
    sep = re.compile(r"^\s*\|[\s\-:|]+\|\s*$")
    blocks: list[tuple[list[str], list[str]]] = []
    cur: list[str] = []
    cont: list[str] = []    # intestazione da anteporre (solo nell'embedding) al blocco corrente
    header: list[str] = []  # intestazione dell'ultima tabella incontrata
    rows = chars = 0

    for i, line in enumerate(lines):
        is_row = line.lstrip().startswith("|")
        if is_row and i + 1 < len(lines) and sep.match(lines[i + 1]):
            header = [line, lines[i + 1]]  # nuova tabella: riga dei titoli + separatore
        data_row = is_row and line not in header
        too_many_rows = data_row and rows >= TABLE_ROWS
        too_long = not is_row and chars + len(line) > SECTION_CHARS
        if cur and (too_many_rows or too_long):
            if any(l.strip() for l in cur):
                blocks.append((cur, cont))
            cont = header if data_row else []
            cur, rows, chars = [], 0, 0
        cur.append(line)
        chars += len(line) + 1
        rows += data_row
    if any(l.strip() for l in cur):
        blocks.append((cur, cont))
    return blocks


def page_sections(title: str, body: str) -> list[dict]:
    """Sezioni indicizzabili di una pagina.
    content = testo originale (concatenando i content in ordine si riottiene il corpo della pagina)
    text    = testo per gli embedding: percorso della pagina + titoli + (intestazione tabella) + content"""
    crumbs = " > ".join(p for p in title.split("/") if p)
    sections: list[dict] = []
    path: list[str] = []
    cur: list[str] = []

    def emit(lines: list[str]):
        if not any(l.strip() for l in lines):
            return
        sec = " > ".join(path)
        for block, table_header in _split_long(lines):
            content = "\n".join(block)
            prefix = f"[{crumbs}{' · ' + sec if sec else ''}]"
            text = "\n".join([prefix, *table_header, content])
            sections.append({"content": content, "text": text, "section": sec})

    for line in body.splitlines():
        m = re.match(r"^(#{1,3})\s+(.+)$", line)
        if m:
            emit(cur)
            cur = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
        cur.append(line)
    emit(cur)
    return sections


def folder_prefixes(title: str) -> list[str]:
    parts = [p for p in title.split("/") if p]
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def load_wiki_state() -> dict:
    if WIKI_STATE.is_file():
        return json.loads(WIKI_STATE.read_text(encoding="utf-8"))
    return {}


def save_wiki_state(state: dict) -> None:
    tmp = WIKI_STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(WIKI_STATE)


def sync_wiki(full: bool = False, device: str | None = None) -> None:
    """Indicizza in Qdrant (kind=wiki) le pagine nuove o modificate, divise in sezioni;
    rimuove quelle cancellate. Esclusi index.md e la cartella _proposte."""
    import torch

    from retriever import Retriever

    pages = {p.stem: p for p in config.WIKI_DIR.glob("*.md") if p.name != "index.md"}
    state = {} if full else load_wiki_state()
    todo = [s for s, p in pages.items() if state.get(s) != fingerprint(p)]

    retr = Retriever(device=device or ("cuda" if torch.cuda.is_available() else "cpu"))
    indexed = {src for src, _ in retr.list_sources(kind="wiki")}
    removed = (indexed | set(state)) - set(pages)
    todo += [s for s in pages if s not in indexed and s not in todo]  # mancanti in Qdrant
    print(f"Wiki: {len(pages)} pagine | da indicizzare: {len(todo)} | rimosse: {len(removed)}")

    for s in removed:
        retr.delete_source(s, kind="wiki")
        state.pop(s, None)

    n_sections = 0
    for s in todo:
        p = pages[s]
        meta, body = split_front_matter(p.read_text(encoding="utf-8"))
        title = meta.get("titolo") or s
        links = sorted(set(re.findall(r"\[\[([^\]]+)\]\]", body)))
        base = {"source": s, "page": s, "title": title, "path": p.name,
                "folders": folder_prefixes(title), "links": links}
        items = [{**base, **sec, "chunk_index": i} for i, sec in enumerate(page_sections(title, body))]
        retr.delete_source(s, kind="wiki")  # rimuove le sezioni della versione precedente
        if items:
            retr.upsert(items, kind="wiki", batch_size=8)
        state[s] = fingerprint(p)
        n_sections += len(items)
        save_wiki_state(state)
    save_wiki_state(state)
    print(f"Wiki indicizzata in Qdrant: {len(todo)} pagine, {n_sections} sezioni")


if __name__ == "__main__":
    main()
