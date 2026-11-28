"""Tool dell'agente: ricerca documenti, wiki curata dall'utente, utilità.

L'agente LEGGE e PROPONE: non modifica mai Qdrant né la wiki.
La wiki si legge SOLO da Qdrant (kind="wiki", indicizzata a sezioni da build_wiki.sync_wiki):
la ricerca avviene sulle sezioni, ma all'agente arrivano sempre pagine intere.
Le proposte di pagine finiscono in wiki/_proposte/ in attesa di approvazione.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from datetime import date
from functools import lru_cache
from typing import Optional

from langchain_core.tools import tool

import config
from config import PROPOSALS_DIR  # tutto dentro Z:\Database\.rag

COLLECTION = config.COLLECTION
K_RETRIEVE = 30
# soglie del reranker (punteggi 0-1): si tiene ciò che è vicino al migliore (relativa),
# con un minimo assoluto basso per scartare il rumore puro quando non c'è nulla di pertinente
MIN_SCORE_CHUNK = 0.01  # minimo assoluto (solo rumore puro: il resto lo filtra REL_SCORE)
MIN_SCORE_WIKI = 0.01
REL_SCORE = 0.3         # scarta sotto il 30% del punteggio del primo risultato
WIKI_SECTIONS = 10      # sezioni wiki tenute dopo il reranking (poi raggruppate per pagina)
WIKI_BUDGET_TOKENS = 6000  # pagine intere restituite da search_wiki finché stanno in questo budget
CHARS_PER_TOKEN = 3.5   # stima per l'italiano
DUPLICATE_SCORE = 0.85  # sopra questa soglia una proposta è considerata un aggiornamento


# ------------------------------------------------------------------ singleton
@lru_cache(maxsize=1)
def get_retriever():
    from retriever import Retriever

    return Retriever(collection=COLLECTION, device=config.INFER_DEVICE)


@lru_cache(maxsize=1)
def get_reranker():
    from reranker import Reranker

    return Reranker(device=config.INFER_DEVICE)


def _format_hits(hits, with_index: bool = True) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        meta = f"fonte: {p.get('source', '?')}"
        if with_index and "chunk_index" in p:
            meta += f", pagina {p.get('page', '?')}, chunk {p['chunk_index']}"
        for k in ("doc_type", "date", "issuer", "amount"):
            if p.get(k) not in (None, ""):
                meta += f", {k} {p[k]}"
        meta += f", lingua {p.get('lang', '?')}, punteggio {h.score:.2f}"
        lines.append(f"[{i}] ({meta})\n{h.text}")
    return "\n\n".join(lines)


# ------------------------------------------------- cartelle e file "tolleranti"
# Il filtro di Qdrant è un confronto esatto: "Universita" non trova "Università" né "universita".
# Qui il nome scritto dal modello viene ricondotto a una cartella/file reale, ignorando
# maiuscole, accenti, slash e spazi; vale anche il solo ultimo pezzo (es. "bollette").
def _norm(s: str) -> str:
    import unicodedata

    s = unicodedata.normalize("NFKD", s.replace("\\", "/"))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return "/".join(p.strip() for p in s.strip().strip("/").split("/") if p.strip())


@lru_cache(maxsize=1)
def _chunk_sources() -> tuple[str, ...]:
    return tuple(s for s, _ in get_retriever().list_sources(kind="chunk", limit=100000))


@lru_cache(maxsize=2)
def _known_folders(kind: str) -> tuple[str, ...]:
    paths = ([t for _, t in get_retriever().wiki_pages()] if kind == "wiki"
             else [s.rsplit("/", 1)[0] for s in _chunk_sources() if "/" in s])
    folders = set()
    for p in paths:
        parts = [x for x in p.split("/") if x]
        folders.update("/".join(parts[: i + 1]) for i in range(len(parts)))
    return tuple(sorted(folders))


def _match(name: str, candidates) -> str | None:
    """Candidato che coincide (normalizzato) o che finisce con `/name`; a parità il più corto."""
    n = _norm(name)
    exact = [c for c in candidates if _norm(c) == n]
    if exact:
        return exact[0]
    tail = sorted((c for c in candidates if _norm(c).endswith("/" + n)), key=len)
    return tail[0] if tail else None


def _resolve_folder(folder: str | None, kind: str) -> tuple[str | None, str | None]:
    """(cartella reale, messaggio di errore)."""
    if not folder:
        return None, None
    real = _match(folder, _known_folders(kind))
    if real:
        return real, None
    top = sorted({f.split("/")[0] for f in _known_folders(kind)})
    return None, (f"La cartella '{folder}' non esiste. Cartelle principali: {', '.join(top)}. "
                  "Riprova con una di queste, oppure senza folder.")


def _resolve_source(source: str | None) -> tuple[str | None, str | None]:
    if not source:
        return None, None
    real = _match(source, _chunk_sources())
    if real:
        return real, None
    return None, (f"Il file '{source}' non è indicizzato. Usa list_documents per trovare il nome "
                  "esatto, oppure cerca senza source.")


# ---------------------------------------------------------------- documenti
@tool
def search_documents(query: str, folder: Optional[str] = None, source: Optional[str] = None,
                     lang: Optional[str] = None) -> str:
    """Cerca passaggi precisi in TUTTI i documenti PDF dell'utente (italiano e inglese).
    Usalo per dettagli, numeri, date, citazioni. `folder` limita la ricerca a una cartella
    (es. "casa" o "casa/Curiel/contratti"), `source` a un file, `lang` ("it"/"en") a una lingua."""
    folder, err = _resolve_folder(folder, "chunk")
    if err:
        return err
    source, err = _resolve_source(source)
    if err:
        return err
    hits = get_retriever().retrieve(query, limit=K_RETRIEVE, kind="chunk", source=source,
                                    lang=lang, folder=folder)
    best = get_reranker().rerank(query, hits, top_k=5, min_score=MIN_SCORE_CHUNK, rel_score=REL_SCORE)
    if not best:
        return "Nessun passaggio pertinente. Riformula la query con altre parole, oppure prova in inglese."
    return _format_hits(best)


@tool
def expand_context(source: str, chunk_index: int, window: int = 1) -> str:
    """Restituisce i passaggi vicini (prima e dopo) a un chunk trovato con search_documents,
    quando il testo sembra tagliato o serve più contesto."""
    source, err = _resolve_source(source)
    if err:
        return err
    hits = get_retriever().neighbors(source, chunk_index, window=window)
    if not hits:
        return f"Nessun chunk trovato per {source} vicino a {chunk_index}."
    return "\n\n".join(f"[chunk {h.payload.get('chunk_index')}]\n{h.text}" for h in hits)


@tool
def list_documents(name_filter: Optional[str] = None) -> str:
    """Elenca i file indicizzati (con numero di passaggi). `name_filter` filtra per parte del nome."""
    sources = get_retriever().list_sources(kind="chunk", limit=5000)
    if name_filter:
        sources = [(s, n) for s, n in sources if name_filter.lower() in s.lower()]
    if not sources:
        return "Nessun documento trovato."
    shown = sources[:50]
    text = "\n".join(f"- {s} ({n} passaggi)" for s, n in shown)
    if len(sources) > 50:
        text += f"\n... e altri {len(sources) - 50} file. Usa name_filter per restringere."
    return text


# --------------------------------------------------------------------- wiki
def _page_name(name: str) -> str:
    name = name.strip().strip("[]").strip()
    return name[:-3] if name.endswith(".md") else name


def _load_page(page: str) -> tuple[str, str] | None:
    """(titolo, testo intero) di una pagina wiki, ricomposta in ordine dalle sue sezioni in Qdrant."""
    chunks = get_retriever().source_chunks(page, kind="wiki")
    if not chunks:
        return None
    title = chunks[0].payload.get("title") or page
    return title, "\n".join(c.payload.get("content", c.text) for c in chunks)


def _format_page(page: str, title: str, text: str, extra: str = "") -> str:
    return f"=== Pagina wiki: {title} [[{page}]]{extra} ===\n{text}"


@tool
def search_wiki(query: str, folder: Optional[str] = None) -> str:
    """Cerca nella wiki curata dall'utente: sintesi, totali, conteggi, elenchi di documenti per
    cartella, temi, collegamenti tra documenti. Usalo PER PRIMO per domande generali, di panoramica
    o che riguardano molti documenti (es. "quanto ho speso di luce nel 2024?").
    Restituisce pagine INTERE. `folder` limita la ricerca a un ramo (es. "casa")."""
    folder, err = _resolve_folder(folder, "wiki")
    if err:
        return err
    hits = get_retriever().retrieve(query, limit=K_RETRIEVE, kind="wiki", folder=folder)
    best = get_reranker().rerank(query, hits, top_k=WIKI_SECTIONS, min_score=MIN_SCORE_WIKI,
                                 rel_score=REL_SCORE)
    if not best:
        return "Nessuna pagina wiki pertinente. Cerca nei documenti con search_documents."

    # raggruppa le sezioni per pagina, nell'ordine del punteggio migliore
    order: dict[str, tuple[float, str]] = {}
    for h in best:
        page = h.payload.get("page") or h.source
        if page not in order:
            order[page] = (h.score, h.payload.get("section", ""))

    out, used, skipped = [], 0, []
    for page, (score, section) in order.items():
        loaded = _load_page(page)
        if not loaded:
            continue
        title, text = loaded
        cost = len(text) / CHARS_PER_TOKEN
        if out and used + cost > WIKI_BUDGET_TOKENS:  # la prima pagina entra sempre
            skipped.append(f"[[{page}]] ({title})")
            continue
        extra = f" — punteggio {score:.2f}" + (f", sezione pertinente: {section}" if section else "")
        out.append(_format_page(page, title, text, extra))
        used += cost
    if skipped:
        out.append("Altre pagine pertinenti non incluse per spazio (aprile con read_wiki_page): "
                   + ", ".join(skipped))
    return "\n\n".join(out)


@tool
def read_wiki_page(name: str) -> str:
    """Legge per intero una pagina della wiki, ad esempio seguendo un link [[nome]] trovato in
    un'altra pagina o una pagina indicata da search_wiki come non inclusa per spazio."""
    page = _page_name(name)
    loaded = _load_page(page)
    if loaded:
        return _format_page(page, *loaded)
    pages = get_retriever().wiki_pages()
    names = ", ".join(f"{p} ({t})" for p, t in pages[:50]) or "nessuna"
    return f"Pagina '{page}' non trovata. Pagine disponibili: {names}"


@tool
def list_wiki(folder: Optional[str] = None) -> str:
    """Elenca le pagine della wiki (nome e titolo), tutte o solo quelle sotto una cartella
    (es. "casa"). Utile per esplorare cosa c'è prima di aprire una pagina con read_wiki_page."""
    folder, err = _resolve_folder(folder, "wiki")
    if err:
        return err
    pages = get_retriever().wiki_pages(folder=folder)
    if not pages:
        return "Nessuna pagina wiki" + (f" sotto '{folder}'." if folder else ".")
    shown = pages[:100]
    text = "\n".join(f"- [[{p}]] — {t}" for p, t in shown)
    if len(pages) > 100:
        text += f"\n... e altre {len(pages) - 100} pagine. Usa folder per restringere."
    return text


def _slug(title: str) -> str:
    s = re.sub(r"[^\w\s-]", "", title.lower()).strip()
    return re.sub(r"[\s_-]+", "_", s)[:80] or "pagina"


@tool
def propose_wiki_page(title: str, content: str, sources: list[str]) -> str:
    """PROPONE una nuova pagina wiki (o l'aggiornamento di una esistente) con una sintesi utile.
    Non la pubblica: resta in attesa dell'approvazione dell'utente.
    `sources` = file da cui provengono le informazioni (obbligatorio)."""
    # filtri automatici
    if not sources:
        return "Proposta rifiutata: servono le fonti (file originali)."
    if len(content.strip()) < 200:
        return "Proposta rifiutata: contenuto troppo breve per una pagina wiki."
    if re.search(r"\bnon (lo )?so\b|non ho trovato|i don't know", content, re.IGNORECASE):
        return "Proposta rifiutata: la sintesi contiene incertezze."

    update_of = None
    try:
        query = title + "\n" + content[:500]  # titolo + contenuto, non solo il titolo
        hits = get_retriever().retrieve(query, limit=10, kind="wiki")
        best = get_reranker().rerank(query, hits, top_k=1)
        if best and best[0].score >= DUPLICATE_SCORE:
            update_of = best[0].payload.get("path") or best[0].source
    except Exception:
        pass  # Qdrant non disponibile: la proposta passa comunque al vaglio dell'utente

    PROPOSALS_DIR.mkdir(parents=True, exist_ok=True)
    path = PROPOSALS_DIR / f"{_slug(title)}.md"
    front = [
        "---",
        f"titolo: {title}",
        f"fonti: [{', '.join(sources)}]",
        f"creata: {date.today().isoformat()}",
        "origine: risposta_agente",
        "approvata: false",
    ]
    if update_of:
        front.append(f"aggiorna: {update_of}")
    front.append("---")
    path.write_text("\n".join(front) + f"\n\n# {title}\n\n{content.strip()}\n", encoding="utf-8")
    kind = f"aggiornamento di '{update_of}'" if update_of else "nuova pagina"
    return f"Proposta salvata ({kind}) in attesa di approvazione dell'utente: {path.name}"


# ------------------------------------------------------------------ utilità
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
          "log": math.log, "exp": math.exp, "pow": pow, "log10": math.log10,
          "erf": math.erf, "erfc": math.erfc, "comb": math.comb, "factorial": math.factorial}


def _normalize(expr: str) -> str:
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    # virgola decimale all'italiana (3,6) solo se NON è un separatore di argomenti (pow(1.003, 300))
    if "(" not in expr or not re.search(r"[a-z_]\w*\(", expr):
        expr = re.sub(r"(?<=\d),(?=\d)", ".", expr)
    return expr


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("espressione non consentita")


@tool
def calculator(expression: str) -> str:
    """Calcola un'espressione matematica, es. "(1200 * 0.22) + 350", "1.003**300" o "sqrt(16)".
    Operatori: + - * / // % ** (o ^). Funzioni: sqrt, pow, log, log10, exp, abs, round, min, max,
    erf, erfc (p-value normale bilaterale = erfc(abs(z)/sqrt(2))), comb(n,k), factorial(n).
    Usa il punto per i decimali. Usalo SEMPRE per i conti invece di farli a mente."""
    expr = _normalize(expression)
    try:
        result = _eval(ast.parse(expr, mode="eval"))
        return str(round(result, 10) if isinstance(result, float) else result)
    except Exception as e:
        return (f"Errore nel calcolo di '{expr}': {e}. Usa solo numeri con il punto decimale, "
                "+ - * / ** e le funzioni sqrt, pow, log, log10, exp, abs, round, min, max, "
                "erf, erfc, comb, factorial.")


# ---------------------------------------------------------------- immagini
@tool
def generate_image(prompt: str, width: int = 512, height: int = 512) -> str:
    """Genera un'immagine da una descrizione. Scrivi il `prompt` in INGLESE, dettagliato
    (soggetto, stile, luce, inquadratura). Richiede circa 1-2 minuti."""
    from gpu_manager import GPU

    path = GPU.generate_image(prompt, width=width, height=height)
    t = GPU.last_timings
    return (f"Immagine generata: {path}\n"
            f"(generazione {t.get('generate', 0):.0f}s, cambio modelli "
            f"{sum(v for k, v in t.items() if k != 'generate'):.0f}s)")


TOOLS = [
    search_documents,
    expand_context,
    list_documents,
    search_wiki,
    read_wiki_page,
    list_wiki,
    propose_wiki_page,
    calculator,
    # generate_image,  # in standby: per riattivarlo togli il commento
]
