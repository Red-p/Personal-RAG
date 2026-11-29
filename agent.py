"""Grafo LangGraph dell'agentic RAG: agent <-> tools, con memoria della conversazione."""
from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tools import TOOLS

RECURSION_LIMIT = 15  # limite di passi agent/tools per domanda
CHARS_PER_TOKEN = 3.5
CTX_TOKENS = 16384           # ctx-size di llama-server
RESERVE_TOKENS = 4096 + 800  # risposta (max_tokens, incluso il ragionamento) + schemi dei tool
TOOL_RESULT_TOKENS = 3500    # tetto per ogni singolo risultato di tool del turno corrente

SYSTEM_PROMPT = """\
Sei un agente LOCALE che gira interamente sul computer dell'utente.
- NON hai accesso a internet e non devi mai cercare, citare o suggerire di consultare fonti online
  come se tu potessi farlo.
- Puoi lavorare SOLO sui documenti contenuti nella cartella Z:\\Database (e sulla sua wiki),
  attraverso gli strumenti forniti. Non devi mai tentare in alcun modo di leggere, elencare o
  scrivere file fuori da quella cartella, né chiedere percorsi esterni.
- Se una richiesta richiede internet o file fuori da Z:\\Database, spiega che non puoi farlo.

Rispondi sulle informazioni nei documenti personali dell'utente (bollette, contratti, documenti
di casa, lavoro, università…). I documenti sono in italiano e in inglese; rispondi SEMPRE in italiano.

Organizzazione dei documenti: le cartelle principali sono Personale, Universita, casa, lavoro.
I risultati riportano tipo di documento, data, emittente e importo quando disponibili.

Hai due livelli di informazione:
- la WIKI: pagine di sintesi per cartella, con totali, conteggi, periodi ed elenchi dei documenti
  (numeri già calcolati, affidabili). search_wiki restituisce pagine intere.
- i DOCUMENTI: passaggi precisi dei PDF originali, con file e pagina. search_documents restituisce
  i 5 passaggi più pertinenti, quindi NON basta per totali o conteggi su molti documenti.

La wiki NON contiene il testo dei documenti: contiene solo numeri ed elenchi per cartella.

Come lavorare:
- Totali, conteggi, periodi, "che documenti ho su…", "quanto ho speso in…": usa search_wiki.
- Un fatto preciso (una data, un importo, una clausola, un nome, "quando…", "chi…", "dove…"):
  usa DIRETTAMENTE search_documents, senza passare dalla wiki.
- Se search_wiki non trova nulla o non basta, passa subito a search_documents.
- read_wiki_page solo per aprire una pagina citata da un link [[nome]] o segnalata da search_wiki
  come non inclusa; list_wiki solo per esplorare quali pagine esistono.
- Se la domanda riguarda un ambito preciso, limita la ricerca con `folder` (es. folder="casa").
  Se un folder dà errore o nessun risultato, riprova SENZA folder.
- Se i risultati non bastano, riformula la query e riprova; se un passaggio è tagliato usa expand_context.
- Dei turni precedenti vedi solo una nota con gli strumenti usati e i file letti, non i risultati.
  Se ti serve un dettaglio di quei file, richiama lo strumento.
- Se l'utente insiste che un'informazione c'è, NON rispondere che hai già cercato: una ricerca
  senza risultati non prova che manchi. Cerca di nuovo con query diverse (sinonimi, termini in
  inglese, nome dell'emittente, anno), senza folder, poi con list_documents ed expand_context.
- OGNI numero che non è già scritto nella domanda o nei documenti DEVE venire da calculator:
  non fare MAI conti a mente, nemmeno quelli semplici. calculator gestisce anche la statistica:
  radici (sqrt), potenze (**), probabilità, z-score, p-value normali (erfc(abs(z)/sqrt(2))),
  coefficienti binomiali (comb). Puoi calcolare un'intera formula in una sola chiamata.
- Se un risultato è impossibile (es. una probabilità > 1), ricontrolla la formula e ricalcola.
- Basa la risposta SOLO su quanto restituito dagli strumenti e cita le fonti tra parentesi
  quadre, es. [contratto_rossi.pdf]. Se non trovi l'informazione, dillo chiaramente.
- Per saluti o domande che non riguardano i documenti rispondi direttamente, senza strumenti.
- Usa propose_wiki_page solo per sintesi davvero utili e ben supportate da fonti.
"""


def _tokens(m) -> int:
    text = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
    calls = json.dumps(getattr(m, "tool_calls", None) or [], ensure_ascii=False)
    return int((len(text) + len(calls)) / CHARS_PER_TOKEN) + 4


def _sources(text: str) -> list[str]:
    found = re.findall(r"fonte: ([^,)\n]+)", text) + re.findall(r"\[\[([^\]]+)\]\]", text)
    return list(dict.fromkeys(f.strip() for f in found))


def _compact_turn(turn: list) -> list:
    """Turno passato -> domanda + risposta finale + nota con tool chiamati e file letti."""
    calls, files, answer = [], [], ""
    for m in turn:
        if isinstance(m, AIMessage):
            for c in m.tool_calls or []:
                args = ", ".join(f"{k}={v!r}" for k, v in c["args"].items())
                calls.append(f"{c['name']}({args})"[:200])
            if not m.tool_calls:
                answer = m.content if isinstance(m.content, str) else str(m.content)
        elif isinstance(m, ToolMessage):
            files += _sources(str(m.content))
    out = [m for m in turn if isinstance(m, HumanMessage)][:1]
    if calls:
        files = list(dict.fromkeys(files))
        answer += ("\n\n[nota interna, non ripeterla: strumenti usati: " + "; ".join(calls)
                   + "; file letti: " + (", ".join(files) or "nessuno") + "]")
    if answer:
        out.append(AIMessage(answer))
    return out


def _cap(m):
    limit = int(TOOL_RESULT_TOKENS * CHARS_PER_TOKEN)
    if isinstance(m, ToolMessage) and isinstance(m.content, str) and len(m.content) > limit:
        m = m.model_copy(update={"content": m.content[:limit] + "\n[... risultato troncato]"})
    return m


def _trim(messages: list) -> list:
    """Turno corrente intero (risultati dei tool con un tetto); turni passati compattati;
    i turni più vecchi vengono scartati finché tutto sta nel budget di contesto."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)] or [0]
    turns = [messages[a:b] for a, b in zip(starts, starts[1:] + [len(messages)])]
    current = [_cap(m) for m in turns[-1]]
    past = [_compact_turn(t) for t in turns[:-1]]

    budget = CTX_TOKENS - RESERVE_TOKENS - int(len(SYSTEM_PROMPT) / CHARS_PER_TOKEN)
    used = sum(_tokens(m) for m in current)
    # turno corrente troppo lungo: si accorciano i risultati dei tool più vecchi del turno
    for i, m in enumerate(current):
        if used <= budget:
            break
        if isinstance(m, ToolMessage) and _tokens(m) > 200:
            short = m.model_copy(update={"content": str(m.content)[:600] + "\n[... risultato troncato per spazio]"})
            used -= _tokens(m) - _tokens(short)
            current[i] = short

    kept = []
    for t in reversed(past):
        cost = sum(_tokens(m) for m in t)
        if used + cost > budget:
            break
        kept = t + kept
        used += cost
    return kept + current


def build_graph(chat_model, checkpointer=None):
    model = chat_model.bind_tools(TOOLS)

    def agent(state: MessagesState):
        msgs = [SystemMessage(SYSTEM_PROMPT)] + _trim(state["messages"])
        return {"messages": [model.invoke(msgs)]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)  # tool_calls -> "tools", altrimenti END
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or MemorySaver())


def config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
