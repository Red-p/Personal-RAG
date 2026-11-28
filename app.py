"""Interfaccia Streamlit per provare l'agente.

Avvio:  streamlit run app.py
"""
import privacy  # noqa: F401  (prima di ogni altra libreria: niente rete né telemetria)
import re
import time
import uuid
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

st.set_page_config(page_title="RAGEverything", page_icon="📚", layout="wide")


REASONING_LEVELS = ["off", "low", "medium", "high"]


@st.cache_resource(show_spinner="Avvio di llama-server…")
def load_server():
    from langgraph.checkpoint.memory import MemorySaver

    from gpu_manager import GPU
    from llm import LlamaServer

    server = LlamaServer(reasoning_effort="high")
    server.start()
    GPU.register_server(server)  # la generazione di immagini può mettere il server in sleep
    return server, MemorySaver()  # memoria condivisa tra i livelli di reasoning


@st.cache_resource(show_spinner=False)
def load_graph(effort: str):
    from agent import build_graph
    from chat_model import make_chat_model

    server, memory = load_server()
    return build_graph(make_chat_model(server, reasoning_effort=effort), checkpointer=memory)


server, _ = load_server()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []  # [(ruolo, testo, passi_tool, immagini, statistiche)]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("RAGEverything")
    st.caption(f"Modello: `{server.model_path.name}`")
    stato = server.status()
    icona = {"loaded": "🟢 caricato", "loading": "⏳ in caricamento", "unloaded": "💤 in sleep"}
    st.caption(f"Nemotron: {icona.get(stato, '🔴 ' + stato)}")
    effort = st.select_slider("Reasoning", options=REASONING_LEVELS, value="high")
    show_steps = st.toggle("Mostra chiamate ai tool", value=True)
    show_reasoning = st.toggle("Mostra ragionamento", value=True)
    if st.button("Nuova conversazione", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()

# --------------------------------------------------------------- storico
def render_steps(steps):
    if show_steps and steps:
        with st.expander(f"🔧 {len(steps)} passi con i tool"):
            for s in steps:
                st.markdown(s)


IMG_RE = re.compile(r"Immagine generata: (.+?\.png)")

class GenSpeed:
    """Token/s in generazione: conta i token in streaming e misura solo il tempo tra il primo
    e l'ultimo token di ogni chiamata all'LLM (esclusi lettura del prompt ed esecuzione dei tool)."""

    def __init__(self):
        self.tokens, self.seconds = 0, 0.0
        self.step_start = self.step_last = None
        self.step_tokens = 0

    def token(self):
        now = time.perf_counter()
        if self.step_start is None:
            self.step_start, self.step_tokens = now, 0
        else:
            self.step_tokens += 1  # il primo token segna l'inizio: si contano gli intervalli
        self.step_last = now

    def end_step(self):
        if self.step_start is not None:
            self.tokens += self.step_tokens
            self.seconds += self.step_last - self.step_start
        self.step_start = None

    @property
    def rate(self) -> float:
        t = self.seconds + ((self.step_last - self.step_start) if self.step_start else 0)
        n = self.tokens + (self.step_tokens if self.step_start else 0)
        return n / t if t > 0 else 0.0

    def label(self, final: bool = False) -> str:
        n = self.tokens + (self.step_tokens if self.step_start else 0)
        return f"⚡ {self.rate:.1f} token/s" + (f" · {n} token generati" if final else "")


for role, text, steps, images, *stats in st.session_state.history:
    with st.chat_message(role):
        if role == "assistant":
            render_steps(steps)
        for img in images:
            st.image(img)
        st.markdown(text)
        if stats and stats[0]:
            st.caption(stats[0])

# ------------------------------------------------------------------ input
if prompt := st.chat_input("Fai una domanda sui tuoi documenti…"):
    st.session_state.history.append(("user", prompt, [], [], ""))
    with st.chat_message("user"):
        st.markdown(prompt)

    from agent import config

    graph = load_graph(effort)
    with st.chat_message("assistant"):
        status = st.status("Sto pensando…", expanded=True)
        answer_box = st.empty()
        speed_box = st.empty()
        speed = GenSpeed()
        steps, answer, images = [], "", []
        live_reasoning, live_answer, reasoning_box = "", "", None
        try:
            for mode, payload in graph.stream(
                {"messages": [HumanMessage(prompt)]},
                config(st.session_state.thread_id),
                stream_mode=["messages", "updates"],
            ):
                # ---- token in diretta (ragionamento e risposta) ----
                if mode == "messages":
                    chunk, meta = payload
                    if meta.get("langgraph_node") != "agent":
                        continue
                    r = chunk.additional_kwargs.get("reasoning_content")
                    if r or chunk.content or getattr(chunk, "tool_call_chunks", None):
                        speed.token()  # ragionamento, risposta e chiamate ai tool sono tutti token generati
                        speed_box.caption(speed.label())
                    if r and show_reasoning:
                        live_reasoning += r
                        if reasoning_box is None:
                            reasoning_box = status.empty()
                        reasoning_box.markdown(f"💭 _{live_reasoning}_ ▌")
                    if chunk.content:
                        live_answer += str(chunk.content)
                        answer_box.markdown(live_answer + " ▌")
                    continue

                # ---- passo completato (chiamate ai tool / risultati) ----
                for node, data in payload.items():
                    for m in (data or {}).get("messages", []):
                        if isinstance(m, AIMessage):
                            speed.end_step()  # fine di una chiamata all'LLM: il tempo dei tool non conta
                            if live_reasoning:  # chiude il blocco di ragionamento di questo passo
                                reasoning_box.markdown(f"💭 _{live_reasoning}_")
                                steps.append(f"💭 _{live_reasoning}_")
                            live_reasoning, reasoning_box = "", None
                            if m.tool_calls:
                                live_answer = ""
                                answer_box.empty()
                        if isinstance(m, AIMessage) and m.tool_calls:
                            for tc in m.tool_calls:
                                s = f"**→ {tc['name']}** `{tc['args']}`"
                                steps.append(s)
                                status.markdown(s)
                        elif isinstance(m, ToolMessage):
                            found = IMG_RE.search(str(m.content))
                            if found and Path(found.group(1)).is_file():
                                images.append(found.group(1))
                            preview = str(m.content)
                            preview = preview[:600] + ("…" if len(preview) > 600 else "")
                            s = f"**← {m.name}**\n\n```\n{preview}\n```"
                            steps.append(s)
                            status.markdown(s)
                        elif isinstance(m, AIMessage):
                            answer = str(m.content)
            status.update(label=f"Fatto ({len(steps)} passi)", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Errore", state="error")
            answer = f"⚠️ Errore: `{e}`"
        speed.end_step()
        stats = speed.label(final=True) if speed.tokens else ""
        answer_box.empty()
        speed_box.empty()
        for img in images:
            st.image(img)
        st.markdown(answer or live_answer or "_(nessuna risposta)_")
        if stats:
            st.caption(stats)

    st.session_state.history.append(("assistant", answer, steps, images, stats))
