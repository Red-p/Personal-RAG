"""Impostazioni di privacy: nessun dato o chiamata verso servizi esterni.

Va importato PRIMA di qualsiasi altra libreria (langchain, transformers, FlagEmbedding…).

- Hugging Face: offline (usa solo i modelli già scaricati) e senza telemetria.
  Per il primo download dei modelli: impostare RAG_ALLOW_DOWNLOAD=1 (vedi download_models.py).
- LangChain/LangSmith: tracciamento disattivato.
- Telemetria generica disattivata (DO_NOT_TRACK).
"""
import os

_FORCED = {
    # LangChain / LangSmith: niente tracce inviate al cloud
    "LANGCHAIN_TRACING_V2": "false",
    "LANGSMITH_TRACING": "false",
    "LANGCHAIN_TRACING": "false",
    # Hugging Face: niente telemetria
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    # convenzione generica per disattivare la telemetria
    "DO_NOT_TRACK": "1",
    "ANONYMIZED_TELEMETRY": "False",
}
os.environ.update(_FORCED)

if os.environ.get("RAG_ALLOW_DOWNLOAD") != "1":
    # nessun accesso alla rete: solo modelli già presenti in cache
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
