"""Reranker cross-encoder per RAGEverything: BAAI/bge-reranker-v2-m3 (multilingua, cross-lingua IT/EN)."""
from __future__ import annotations

import privacy  # noqa: F401  (prima di ogni altra libreria: niente rete né telemetria)

import config
from local_models import BGEReranker
from retriever import Hit

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"  # caricato da config.RERANK_MODEL_DIR


class Reranker:
    def __init__(self, device: str = "cpu", max_length: int = 1024):
        self.max_length = max_length
        self.model = BGEReranker(config.RERANK_MODEL_DIR, device=device)

    def rerank(
        self,
        query: str,
        hits: list[Hit],
        top_k: int = 5,
        min_score: float | None = None,
        rel_score: float | None = None,
    ) -> list[Hit]:
        """Riordina i candidati; punteggi normalizzati 0-1.
        min_score: soglia assoluta (scarta sotto questo valore).
        rel_score: soglia relativa al migliore (es. 0.5 = scarta sotto il 50% del primo)."""
        if not hits:
            return []
        # il reranker legge anche l'intestazione del documento (cartella, file, tipo, emittente, data):
        # "il canone è di 650 €" da solo non dice che si tratta del contratto d'affitto
        texts = [f"{h.payload['header']}\n{h.text}" if h.payload.get("header") else h.text for h in hits]
        scores = self.model.compute_score(
            [[query, t] for t in texts], normalize=True, max_length=self.max_length
        )
        if isinstance(scores, float):
            scores = [scores]
        ranked = sorted(
            (Hit(h.id, h.text, float(s), h.payload) for h, s in zip(hits, scores)),
            key=lambda h: h.score,
            reverse=True,
        )
        if min_score is not None:
            ranked = [h for h in ranked if h.score >= min_score]
        if rel_score is not None and ranked:
            cut = ranked[0].score * rel_score
            ranked = [h for h in ranked if h.score >= cut]
        return ranked[:top_k]
