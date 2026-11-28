"""Retriever ibrido per RAGEverything.

- Embedding denso + sparso: BAAI/bge-m3 (multilingua, cross-lingua IT/EN)
- Fusione: RRF lato Qdrant
- Una sola collection, livelli distinti dal payload `kind` ("chunk" | "wiki")

Il reranking è in reranker.py.
"""
from __future__ import annotations

import privacy  # noqa: F401  (prima di ogni altra libreria: niente rete né telemetria)

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from qdrant_client import QdrantClient, models

from local_models import BGEM3

EMBED_MODEL = "BAAI/bge-m3"  # caricato da config.EMBED_MODEL_DIR
DENSE_DIM = 1024
DENSE, SPARSE = "dense", "sparse"

Kind = Literal["chunk", "wiki"]


@dataclass
class Hit:
    id: str
    text: str
    score: float
    payload: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.payload.get("source", "?")


def point_id(source: str, chunk_index: int, kind: str) -> str:
    """ID deterministico: reindicizzare lo stesso chunk lo sovrascrive invece di duplicarlo."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{kind}|{source}|{chunk_index}"))


def detect_lang(text: str) -> str:
    try:
        from langdetect import detect

        return detect(text[:1000])
    except Exception:
        return "unknown"


class Retriever:
    def __init__(
        self,
        collection: str | None = None,
        path: str | None = None,   # Qdrant locale (cartella); default: config.QDRANT_PATH
        url: str | None = None,    # oppure un server Qdrant
        device: str = "cpu",       # "cuda" durante l'ingestione (LLM spento)
    ):
        import config

        self.collection = collection or config.COLLECTION
        self.local = not url
        if url:
            self.client = QdrantClient(url=url, timeout=60)
        else:
            qpath = Path(path or config.QDRANT_PATH)
            qpath.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(qpath))
        self.embedder = BGEM3(config.EMBED_MODEL_DIR, device=device)
        self._ensure_collection()

    # ------------------------------------------------------------------ setup
    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE: models.VectorParams(
                        size=DENSE_DIM,
                        distance=models.Distance.COSINE,
                        on_disk=True,  # originali su disco, in RAM solo la versione int8
                    )
                },
                sparse_vectors_config={SPARSE: models.SparseVectorParams()},
                quantization_config=models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8, quantile=0.99, always_ram=True
                    )
                ),
            )
        if self.local:
            return  # Qdrant locale: gli indici sul payload non hanno effetto (ricerca esatta)
        for name, schema in [
            ("kind", models.PayloadSchemaType.KEYWORD),
            ("source", models.PayloadSchemaType.KEYWORD),
            ("lang", models.PayloadSchemaType.KEYWORD),
            ("chunk_index", models.PayloadSchemaType.INTEGER),
            ("folders", models.PayloadSchemaType.KEYWORD),
            ("doc_type", models.PayloadSchemaType.KEYWORD),
        ]:
            try:
                self.client.create_payload_index(self.collection, name, schema, wait=True)
            except Exception:
                pass  # Qdrant locale: gli indici sul payload non servono (ricerca esatta)

    # -------------------------------------------------------------- embedding
    def _encode(self, texts: list[str], batch_size: int = 16, max_length: int = 8192):
        out = self.embedder.encode(
            texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        sparse = [
            models.SparseVector(
                indices=[int(k) for k in w.keys()],
                values=[float(v) for v in w.values()],
            )
            for w in out["lexical_weights"]
        ]
        return out["dense_vecs"], sparse

    # ----------------------------------------------------------- indicizzazione
    def upsert(self, items: list[dict], kind: Kind = "chunk", batch_size: int = 16) -> None:
        """items: [{"text", "source", "chunk_index", ...metadati extra}]"""
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            dense, sparse = self._encode([it["text"] for it in batch], batch_size=batch_size)
            points = []
            for it, dv, sv in zip(batch, dense, sparse):
                payload = {**it, "kind": kind}
                payload.setdefault("lang", detect_lang(it["text"]))
                points.append(
                    models.PointStruct(
                        id=point_id(it["source"], it.get("chunk_index", 0), kind),
                        vector={DENSE: dv.tolist(), SPARSE: sv},
                        payload=payload,
                    )
                )
            self.client.upsert(self.collection, points=points, wait=False)

    def encode_texts(self, texts: list[str], batch_size: int = 16) -> tuple[list[list[float]], list[dict]]:
        """Embedding per il gold: (vettori densi, vettori sparsi come {"indices", "values"})."""
        dense, sparse = self._encode(texts, batch_size=batch_size)
        return ([d.tolist() for d in dense],
                [{"indices": list(s.indices), "values": list(s.values)} for s in sparse])

    def upsert_vectors(self, items: list[dict], kind: Kind = "chunk", batch_size: int = 128) -> None:
        """Carica punti con vettori GIÀ calcolati (dal gold): item = payload + "id", "dense", "sparse"."""
        for i in range(0, len(items), batch_size):
            points = []
            for it in items[i : i + batch_size]:
                payload = {k: v for k, v in it.items() if k not in ("id", "dense", "sparse")}
                payload["kind"] = kind
                sp = it["sparse"]
                points.append(models.PointStruct(
                    id=it["id"],
                    vector={DENSE: it["dense"],
                            SPARSE: models.SparseVector(indices=sp["indices"], values=sp["values"])},
                    payload=payload,
                ))
            self.client.upsert(self.collection, points=points, wait=False)

    def recreate_collection(self) -> None:
        """Cancella e ricrea la collection (vuota). Qdrant è ricostruibile dal gold e dalla wiki."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self._ensure_collection()

    def delete_source(self, source: str, kind: Kind | None = None) -> None:
        """Rimuove tutti i punti di un file (es. prima di reindicizzarlo)."""
        must = [models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        if kind:
            must.append(models.FieldCondition(key="kind", match=models.MatchValue(value=kind)))
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=must)),
        )

    # ---------------------------------------------------------------- ricerca
    @staticmethod
    def _filter(kind: Kind | None, source: str | None, lang: str | None,
                folder: str | None = None) -> models.Filter | None:
        must = []
        # `folders` nel payload contiene tutti i prefissi del percorso (es. "casa", "casa/Curiel")
        for key, val in (("kind", kind), ("source", source), ("lang", lang),
                         ("folders", folder.strip("/") if folder else None)):
            if val:
                must.append(models.FieldCondition(key=key, match=models.MatchValue(value=val)))
        return models.Filter(must=must) if must else None

    def retrieve(
        self,
        query: str,
        limit: int = 30,
        kind: Kind | None = "chunk",
        source: str | None = None,
        lang: str | None = None,
        folder: str | None = None,
    ) -> list[Hit]:
        """Ricerca ibrida denso + sparso con fusione RRF."""
        dense, sparse = self._encode([query], batch_size=1, max_length=512)
        flt = self._filter(kind, source, lang, folder)
        res = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=dense[0].tolist(), using=DENSE, limit=limit, filter=flt),
                models.Prefetch(query=sparse[0], using=SPARSE, limit=limit, filter=flt),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [Hit(str(p.id), p.payload.get("text", ""), p.score, p.payload) for p in res.points]

    # --------------------------------------------------------------- utilità
    def neighbors(self, source: str, chunk_index: int, window: int = 1) -> list[Hit]:
        """Chunk adiacenti (stesso file) per allargare il contesto."""
        flt = models.Filter(
            must=[
                models.FieldCondition(key="kind", match=models.MatchValue(value="chunk")),
                models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                models.FieldCondition(
                    key="chunk_index",
                    range=models.Range(gte=chunk_index - window, lte=chunk_index + window),
                ),
            ]
        )
        pts, _ = self.client.scroll(self.collection, scroll_filter=flt, limit=2 * window + 1)
        pts.sort(key=lambda p: p.payload.get("chunk_index", 0))
        return [Hit(str(p.id), p.payload.get("text", ""), 0.0, p.payload) for p in pts]

    def source_chunks(self, source: str, kind: Kind = "wiki", limit: int = 10000) -> list[Hit]:
        """Tutti i punti di un source, ordinati per chunk_index (es. per ricomporre una pagina wiki)."""
        flt = self._filter(kind, source, None)
        pts, offset = [], None
        while True:
            batch, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=256,
                                               offset=offset, with_payload=True)
            pts += batch
            if offset is None or len(pts) >= limit:
                break
        pts.sort(key=lambda p: p.payload.get("chunk_index", 0))
        return [Hit(str(p.id), p.payload.get("text", ""), 0.0, p.payload) for p in pts]

    def wiki_pages(self, folder: str | None = None) -> list[tuple[str, str]]:
        """[(page, title)] delle pagine wiki indicizzate, eventualmente sotto una cartella."""
        flt = self._filter("wiki", None, None, folder)
        pages: dict[str, str] = {}
        offset = None
        while True:
            pts, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=1000, offset=offset,
                                             with_payload=["source", "title"])
            for p in pts:
                pages.setdefault(p.payload.get("source", "?"), p.payload.get("title", ""))
            if offset is None:
                break
        return sorted(pages.items(), key=lambda kv: kv[1] or kv[0])

    def list_sources(self, kind: Kind = "chunk", limit: int = 5000) -> list[tuple[str, int]]:
        """Elenco dei file indicizzati con il numero di chunk."""
        flt = self._filter(kind, None, None)
        try:
            res = self.client.facet(self.collection, key="source", facet_filter=flt, limit=limit)
            return [(h.value, h.count) for h in res.hits]
        except Exception:  # Qdrant locale: facet non disponibile -> conteggio con scroll
            counts: dict[str, int] = {}
            offset = None
            while True:
                pts, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=1000,
                                                 offset=offset, with_payload=["source"])
                for p in pts:
                    s = p.payload.get("source", "?")
                    counts[s] = counts.get(s, 0) + 1
                if offset is None:
                    break
            return sorted(counts.items())[:limit]
