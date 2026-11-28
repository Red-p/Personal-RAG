"""Caricamento diretto dei modelli bge-m3 e bge-reranker-v2-m3 dai file su disco.

Niente API di Hugging Face (from_pretrained / hub): l'architettura viene costruita dal
config.json e i pesi caricati con torch.load (bge-m3) o safetensors (reranker).
Le cartelle dei modelli sono in config.EMBED_MODEL_DIR / config.RERANK_MODEL_DIR.
"""
from __future__ import annotations

from pathlib import Path

import torch
from transformers import (PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForSequenceClassification,
                          XLMRobertaModel)


def _device_dtype(device: str):
    dev = torch.device(device)
    return dev, (torch.float16 if dev.type == "cuda" else torch.float32)


def _tokenizer(model_dir: Path) -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        bos_token="<s>", eos_token="</s>", unk_token="<unk>", sep_token="</s>",
        pad_token="<pad>", cls_token="<s>", mask_token="<mask>",
    )


def _load_state(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    return torch.load(str(path), map_location="cpu", weights_only=True)


class BGEM3:
    """Embedding denso (CLS normalizzato) + sparso (lexical weights) come FlagEmbedding."""

    def __init__(self, model_dir: Path, device: str = "cpu"):
        model_dir = Path(model_dir)
        self.device, self.dtype = _device_dtype(device)
        self.tokenizer = _tokenizer(model_dir)

        cfg = XLMRobertaConfig.from_json_file(str(model_dir / "config.json"))
        self.model = XLMRobertaModel(cfg, add_pooling_layer=False)
        state = _load_state(model_dir / "pytorch_model.bin")
        state = {k.removeprefix("roberta."): v for k, v in state.items() if not k.startswith("pooler.")}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        if missing or unexpected:
            raise RuntimeError(f"pesi bge-m3 non compatibili: mancanti={missing[:5]} inattesi={unexpected[:5]}")

        self.sparse_linear = torch.nn.Linear(cfg.hidden_size, 1)
        self.sparse_linear.load_state_dict(_load_state(model_dir / "sparse_linear.pt"))

        for m in (self.model, self.sparse_linear):
            m.to(self.device, self.dtype).eval()
        self.skip_ids = {self.tokenizer.cls_token_id, self.tokenizer.eos_token_id,
                         self.tokenizer.pad_token_id, self.tokenizer.unk_token_id}

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 16, max_length: int = 8192, **_) -> dict:
        dense_out, sparse_out = [], []
        # ordina per lunghezza: meno padding, più veloce
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            enc = self.tokenizer([texts[j] for j in idx], padding=True, truncation=True,
                                 max_length=max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state
            dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1)
            weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float()
            for row, ids, w in zip(dense.cpu().numpy(), enc["input_ids"].cpu().tolist(), weights.cpu().tolist()):
                lex: dict[str, float] = {}
                for t, v in zip(ids, w):
                    if t in self.skip_ids or v <= 0:
                        continue
                    k = str(t)
                    if v > lex.get(k, 0.0):
                        lex[k] = v
                dense_out.append(row)
                sparse_out.append(lex)
        # ripristina l'ordine originale
        inv = [0] * len(order)
        for pos, j in enumerate(order):
            inv[j] = pos
        import numpy as np

        return {"dense_vecs": np.stack([dense_out[inv[j]] for j in range(len(texts))]),
                "lexical_weights": [sparse_out[inv[j]] for j in range(len(texts))]}


class BGEReranker:
    """Cross-encoder: punteggio = sigmoid(logit) se normalize=True."""

    def __init__(self, model_dir: Path, device: str = "cpu"):
        model_dir = Path(model_dir)
        self.device, self.dtype = _device_dtype(device)
        self.tokenizer = _tokenizer(model_dir)
        cfg = XLMRobertaConfig.from_json_file(str(model_dir / "config.json"))
        self.model = XLMRobertaForSequenceClassification(cfg)
        missing, unexpected = self.model.load_state_dict(_load_state(model_dir / "model.safetensors"), strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        if missing or unexpected:
            raise RuntimeError(f"pesi reranker non compatibili: mancanti={missing[:5]} inattesi={unexpected[:5]}")
        self.model.to(self.device, self.dtype).eval()

    @torch.inference_mode()
    def compute_score(self, pairs: list[list[str]], normalize: bool = True, max_length: int = 1024,
                      batch_size: int = 16, **_) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = self.tokenizer([q for q, _ in batch], [p for _, p in batch], padding=True,
                                 truncation="only_second", max_length=max_length,
                                 return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.view(-1).float()
            scores += (torch.sigmoid(logits) if normalize else logits).cpu().tolist()
        return scores
