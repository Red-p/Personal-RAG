"""Gestione della VRAM condivisa (6 GB) tra llama-server (Nemotron) e il modello di immagini.

Un solo modello alla volta sulla GPU:
  generazione immagine = llama-server sleep (KV cache salvata su disco, server chiuso)
                         -> carica modello immagini -> genera -> scarica (resta su disco)
                         -> llama-server wake (riavvio + ripristino KV cache)
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from image_gen import ImageGenerator


class GPUManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.server = None  # istanza di llm.LlamaServer, registrata all'avvio
        self.images = ImageGenerator()
        self.last_timings: dict[str, float] = {}

    def register_server(self, server) -> None:
        self.server = server

    def generate_image(self, prompt: str, negative_prompt: str = "", **params) -> Path:
        with self._lock:
            t = {}
            t0 = time.perf_counter()
            if self.server is not None:
                self.server.sleep()
            t["llm_sleep"] = time.perf_counter() - t0
            try:
                t1 = time.perf_counter()
                self.images.load()
                t["image_load"] = time.perf_counter() - t1
                t2 = time.perf_counter()
                path = self.images.generate(prompt, negative_prompt, **params)
                t["generate"] = time.perf_counter() - t2
            finally:
                t3 = time.perf_counter()
                self.images.unload()
                t["image_unload"] = time.perf_counter() - t3
                if self.server is not None:  # risveglia sempre l'LLM, anche se la generazione fallisce
                    t4 = time.perf_counter()
                    self.server.wake()
                    t["llm_wake"] = time.perf_counter() - t4
            self.last_timings = t
            return path


GPU = GPUManager()
