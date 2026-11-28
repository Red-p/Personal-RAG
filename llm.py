"""Gestione di llama-server (llama.cpp) in ROUTER MODE per Nemotron-3.5-Bolt-E4B.

Il processo del server resta sempre acceso; il modello viene caricato/scaricato a comando:
- sleep(): salva la KV cache dello slot su disco + POST /models/unload  -> VRAM libera subito
- wake():  POST /models/load + ripristino KV cache                      -> ~3 s (file in cache)
Se il modello è scaricato, la prima richiesta lo ricarica comunque da sola (autoload).

Parametri del modello: KV cache q4_0, flash attention, tutti i layer su GPU, reasoning attivo.
"""
from __future__ import annotations

import atexit
import subprocess
import time
from pathlib import Path

import requests

PROJECT_DIR = Path(__file__).parent
SERVER_EXE = PROJECT_DIR / "llama-server" / "llama-server.exe"
DEFAULT_MODEL = PROJECT_DIR / "models" / "image" / "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf"
SLOTS_DIR = PROJECT_DIR / "slots"
PRESET_FILE = PROJECT_DIR / "llama-server-models.ini"
LOG_FILE = PROJECT_DIR / "llama-server.log"
SLOT_FILE = "conversation.bin"
MODEL_ALIAS = "nemotron"


class LlamaServer:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        port: int = 8080,
        n_ctx: int = 8192 * 2,
        n_gpu_layers: int = 99,
        kv_cache_type: str = "q4_0",
        reasoning_effort: str = "high",
    ):
        self.model_path = Path(model_path)
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.model = MODEL_ALIAS
        self.reasoning_effort = reasoning_effort
        # preset del modello per il router (stesse opzioni della riga di comando, senza "--")
        self.preset = {
            "model": self.model_path.as_posix(),
            "ctx-size": n_ctx,
            "n-gpu-layers": n_gpu_layers,
            "flash-attn": "on",
            "cache-type-k": kv_cache_type,
            "cache-type-v": kv_cache_type,
            "parallel": 1,                    # un solo slot: una conversazione alla volta
            "jinja": "true",                  # template del modello: tool calling nativo
            "reasoning": "on",
            "reasoning-effort": reasoning_effort,
            "reasoning-format": "deepseek",   # ragionamento separato in reasoning_content
            "slot-save-path": SLOTS_DIR.as_posix(),
        }
        self._proc: subprocess.Popen | None = None
        self._has_saved_slot = False
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return f"{self.url}/v1"

    # ------------------------------------------------------------- processo
    def _write_preset(self) -> None:
        lines = [f"[{self.model}]"] + [f"{k} = {v}" for k, v in self.preset.items()]
        PRESET_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def start(self, timeout: float = 120, load_model: bool = True) -> None:
        """Avvia il router (se non è già in ascolto) e, di default, carica il modello."""
        if not self._healthy():
            if not SERVER_EXE.is_file():
                raise FileNotFoundError(f"llama-server non trovato: {SERVER_EXE}")
            SLOTS_DIR.mkdir(exist_ok=True)
            self._write_preset()
            log = open(LOG_FILE, "ab")
            self._proc = subprocess.Popen(
                [str(SERVER_EXE), "--host", "127.0.0.1", "--port", str(self.port),
                 "--models-preset", str(PRESET_FILE), "--models-max", "1"],
                stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            deadline = time.time() + timeout
            while not self._healthy():
                if self._proc.poll() is not None:
                    raise RuntimeError(f"llama-server terminato all'avvio, vedi {LOG_FILE}")
                if time.time() > deadline:
                    raise TimeoutError(f"llama-server non pronto dopo {timeout}s, vedi {LOG_FILE}")
                time.sleep(0.5)
        if load_model:
            self.load()

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def _healthy(self) -> bool:
        try:
            return requests.get(f"{self.url}/health", timeout=2).status_code == 200
        except requests.RequestException:
            return False

    # -------------------------------------------------------- stato modello
    def status(self) -> str:
        """'loaded', 'loading', 'unloaded' o 'offline'."""
        try:
            models = requests.get(f"{self.url}/models", timeout=5).json().get("data", [])
        except requests.RequestException:
            return "offline"
        for m in models:
            if m.get("id") == self.model:
                st = m.get("status", {})
                return st.get("value", "unknown") if isinstance(st, dict) else str(st)
        return "unknown"

    @property
    def awake(self) -> bool:
        return self.status() == "loaded"

    def load(self, timeout: float = 120) -> None:
        if self.awake:
            return
        requests.post(f"{self.url}/models/load", json={"model": self.model}, timeout=timeout)
        deadline = time.time() + timeout
        while self.status() != "loaded":
            if time.time() > deadline:
                raise TimeoutError(f"modello non caricato dopo {timeout}s, vedi {LOG_FILE}")
            time.sleep(0.3)

    def unload(self, timeout: float = 60) -> None:
        if self.status() in ("unloaded", "offline"):
            return
        requests.post(f"{self.url}/models/unload", json={"model": self.model}, timeout=timeout)
        deadline = time.time() + timeout
        while self.status() not in ("unloaded", "offline"):
            if time.time() > deadline:
                raise TimeoutError("il modello non si è scaricato in tempo")
            time.sleep(0.3)

    # ----------------------------------------------------------- KV cache
    def _slot(self, action: str) -> bool:
        try:
            r = requests.post(
                f"{self.url}/slots/0?action={action}&model={self.model}",
                json={"filename": SLOT_FILE, "model": self.model}, timeout=60,
            )
            return r.ok
        except requests.RequestException:
            return False

    def save_slot(self) -> bool:
        return self._slot("save")

    def restore_slot(self) -> bool:
        return self._slot("restore")

    # -------------------------------------------------------- sleep / wake
    def sleep(self) -> None:
        """Salva la KV cache su disco e scarica il modello: VRAM libera, router acceso."""
        if not self.awake:
            return
        self._has_saved_slot = self.save_slot()
        self.unload()

    def wake(self) -> None:
        """Ricarica il modello e ripristina la KV cache (se fallisce, il prompt viene rielaborato)."""
        self.load()
        if self._has_saved_slot:
            self.restore_slot()
            self._has_saved_slot = False


if __name__ == "__main__":
    import subprocess as sp

    vram = lambda: sp.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    srv = LlamaServer(port=8091)
    srv.start()
    ask = lambda msgs: requests.post(f"{srv.base_url}/chat/completions", json={
        "model": srv.model, "messages": msgs, "max_tokens": 600}, timeout=300).json()
    first = [{"role": "user", "content": "Ricorda il numero 4721. Rispondi solo OK."}]
    r = ask(first)
    print("1)", r["choices"][0]["message"]["content"], "| stato:", srv.status(), "| VRAM:", vram())
    t = time.time(); srv.sleep()
    print(f"2) sleep {time.time() - t:.1f}s | stato:", srv.status(), "| VRAM:", vram())
    t = time.time(); srv.wake()
    print(f"3) wake {time.time() - t:.1f}s | stato:", srv.status(), "| VRAM:", vram())
    r = ask(first + [{"role": "assistant", "content": "OK"},
                     {"role": "user", "content": "Che numero ti ho detto?"}])
    print("4)", r["choices"][0]["message"]["content"], "| token dalla cache:", r.get("timings", {}).get("cache_n"))
    srv.stop()
