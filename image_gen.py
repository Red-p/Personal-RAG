"""Generazione di immagini in-process con stable-diffusion.cpp (stable-diffusion-cpp-python).

Il modello si configura in IMAGE_MODEL: le chiavi sono passate così come sono a
StableDiffusion(...), quindi si può cambiare modello (FLUX Klein, Z-Image, SDXL…)
senza toccare il codice. Lasciare None i file che il modello non usa.
"""
from __future__ import annotations

import gc
import os
from datetime import datetime
from pathlib import Path


def _cuda_on_path() -> None:
    """stable-diffusion.dll cerca cudart/cublas nel PATH (o in CUDA_PATH): li rende visibili."""
    if os.name != "nt":
        return
    if not os.environ.get("CUDA_PATH"):
        found = sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("v*"), reverse=True)
        if found:
            os.environ["CUDA_PATH"] = str(found[0])
    if os.environ.get("CUDA_PATH"):
        bin_dir = str(Path(os.environ["CUDA_PATH"]) / "bin")
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


_cuda_on_path()

PROJECT_DIR = Path(__file__).parent
IMAGE_MODELS_DIR = PROJECT_DIR / "models" / "image"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "images"

# --- CONFIGURA QUI IL MODELLO DI IMMAGINI ------------------------------------
# Z-Image-Turbo (6B): trasformatore GGUF + text encoder Qwen3-4B (GGUF) + VAE di FLUX.1.
# Con 6 GB di VRAM il text encoder resta sulla CPU (gira una volta per prompt).
IMAGE_MODEL: dict = {
    "diffusion_model_path": IMAGE_MODELS_DIR / "z-image-turbo-Q5_K_M.gguf",
    "llm_path": IMAGE_MODELS_DIR / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",  # text encoder
    "vae_path": IMAGE_MODELS_DIR / "ae.safetensors",                       # VAE FLUX.1
    "keep_clip_on_cpu": True,      # text encoder in RAM, non in VRAM
    "diffusion_flash_attn": True,  # meno VRAM durante la diffusione
    "offload_params_to_cpu": True, # pesi in RAM, spostati in VRAM solo quando servono
}
GENERATION_DEFAULTS: dict = {
    "width": 512,
    "height": 512,
    "sample_steps": 8,   # modello "turbo": pochi passi
    "cfg_scale": 1.0,    # i modelli distillati non usano CFG
}
# ------------------------------------------------------------------------------


class ImageGenerator:
    """Carica il modello solo quando serve e lo libera subito dopo."""

    def __init__(self, model_config: dict | None = None, defaults: dict | None = None):
        self.model_config = model_config or IMAGE_MODEL
        self.defaults = {**GENERATION_DEFAULTS, **(defaults or {})}
        self._sd = None

    @property
    def loaded(self) -> bool:
        return self._sd is not None

    def load(self) -> None:
        if self._sd is not None:
            return
        from stable_diffusion_cpp import StableDiffusion

        kwargs = {}
        for key, val in self.model_config.items():
            if val is None:
                continue
            if isinstance(val, Path):
                if not val.is_file():
                    raise FileNotFoundError(f"File del modello di immagini mancante: {val}")
                val = str(val)
            kwargs[key] = val
        self._sd = StableDiffusion(**kwargs)

    def unload(self) -> None:
        """Libera VRAM e RAM; il modello resta solo su disco."""
        if self._sd is None:
            return
        close = getattr(self._sd, "close", None)
        if callable(close):
            close()
        self._sd = None
        gc.collect()

    def generate(self, prompt: str, negative_prompt: str = "", **overrides) -> Path:
        if self._sd is None:
            raise RuntimeError("Modello di immagini non caricato")
        params = {**self.defaults, **overrides}
        images = self._sd.generate_image(prompt=prompt, negative_prompt=negative_prompt, **params)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.png"
        images[0].save(path)
        return path
