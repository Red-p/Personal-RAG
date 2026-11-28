"""Pipeline completa del lakehouse.

  1. llama-server acceso   -> ingest.py        PDF -> bronze -> silver (testo, OCR, classificazione LLM)
  2.                       -> build_wiki.py    pagine .md dal silver, con le sintesi dell'LLM (--no-sync)
  3. llama-server spento   -> build_gold.py    silver -> gold (chunk + embedding su GPU libera) -> Qdrant
  4.                       -> build_wiki.py    indicizzazione della wiki in Qdrant (--sync-only)

Uso (con l'app Streamlit CHIUSA: Qdrant locale ammette un solo processo):
  python run_all.py                   # aggiornamento: solo ciò che è nuovo o cambiato
  python run_all.py --rebuild         # rifà tutto e SOVRASCRIVE Qdrant (silver, gold, collection, wiki)
  python run_all.py --retry-errors    # ritenta anche i PDF finiti in errore
  python run_all.py --device cpu      # embedding su CPU (default: cuda, con l'LLM già spento)

Tutto l'output va a schermo e in logs\\run_all_<data>.log (resta sul tuo PC).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
PY = str(PROJECT_DIR / ".venv" / "Scripts" / "python.exe")  # sempre il Python del venv

# se lanciato con un altro Python (es. "python run_all.py"), si rilancia col venv
if Path(sys.executable).resolve() != Path(PY).resolve():
    if not Path(PY).is_file():
        sys.exit(f"Python del venv non trovato: {PY}")
    sys.exit(subprocess.call([PY, str(Path(__file__).resolve()), *sys.argv[1:]], cwd=PROJECT_DIR))

import privacy  # noqa: F401,E402  (prima di ogni altra libreria)

import argparse  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

MAX_ATTEMPTS = 3
LOG_DIR = PROJECT_DIR / "logs"


def run(cmd: list[str], log) -> int:
    """Esegue un comando mostrando l'output in diretta e salvandolo nel log."""
    line = f"\n$ {' '.join(cmd)}\n"
    print(line, end="")
    log.write(line)
    proc = subprocess.Popen(cmd, cwd=PROJECT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1,
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    for l in proc.stdout:
        print(l, end="")
        log.write(l)
        log.flush()
    return proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="rifà silver e gold e ricrea da zero la collection Qdrant (sovrascrive)")
    ap.add_argument("--retry-errors", action="store_true", help="ritenta i PDF finiti in errore")
    ap.add_argument("--device", default="cuda", help="device degli embedding (default: cuda; l'LLM è già spento)")
    args = ap.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"run_all_{datetime.now():%Y%m%d_%H%M%S}.log"
    t0 = time.time()

    from ingest import pending
    from llm import LlamaServer

    with open(log_path, "w", encoding="utf-8") as log:
        # ------------------------------------------------ fase con l'LLM acceso
        print("Avvio di llama-server (classificazione e sintesi della wiki)…")
        server = LlamaServer()
        try:
            server.start()
            print("llama-server pronto.")
        except Exception as e:
            print(f"llama-server non avviato ({e}): proseguo senza classificazione LLM e senza sintesi.")
            server = None

        try:
            done = False
            for attempt in range(1, MAX_ATTEMPTS + 1):
                print(f"\n=== 1. Ingestione (bronze -> silver): tentativo {attempt}/{MAX_ATTEMPTS} ===")
                cmd = [PY, "ingest.py"]
                if attempt == 1 and args.rebuild:
                    cmd.append("--rebuild")   # solo al primo giro: i successivi riprendono da dove si è fermato
                if attempt == 1 and args.retry_errors:
                    cmd.append("--retry-errors")
                code = run(cmd, log)
                left = pending()
                if left == 0:
                    done = True
                    break
                print(f"Ingestione non completa (codice {code}, da indicizzare: {left}).")
            run([PY, "ingest.py", "--status"], log)
            if not done:
                print("\nIngestione NON completata: mi fermo. Vedi il log:", log_path)
                return 1

            print("\n=== 2. Wiki: pagine .md dal silver ===")
            cmd = [PY, "build_wiki.py", "--no-sync"] + ([] if server else ["--no-llm"])
            if run(cmd, log) != 0:
                print("\nbuild_wiki.py terminato con errore. Vedi il log:", log_path)
                return 1
        finally:
            if server is not None:
                print("\nSpegnimento di llama-server (la GPU resta libera per gli embedding)…")
                server.stop()

        # ------------------------------------------------ fase con la GPU libera
        print("\n=== 3. Gold (chunk + embedding) -> Qdrant ===")
        cmd = [PY, "build_gold.py", "--device", args.device] + (["--rebuild"] if args.rebuild else [])
        if run(cmd, log) != 0:
            print("\nbuild_gold.py terminato con errore. Vedi il log:", log_path)
            return 1

        print("\n=== 4. Wiki -> Qdrant ===")
        cmd = [PY, "build_wiki.py", "--sync-only", "--device", args.device] + (["--full"] if args.rebuild else [])
        if run(cmd, log) != 0:
            print("\nIndicizzazione della wiki terminata con errore. Vedi il log:", log_path)
            return 1

    print(f"\nFatto in {(time.time() - t0) / 60:.1f} min. Log: {log_path}")
    print("Ora puoi avviare l'app:  .venv\\Scripts\\python.exe -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
