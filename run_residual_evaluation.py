import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import requests

directory = Path(__file__).resolve().parent
try:
    trainer = psutil.Process(24088)
    if any("train_residual.py" in arg for arg in trainer.cmdline()):
        trainer.wait()
except psutil.NoSuchProcess:
    pass
model_dir = directory / "residual-models"
if not (model_dir / "training.json").is_file():
    raise SystemExit("Residual model export is missing.")
url = "http://127.0.0.1:5003/"
with requests.Session() as session:
    session.trust_env = False
    with subprocess.Popen(
        [sys.executable, "-m", "flask", "--app", "app", "run", "--host", "127.0.0.1", "--port", "5003"],
        cwd=directory, env={**os.environ, "AIRCRAFT_MODEL_DIR": str(model_dir)},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as server:
        try:
            for _ in range(30):
                if server.poll() is not None:
                    raise SystemExit("Candidate server exited.")
                try:
                    if session.get(url, timeout=1).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise SystemExit("Candidate server did not respond.")
            for split in ("validation", "test"):
                result = subprocess.run([sys.executable, "evaluate_candidate.py", url, "--split", split], cwd=directory)
                if result.returncode:
                    if split == "validation":
                        print("Validation gate did not pass. Held-out test reserved.", flush=True)
                    raise SystemExit(result.returncode)
        finally:
            server.terminate()
