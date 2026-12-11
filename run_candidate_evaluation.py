import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import requests

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('pid',type=int)
parser.add_argument('training_script')
parser.add_argument('model_directory')
parser.add_argument('port',type=int)
args = parser.parse_args()

directory = Path(__file__).resolve().parent
try:
    trainer = psutil.Process(args.pid)
    if any(args.training_script in arg for arg in trainer.cmdline()):
        trainer.wait()
except psutil.NoSuchProcess:
    pass
model_dir = directory / args.model_directory
if not (model_dir / "training.json").is_file():
    raise SystemExit("Candidate model export is missing.")
url = f"http://127.0.0.1:{args.port}/"
with requests.Session() as session:
    session.trust_env = False
    with subprocess.Popen(
        [sys.executable, "-m", "flask", "--app", "app", "run", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=directory, env={**os.environ, "AIRCRAFT_MODEL_DIR": str(model_dir), "TF_NUM_INTRAOP_THREADS": "4", "TF_NUM_INTEROP_THREADS": "1"},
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
