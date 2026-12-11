import argparse
import re
from collections import Counter
from pathlib import Path

import requests

from config import LABELS
from split_data import group_splits

parser = argparse.ArgumentParser()
parser.add_argument("url")
parser.add_argument("--split", choices=("validation", "test"), default="test")
args = parser.parse_args()
root = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
rows = group_splits(root)[1 if args.split == "validation" else 2]
results = Counter()
names = list(LABELS.values())
with requests.Session() as session:
    session.trust_env = False
    for completed, (filename, index) in enumerate(rows, start=1):
        path = Path(filename)
        outcome = "failed"
        try:
            with path.open("rb") as photo:
                response = session.post(args.url, files={"photo": (path.name, photo)}, timeout=30)
            result = re.search(r'id="res"[^>]*\bdata-prediction="([^"]+)"', response.text)
            if response.ok and result:
                prediction = result[1]
                if prediction in {"uncertain", "unrelated"}:
                    outcome = prediction
                else:
                    outcome = "correct" if prediction == list(LABELS)[index] else "wrong"
        except (OSError, requests.RequestException):
            pass
        results[index, outcome] += 1
        if completed % 100 == 0:
            print(f"{args.split}: {completed}/{len(rows)} uploads checked", flush=True)

print("Class                    Correct  Wrong  Uncertain  Rejected  Failed")
outcomes = "correct", "wrong", "uncertain", "unrelated", "failed"
for index, name in enumerate(names):
    print(f"{name:24}", *(f"{results[index, outcome]:8}" for outcome in outcomes))
correct = sum(results[index, "correct"] for index in range(len(names)))
print(f"Correct: {correct}/{len(rows)} ({correct / len(rows):.1%})")
raise SystemExit(0 if correct / len(rows) >= 0.90 else 1)

