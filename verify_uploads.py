# end-to-end check: actually uploads photos to the running website and
# reads back what it answered. catches app bugs that offline eval never sees.
# (needs the app running first. hardcoded to 5077 because 5000/5050 on this
# machine belong to some other project... took me a while to notice)
import re
from pathlib import Path

import requests

from config import LABELS
from split_data import group_splits

ROOT = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
URL = "http://127.0.0.1:5077/"
STATIC = Path(__file__).parent / "static"
RANDOM = Path(__file__).parent / "random-test-images"

VAL_NAMES = list(LABELS.values())
NAME_TO_KEY = {name: key for key, name in LABELS.items()}
rows = group_splits(ROOT)[1]

cases = []
seen = set()
for path, label in rows:
    if label in seen or path.endswith(".png"):
        continue
    seen.add(label)
    cases.append(("aircraft/unseen", VAL_NAMES[label], Path(path)))
    if len(seen) == len(VAL_NAMES):
        break

for name in ("noise_0.png", "noise_1.png", "noise_2.png",
             "solid_0.png", "solid_1.png", "solid_2.png"):
    cases.append(("non-aircraft", "unrelated", RANDOM / name))

for name, expected in (("aircraft-b2.png", "B-2 Spirit"), ("aircraft-f16.png", "F-16 Fighting Falcon"),
                       ("aircraft-lineup.png", None)):
    cases.append(("aircraft/render", expected, STATIC / name))

shot = Path.home() / "Pictures/Screenshots/Screenshot 2026-08-08 142131.png"
if shot.exists():
    cases.append(("non-aircraft", "unrelated", shot))

session = requests.Session()
session.trust_env = False
results = []
for category, expected, path in cases:
    try:
        with path.open("rb") as photo:
            response = session.post(URL, files={"photo": (path.name, photo)}, timeout=180)
        prediction = re.search(r'<span id="res"[^>]*data-prediction="([^"]*)"', response.text)
        message = re.search(r'<span id="res"[^>]*>(.*?)</span>', response.text, re.S)
        prediction = prediction[1] if prediction else "?"
        message = re.sub(r"<[^>]+>", "", message[1]).strip() if message else ""
        verdict = prediction
        expected_key = NAME_TO_KEY.get(expected) if expected else None
        if category.startswith("aircraft"):
            if prediction in ("uncertain", "unrelated"):
                verdict = f"{prediction.upper()}"
            elif expected is None:
                verdict = "aircraft" if prediction not in ("unrelated", "uncertain") else prediction
            elif prediction == expected_key:
                verdict = "CORRECT"
            else:
                verdict = f"WRONG ({prediction})"
        else:
            verdict = "REJECTED" if prediction == "unrelated" else f"NOT REJECTED ({prediction})"
        results.append((category, expected, path.name, verdict, message, response.status_code))
    except Exception as exc:
        results.append((category, expected, path.name, f"ERROR {exc}", "", 0))

print(f"{'category':18} {'expected':24} {'file':32} {'verdict':26} message")
for category, expected, name, verdict, message, status in results:
    print(f"{category:18} {str(expected):24} {name:32} {verdict:26} {message[:80]}")

aircraft = [r for r in results if r[0].startswith("aircraft")]
outside = [r for r in results if r[0] == "non-aircraft"]
correct = sum(1 for r in aircraft if r[3] == "CORRECT")
print(f"\naircraft: {correct}/{len(aircraft)} correct; "
      f"{sum(1 for r in aircraft if 'uncertain' in r[3].lower() or 'unrelated' in r[3].lower())} rejected/uncertain")
print(f"non-aircraft rejected: {sum(1 for r in outside if r[3] == 'REJECTED')}/{len(outside)}")
