import csv
from pathlib import Path

rows = [r for r in csv.DictReader(open("v15_feature_check.csv")) if r["split"] == "train"]
sus = sorted((r for r in rows if float(r["margin"]) > 0.05), key=lambda r: -float(r["margin"]))
print("train suspects margin>0.05:", len(sus))
for r in sus:
    print(f"{r['margin']:>6} true={r['true']:<22} nearest={r['nearest']:<22} {Path(r['path']).name}")
Path("train_suspects.txt").write_text("\n".join(r["path"] for r in sus), encoding="utf-8")
print("wrote train_suspects.txt")
