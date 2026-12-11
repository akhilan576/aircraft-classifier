import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from config import LABELS

euro = list(LABELS).index("EF2000")
d = np.load("v15_tta_sizes_val2.npz", allow_pickle=True)
g, y, paths = d["probs"], d["truth"], d["paths"]
s = np.load("euro_specialist_val.npz", allow_pickle=True)["specialist"]
bad = {line.strip() for line in Path("val_bad_sources.txt").read_text().splitlines() if line.strip()}
keep = np.array([str(p) not in bad for p in paths])
pred = g.argmax(1)
idx = [i for i in range(len(y)) if keep[i] and y[i] == euro and pred[i] != euro]
print("curated EF errors:", len(idx))
keys = list(LABELS)
W, H, cols = 420, 320, 3
rows = (len(idx) + cols - 1) // cols
sheet = Image.new("RGB", (W * cols, H * rows), "white")
draw = ImageDraw.Draw(sheet)
lines = []
for k, i in enumerate(idx):
    r, c = divmod(k, cols)
    with Image.open(paths[i]) as im:
        im = im.convert("RGB")
        im.thumbnail((W - 8, H - 34), Image.LANCZOS)
        sheet.paste(im, (c * W + (W - im.width) // 2, r * H + 30))
    draw.text((c * W + 3, r * H + 3),
              f"#{i} pred={keys[pred[i]]} pEF={g[i,euro]:.2f} spec={s[i]:.2f} {Path(paths[i]).name[:9]}",
              fill="red")
    lines.append(f"{i}\t{paths[i]}")
sheet.save("curated_ef_errors.jpg", quality=90)
Path("curated_ef_errors.txt").write_text("\n".join(lines), encoding="utf-8")
print("saved curated_ef_errors.jpg", sheet.size)
