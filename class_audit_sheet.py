"""Contact sheets for auditing every validation image of one class, annotated with model output."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from config import LABELS
from split_data import group_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("class_key")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--prefix", type=Path, default=Path("audit"))
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--rows", type=int, default=6)
    args = parser.parse_args()

    probs = np.load(args.model_dir / "val_probs.npy")
    labels = np.load(args.model_dir / "val_labels.npy")
    rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[
        1 if args.split == "validation" else 2]
    keys = list(LABELS)
    assert len(rows) == len(labels), (len(rows), len(labels))
    wanted = keys.index(args.class_key)
    selected = [(i, path) for i, (path, label) in enumerate(rows) if label == wanted]
    print(f"{args.class_key}: {len(selected)} images")

    cell_w, cell_h = 340, 250
    per_sheet = args.cols * args.rows
    for sheet_index, start in enumerate(range(0, len(selected), per_sheet)):
        chunk = selected[start:start + per_sheet]
        sheet = Image.new("RGB", (cell_w * args.cols, cell_h * args.rows), "white")
        draw = ImageDraw.Draw(sheet)
        lines = []
        for offset, (row_index, path) in enumerate(chunk):
            index = start + offset
            r, c = divmod(offset, args.cols)
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((cell_w - 8, cell_h - 30), Image.LANCZOS)
                sheet.paste(image, (c * cell_w + (cell_w - image.width) // 2, r * cell_h + 28))
            pred = int(np.argmax(probs[row_index]))
            conf = float(probs[row_index][pred])
            draw.text((c * cell_w + 3, r * cell_h + 3),
                      f"#{index} {keys[pred]} {conf:.2f}", fill="red")
            lines.append(f"{index}\t{path}")
        out = Path(f"{args.prefix}_{sheet_index}.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=90)
        txt = out.with_suffix(".txt")
        txt.write_text("\n".join(lines), encoding="utf-8")
        print(f"{out} {sheet.size} {len(chunk)} images -> {txt}")


if __name__ == "__main__":
    main()
