"""Build a contact sheet from per_class_95.py --save-errors output."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("errors", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=Path("error_sheet.jpg"))
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--filter", default=None, help="only files whose name starts with this prefix")
    args = parser.parse_args()

    files = sorted(p for p in args.errors.iterdir() if p.is_file())
    if args.filter:
        files = [p for p in files if p.name.startswith(args.filter)]
    if not files:
        raise SystemExit(f"no images in {args.errors}")
    cell_w, cell_h = 220, 140
    rows = (len(files) + args.cols - 1) // args.cols
    sheet = Image.new("RGB", (cell_w * args.cols, cell_h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(files):
        row, col = divmod(index, args.cols)
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((cell_w - 6, cell_h - 26))
            sheet.paste(image, (col * cell_w + (cell_w - image.width) // 2, row * cell_h + 22))
        parts = path.stem.split("__")
        label = f"{parts[0]}>{parts[2]} {float(parts[1]):.2f}" if len(parts) >= 3 else path.stem[:28]
        draw.text((col * cell_w + 3, row * cell_h + 3), f"#{index} {label}", fill="red")
    sheet.save(args.output, quality=88)
    index_file = args.output.with_suffix(".txt")
    index_file.write_text("\n".join(f"{i}\t{p.name}" for i, p in enumerate(files)), encoding="utf-8")
    print(f"{len(files)} errors -> {args.output} {sheet.size}; index -> {index_file}")


if __name__ == "__main__":
    main()
