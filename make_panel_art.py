from pathlib import Path

from PIL import Image

PICKS = {
    "f15": Path.home() / "Downloads/militaryaircraftdetectiondataset/crop/F15/33cbe591d55539db052d8656ba198412_0.jpg",
    "f18": Path.home() / "Downloads/militaryaircraftdetectiondataset/crop/F18/86d4f30dbcfdf9fc17a13b8c5280e558_0.jpg",
    "ef2000": Path.home() / "Downloads/militaryaircraftdetectiondataset/crop/EF2000/e51a3ff28ecc61c6c86290844605a1e6_0.jpg",
}
TARGET_W, TARGET_H = 1000, 1250  # matches the portrait ratio of aircraft-b2.png

for key, src in PICKS.items():
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        target_ratio = TARGET_W / TARGET_H
        if w / h > target_ratio:  # too wide -> crop sides
            new_w = int(h * target_ratio)
            left = (w - new_w) // 2
            box = (left, 0, left + new_w, h)
        else:  # too tall -> crop top/bottom, keep centre
            new_h = int(w / target_ratio)
            top = (h - new_h) // 2
            box = (0, top, w, top + new_h)
        out = im.crop(box).resize((TARGET_W, TARGET_H), Image.LANCZOS)
        dest = Path("static") / f"aircraft-{key}.png"
        out.save(dest, optimize=True)
        print(dest, out.size, round(dest.stat().st_size / 1024), "KB from", src.name)
