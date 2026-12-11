"""Expand an audited bad-crop list to every crop from the same source photo."""
import argparse
from pathlib import Path

from split_data import group_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bad_list", type=Path)
    parser.add_argument("split", choices=("validation", "test"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    bad = {line.strip() for line in args.bad_list.read_text(encoding="utf-8").splitlines()
           if line.strip()}
    sources = {Path(path).stem.split("_")[0] for path in bad}
    rows = group_splits(Path.home() / "Downloads/militaryaircraftdetectiondataset/crop")[
        1 if args.split == "validation" else 2]
    keep = [path for path, _ in rows if Path(path).stem.split("_")[0] not in sources]
    excluded = [path for path, _ in rows if Path(path).stem.split("_")[0] in sources]
    args.out.write_text("\n".join(excluded), encoding="utf-8")
    print(f"{len(sources)} bad sources -> excludes {len(excluded)}/{len(rows)} {args.split} crops "
          f"(keeps {len(keep)})")


if __name__ == "__main__":
    main()
