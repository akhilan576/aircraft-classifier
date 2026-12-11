"""Map audited error-sheet indices back to original image paths."""
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index_file", type=Path, help="make_error_sheet.py .txt output")
    parser.add_argument("feature_csv", type=Path, nargs="?", default=None,
                        help="unused; kept for compatibility")
    parser.add_argument("split", choices=("train", "val", "test"))
    parser.add_argument("--indices", required=True, help="comma-separated sheet indices")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    wanted = {int(x) for x in args.indices.split(",") if x.strip()}
    entries = {}
    for line in args.index_file.read_text(encoding="utf-8").splitlines():
        index, name = line.split("\t", 1)
        entries[int(index)] = name

    stems = {}
    for name in (entries[i] for i in wanted):
        stems[name.rsplit(".", 1)[0].split("__")[-1]] = name

    from split_data import group_splits
    root = Path.home() / "Downloads/militaryaircraftdetectiondataset/crop"
    split_index = {"train": 0, "val": 1, "test": 2}[args.split]
    rows = group_splits(root)[split_index]
    path_by_stem = {Path(path).stem: path for path, _ in rows}

    found, missing = [], []
    for stem, name in stems.items():
        if stem in path_by_stem:
            found.append(path_by_stem[stem])
        else:
            missing.append(name)
    args.out.write_text("\n".join(found), encoding="utf-8")
    print(f"wrote {len(found)} paths to {args.out}; missing {len(missing)}")


if __name__ == "__main__":
    main()
