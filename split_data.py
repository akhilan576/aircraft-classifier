import re

from sklearn.model_selection import StratifiedGroupKFold

from config import ALL_LABELS, LABELS

# crop filenames look like <32-char hash>_<n>.jpg -- hash = original photo id,
# the _<n> is which crop of that photo. we split by hash, NOT by crop (see below).
CROP_NAME = re.compile(r"([a-f0-9]{32})_\d+", re.IGNORECASE)

# NOTE: this split is the whole ballgame for honest scores. if crops of the
# same photo land in both train and test, the model memorises that photo and
# accuracy looks amazing while meaning nothing. hence group = source photo.
def group_splits(root):
    paths, labels, groups = [], [], []
    for index, label in enumerate(ALL_LABELS):
        for path in sorted((root / label).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            match = CROP_NAME.fullmatch(path.stem)
            if not match:
                raise ValueError(f"Missing source photo identifier: {path}")
            paths.append(str(path))
            labels.append(index)
            groups.append(match[1].lower())

    # fold 0 = validation, fold 1 = test, everything else trains.
    # test stays untouched during model selection, learned that the hard way.
    folds = list(StratifiedGroupKFold(10, shuffle=True, random_state=42).split(paths, labels, groups))
    validation = set(folds[0][1])
    test = set(folds[1][1])
    training = set(range(len(paths))) - validation - test
    partitions = (training, validation, test)
    group_sets = [{groups[i] for i in split} for split in partitions]
    assert sum(map(len, group_sets)) == len(set(groups))
    remap = {list(ALL_LABELS).index(key): index for index, key in enumerate(LABELS)}
    splits = [[(paths[i], remap[labels[i]]) for i in sorted(split) if labels[i] in remap]
              for split in partitions]
    for split in splits:
        assert len({index for _, index in split}) == len(LABELS)
    return splits
