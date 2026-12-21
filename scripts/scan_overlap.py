"""Detect similar scans on a common grid without reading labels or outcomes."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.sparse.csgraph import connected_components

from neurovision.config import checked, dataset_path
from neurovision.provenance import rows, table

MOD = ["FLAIR", "T1", "T1gd", "T2"]


def normalized(x):
    x = x.ravel().astype("float32", copy=True)
    mask = x != 0
    values = x[mask]
    x[mask] = values - values.mean(dtype=np.float64)
    norm = np.sqrt(np.sum(np.square(x), dtype="float64"))
    if not norm > 0:
        raise ValueError("Constant or empty sequence")
    return x / norm


def audit(run, out):
    checked(run)
    out.mkdir(exist_ok=True)
    if (out / "membership.csv").exists():
        raise FileExistsError("Use a new folder for another audit")
    root = dataset_path(run)
    records = rows(run / "manifest.csv")
    ids = [row["case_id"] for row in records]
    splits = {row["case_id"]: row["split"] for row in rows(run / "splits.csv")}

    def volume(i):
        image = nib.load(root / records[i]["image_path"])
        if image.shape != (240, 240, 155, 4) or nib.aff2axcodes(image.affine) != ("R", "A", "S"):
            raise ValueError(ids[i])
        return np.asanyarray(image.dataobj)

    def sample(i):
        sample = volume(i)[29:215:5, 21:220:5, 9:150:5].copy()
        return np.stack([normalized(a) for a in sample.T])

    with ThreadPoolExecutor(max_workers=4) as pool:
        items = []
        for i, item in enumerate(pool.map(sample, range(len(ids)))):
            items.append(item)
            if (i + 1) % 100 == 0:
                print("Sampled", i + 1, flush=True)
    x = np.stack(items)
    del items
    scores = np.stack([a @ a.T for a in x.transpose(1, 0, 2)])
    del x
    eligible = np.triu(np.max(scores, axis=0) >= 0.90, 1)
    pairs = list(zip(*np.nonzero(eligible), strict=True))
    print("Pairs for full-volume check", len(pairs), flush=True)

    def compare(pair):
        i, j = pair
        a, b = volume(i), volume(j)
        corr = np.array(
            [
                np.sum(normalized(u) * normalized(v), dtype="float64")
                for u, v in zip(a.T, b.T, strict=True)
            ]
        )
        # Flag extremely similar sequences, retain distinct labels for weaker evidence.
        near = (corr >= 0.995).sum()
        strong = (corr >= 0.90).sum()
        flag = (
            "near_duplicate"
            if near >= 3
            else ("possible_repeat" if near >= 1 or strong >= 2 else "screen_only")
        )
        return dict(
            case_1=ids[i],
            case_2=ids[j],
            split_1=splits[ids[i]],
            split_2=splits[ids[j]],
            flag=flag,
            **{key: round(float(c), 8) for key, c in zip(MOD, corr, strict=True)},
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        confirmed = []
        for i, pair in enumerate(pool.map(compare, pairs)):
            confirmed.append(pair)
            if (i + 1) % 40 == 0:
                print("Compared", i + 1, flush=True)
    table(out / "pairs.csv", confirmed)
    print(Counter((p["flag"], *sorted([p["split_1"], p["split_2"]])) for p in confirmed))
    linked = np.eye(len(ids), dtype=bool)
    membership = [dict(case_id=key, split=splits[key]) for key in ids]
    for name in ("near_duplicate", "possible_repeat"):
        for (i, j), p in zip(pairs, confirmed, strict=True):
            if p["flag"] == name:
                linked[i, j] = linked[j, i] = True
        groups, labels = connected_components(linked, directed=False)
        for label in range(groups):
            group = np.where(labels == label)[0]
            key = min(ids[k] for k in group)
            parts = {splits[ids[k]] for k in group}
            for k in group:
                membership[k][name + "_group"] = key
                membership[k][name + "_parts"] = "+".join(sorted(parts))
                membership[k][name + "_keep"] = bool(parts == {"test"} and ids[k] == key)
        print(
            name,
            groups,
            "groups",
            Counter(
                (v[name + "_parts"], v[name + "_keep"]) for v in membership if v["split"] == "test"
            ),
        )
    table(out / "membership.csv", membership)


if __name__ == "__main__":
    r = Path("runs/real/final01")
    audit(r, r / "overlap_audit")
