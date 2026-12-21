"""Supplementary image-only comparison of FLAIR foreground on the native grid."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.sparse.csgraph import connected_components

from neurovision.config import checked, dataset_path
from neurovision.provenance import rows, table


def screen(run):
    checked(run)
    folder = run / "overlap_audit"
    root = dataset_path(run)
    records = rows(run / "manifest.csv")
    ids = [r["case_id"] for r in records]
    split = {r["case_id"]: r["split"] for r in rows(run / "splits.csv")}

    def load(row):
        support = np.asanyarray(nib.load(root / row["image_path"]).dataobj[..., 0]) != 0
        return np.packbits(support), support[::5, ::5, ::5].astype("float32").ravel()

    with ThreadPoolExecutor(max_workers=2) as pool:
        full, sparse = zip(*pool.map(load, records), strict=True)
    s = np.stack(sparse)
    n = s.sum(axis=1)
    score = 2 * (s @ s.T) / (n[:, None] + n[None, :])
    levels = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
    linked = np.eye(len(ids), dtype=bool)
    for row in rows(folder / "pairs.csv"):
        if row["flag"] != "screen_only":
            i, j = ids.index(row["case_1"]), ids.index(row["case_2"])
            linked[i, j] = linked[j, i] = True
    results = []
    for i, j in zip(*np.nonzero(np.triu(score >= 0.985, 1)), strict=True):
        diff = int(levels[full[i] ^ full[j]].sum())
        size = int(levels[full[i]].sum() + levels[full[j]].sum())
        dice = 1 - diff / size
        results.append(
            dict(
                case_1=ids[i],
                case_2=ids[j],
                split_1=split[ids[i]],
                split_2=split[ids[j]],
                support_dice=dice,
                different_voxels=diff,
                prior_direct_link=linked[i, j],
                support_flag=dice >= 0.995,
            )
        )
        if dice >= 0.995:
            linked[i, j] = linked[j, i] = True
    table(folder / "support_screen.csv", results)
    groups, labels = connected_components(linked, directed=False)
    membership = []
    for k in range(groups):
        group = sorted(ids[i] for i in np.flatnonzero(labels == k))
        parts = sorted(set(split[key] for key in group))
        for key in group:
            membership.append(
                dict(
                    case_id=key,
                    split=split[key],
                    image_group=group[0],
                    parts="+".join(parts),
                    exploratory_keep=parts == ["test"] and key == group[0],
                )
            )
    table(folder / "supplementary_groups.csv", membership)
    print(
        groups,
        "groups",
        Counter((v["parts"], v["exploratory_keep"]) for v in membership if v["split"] == "test"),
    )
    print(
        "Additional links",
        Counter(
            tuple(sorted((r["split_1"], r["split_2"])))
            for r in results
            if r["support_flag"] and not r["prior_direct_link"]
        ),
    )
    print("Exact support", sum(r["different_voxels"] == 0 for r in results))


if __name__ == "__main__":
    screen(Path("runs/real/final01"))
