"""One assignment per subject, made before sampling any patch."""

import hashlib

import numpy as np

from ..provenance import rows, sha

REFERENCE_SHA = "be55de5057ba4f20fe766c734bccd1706e04879d72cb2398aec6a424dd6d3057"


def matches_reference(split):
    """Reconstruct upstream CSV bytes from the local assignments without a network call."""
    data = ["patient,split"]
    for row in sorted(split, key=lambda r: r["patient_id"]):
        subset = "tune" if row["split"] == "val" else row["split"]
        data.append(f"{row['patient_id']},{subset}")
    return hashlib.sha256(("\n".join(data) + "\n").encode()).hexdigest() == REFERENCE_SHA


def split_cases(manifest, seed=0, published=None):
    ids = sorted({r["patient_id"] for r in manifest})
    if len(ids) < 4:
        raise ValueError("At least four independent groups are required")
    if len({r["case_id"] for r in manifest}) != len(manifest):
        raise ValueError("Duplicate case")
    if len({r["checksum"] for r in manifest}) != len(manifest):
        raise ValueError("Duplicate image")
    if published:
        if sha(published) != REFERENCE_SHA:
            raise ValueError("Unverified published split")
        assignments = {
            r["patient"]: ("val" if r["split"] == "tune" else r["split"]) for r in rows(published)
        }
        if set(assignments) != set(ids) or len(ids) != 484:
            raise ValueError("Published IDs do not match patients")
        if [list(assignments.values()).count(s) for s in ["train", "val", "test"]] != [339, 73, 72]:
            raise ValueError("Unexpected published counts")
    else:
        n = len(ids)
        first = min(round(n * 0.7), n - 2)
        second = min(first + max(1, round(n * 0.15)), n - 1)
        assignments = {
            pid: "train" if i < first else "val" if i < second else "test"
            for i, pid in enumerate(np.random.default_rng(seed).permutation(ids))
        }
    return [
        dict(case_id=r["case_id"], patient_id=r["patient_id"], split=assignments[r["patient_id"]])
        for r in manifest
    ]
