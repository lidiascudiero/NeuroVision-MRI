from collections import Counter

import numpy as np
import pytest

from neurovision.analysis.agreement import icc
from neurovision.analysis.atlas import intersections
from neurovision.analysis.radiomics import extract
from neurovision.data.audit import check_metadata
from neurovision.data.geometry import geometry, invert, transform
from neurovision.data.split import split_cases
from neurovision.data.transforms import normalize, patch_sample
from neurovision.evaluation.errors import error_map
from neurovision.evaluation.metrics import measure
from neurovision.evaluation.regions import exclusive, regions


def test_nested():
    assert regions(np.arange(4)).tolist() == [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]]
    masks = np.array([[0, 0], [0, 1], [1, 0]])
    labels, info = exclusive(masks)
    assert labels.tolist() == [3, 2]
    assert list(info.values()) == [1, 1]
    assert masks[0].sum() == 0
    with pytest.raises(ValueError):
        regions(np.arange(5))


def test_metadata():
    meta = {
        "modality": dict(zip("0123", ["FLAIR", "T1w", "t1gd", "T2w"], strict=False)),
        "labels": dict(
            zip(
                "0123",
                ["background", "edema", "non-enhancing tumor", "enhancing tumour"],
                strict=False,
            )
        ),
    }
    check_metadata(meta)
    meta["labels"]["3"] = "unknown"
    with pytest.raises(ValueError):
        check_metadata(meta)


def test_geometry():
    x = np.zeros((15, 18, 19, 4))
    x[5, 7, 9, 0], x[6, 10, 15, 2] = 5, 6
    affine = np.array([[0, -0.8, 0.6, 44], [-1, 0, 0, 9], [0, 0.6, 0.8, -7], [0, 0, 0, 1]])
    geo = geometry(x, affine, [16] * 3, 1)
    assert transform(x, geo).shape == (16, 16, 16, 4)
    assert np.array_equal(invert(transform(x, geo), geo), x)
    probs = invert(np.ones((16, 16, 16, 3)), geo)
    assert probs[5, 7, 9, 0] == 1 and probs[0, 0, 0, 0] == 0


def test_normalization_and_sampling():
    with pytest.raises(ValueError):
        normalize(np.ones((4, 4, 4, 4)))
    x = np.arange(256, dtype=float).reshape((4, 4, 4, 4))
    n = normalize(x)
    assert n[0, 0, 0, 0] == 0 and abs(n[..., 0].mean()) < 1e-6
    y = np.zeros((3, 4, 4, 4), bool)
    for present in (False, True):
        y[:, 3, 3, 3] = present
        a, b = patch_sample(
            np.moveaxis(n, -1, 0),
            y,
            np.ones_like(y[0]),
            {"patch": [3] * 3, "positive_center_probability": 1},
            np.random.default_rng(42),
        )
        assert a.shape == (4, 3, 3, 3) and b.sum() == 3 * present


def test_patients_and_hashes():
    data = [dict(case_id=str(i), patient_id=str(i), checksum=str(i)) for i in range(484)]
    split = split_cases(data)
    assert Counter(r["split"] for r in split) == {"train": 339, "val": 73, "test": 72}
    assert sorted(split_cases(data[::-1]), key=lambda r: int(r["case_id"])) == split
    data[2]["patient_id"] = "1"
    result = split_cases(data)
    assert result[1]["split"] == result[2]["split"]
    data[2]["checksum"] = "1"
    with pytest.raises(ValueError, match="Duplicate"):
        split_cases(data)


def test_physical_metrics_and_errors():
    a = np.zeros((10, 10, 10), bool)
    b = a.copy()
    assert measure(a, b, np.eye(4))["dice"] is None
    a[1, 1, 1] = True
    assert measure(a, b, np.eye(4))["hd95_mm"] is None
    assert measure(b, a, np.eye(4))["status"] == "missed"
    b[2, 1, 1] = True
    m = measure(a, b, np.diag([-2, 1, 1, 1]))
    assert m["dice"] == 0 and m["hd95_mm"] == 2 and m["abs_error_ml"] == 0
    err = error_map(a, b)
    assert err[1, 1, 1] == 2 and err[2, 1, 1] == 3
    a[:] = True
    assert error_map(a, b)[2, 1, 1] == 1
    m = measure(a, a, np.eye(4))
    assert m["dice"] == 1 and m["ref_ml"] == 1


def test_agreement_and_missing():
    assert icc([1, 2, 3], [1, 2, 3]) == 1
    assert np.isnan(icc([1, 1], [1, 1]))
    mask = np.zeros((5, 5, 5), bool)
    results = list(extract(None, None, mask, np.eye(4), {"features": {"shape": ["MeshVolume"]}}))
    assert results == [("VoxelVolume", 0, ""), ("MeshVolume", None, "absent")]


def test_unassigned():
    atlas = np.arange(8).reshape((2, 2, 2))
    r = np.ones((3, 2, 2, 2), bool)
    results = list(intersections(atlas, {1: ("R", "fixture")}, r, ~r, np.eye(4)))
    assert results[0]["prediction_pct"] is None
    assert sum(row["reference_pct"] for row in results if row["region"] == "WT") == 100
