import asyncio

import nibabel as nib
import numpy as np
import pytest

from neurovision.provenance import table, write
from scripts import open_real_viewer as viewer


@pytest.mark.parametrize("name,content_type", [
    ("viewer.js", "text/javascript; charset=utf-8"),
    ("viewer.mjs", "text/javascript; charset=utf-8"),
    ("viewer.css", "text/css; charset=utf-8"),
])
def test_local_viewer_asset_content_type(tmp_path, name, content_type):
    (tmp_path / name).write_text("fixture", encoding="utf-8")
    files = viewer.LocalViewerFiles(directory=tmp_path)
    response = asyncio.run(files.get_response(name, {"type": "http", "method": "GET", "headers": []}))
    assert response.headers["content-type"] == content_type
    assert response.headers["cache-control"] == "no-store"


def test_catalog_uses_saved_metrics_without_exporting(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    affine = np.eye(4)
    image = nib.Nifti1Image(np.zeros((8, 8, 8, 4), dtype=np.float32), affine)
    label = np.zeros((8, 8, 8), dtype=np.uint8)
    label[2:4, 3:5, 4:6] = 1
    nib.save(image, dataset / "image.nii.gz")
    nib.save(nib.Nifti1Image(label, affine), dataset / "label.nii.gz")
    run = tmp_path / "run"
    table(run / "test/metrics.csv", [
        dict(case_id="case1", region=region, tp="2", fp="1", fn="0")
        for region in ("WT", "TC", "ET")
    ])
    monkeypatch.setattr(viewer, "dataset_path", lambda _: dataset)
    monkeypatch.setattr(viewer, "cohort", lambda *_: [
        dict(case_id="case1", image_path="image.nii.gz", label_path="label.nii.gz")
    ])
    folder = run / "test/viewer"
    index = viewer.catalog(run, "test", folder, None)
    case = index["cases"][0]
    assert case["center"] == [2.5, 3.5, 4.5]
    assert "WT_Reference.ply" in case["assets"]
    assert "WT_FP.ply" in case["assets"]
    assert "WT_FN.ply" not in case["assets"]
    assert "WT_FN.nii.gz" in case["assets"]
    assert not folder.exists()


def test_cached_entry_requires_existing_assets(tmp_path):
    run = tmp_path / "run"
    folder = run / "test/viewer"
    index = dict(run="run", split="test", cases=[
        dict(id="case1", assets=["FLAIR.nii.gz"])
    ])
    write(folder / "index.json", index)
    saved = viewer.saved_index(folder, run, "test")
    assert viewer.cached_entry(folder, saved, "case1") is None
    (folder / "case1").mkdir()
    (folder / "case1/FLAIR.nii.gz").write_bytes(b"fixture")
    assert viewer.cached_entry(folder, saved, "case1")["id"] == "case1"
    assert viewer.saved_index(folder, run, "val") is None
