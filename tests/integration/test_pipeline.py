import shutil
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from neurovision.analysis import atlas, radiomics
from neurovision.analysis.report import qc, summarize
from neurovision.config import cases, checked
from neurovision.data.audit import prepare
from neurovision.data.synthetic import phantom
from neurovision.engine.checkpoints import load
from neurovision.engine.infer import infer
from neurovision.engine.train import train
from neurovision.evaluation.evaluate import evaluate, freeze
from neurovision.provenance import read, rows, table
from neurovision.transfer import export_run, restore
from neurovision.viewer.api import app_for
from neurovision.viewer.export import export


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("NV_RUNS", str(tmp_path / "runs"))
    root = phantom(tmp_path / "source")
    cfg = Path("configs/smoke.yaml")
    return root, cfg, prepare(cfg, root, "demo")


def test_portable_resume(setup, tmp_path, monkeypatch):
    root, cfg, run = setup
    train(run, device="cpu", until=1)
    archive = export_run(run, tmp_path)
    with zipfile.ZipFile(archive) as z:
        assert "dataset.local.json" not in z.namelist()
        assert not any(n.endswith(".nii.gz") for n in z.namelist())
    moved = tmp_path / "local"
    shutil.copytree(root, moved)
    monkeypatch.setenv("NV_RUNS", str(tmp_path / "workstation"))
    local = restore(archive, moved)
    with pytest.raises(FileExistsError):
        restore(archive, moved)
    train(local, device="cpu", resume=True)
    continuous = prepare(cfg, moved, "continuous")
    train(continuous, device="cpu")
    a, b = [load(p, "last.pt") for p in (local, continuous)]
    assert a["epoch"] == 2
    assert all(torch.equal(t, b["model"][k]) for k, t in a["model"].items())
    assert a["scheduler"] == b["scheduler"]
    assert qc(local).exists()
    assert (infer(local, cases(local, "val")[0]["case_id"], "cpu") / "prediction.json").exists()
    external = moved / cases(local, "train")[0]["image_path"]
    assert (infer(local, None, "cpu", external) / "prob.nii.gz").exists()
    with pytest.raises(ValueError, match="Test requires"):
        infer(local, None, "cpu", moved / cases(local, "test")[0]["image_path"])
    with (local / "splits.csv").open("a") as out:
        out.write("changed")
    with pytest.raises(ValueError, match="split changed"):
        train(local, device="cpu", resume=True)


def test_outputs_and_freeze(setup, tmp_path):
    root, _, run = setup
    train(run, device="cpu")
    with pytest.raises(ValueError, match="freeze"):
        evaluate(run, "test", "cpu")
    val = evaluate(run, "val", "cpu")
    assert len(rows(val / "metrics.csv")) == 6
    freeze(run)
    evaluate(run, "test", "cpu")
    with pytest.raises(ValueError, match="already"):
        evaluate(run, "test", "cpu")
    with pytest.raises(ValueError, match="locked"):
        train(run, resume=True)
    atlas.analyze(run, "val", tmp_path)
    if __import__("importlib").util.find_spec("radiomics"):
        radiomics.analyze(run, "val")
        assert any(
            r["feature"] == "MeshVolume" and r["value"] for r in rows(val / "features_long.csv")
        )
    assert "SYNTHETIC" in summarize(run, "val").read_text(encoding="utf-8")
    dest = export(run, "val")
    with TestClient(app_for(dest)) as api:
        import mimetypes

        assert mimetypes.guess_type("module.js")[0] == "text/javascript"
        case = api.get("/api/cases").json()["cases"][0]
        prefix = "/api/assets/" + case["id"] + "/"
        assert api.get(prefix + "WT_Reference.ply").content.startswith(b"ply")
        assert api.get(prefix + "config.json").status_code == 404
        assert api.post("/api/cases").status_code == 405
    row = cases(run, "val")[0]
    prob = nib.load(val / row["case_id"] / "prob.nii.gz")
    img = nib.load(root / row["image_path"])
    assert np.allclose(img.affine, prob.affine) and prob.shape[-1] == 3


def test_qc_and_patient_mapping(setup):
    root, cfg, run = setup
    assert checked(run)["synthetic"]
    assert not read(export(run, "val") / "index.json")["cases"][0]["prediction"]
    with pytest.raises(ValueError, match="separate"):
        prepare("configs/full.yaml", root, "wrong")
    table(
        root / "patients.csv",
        [dict(case_id=f"SYN_{i:03}", patient_id=f"P{i // 2}") for i in range(12)],
    )
    grouped = prepare(cfg, root, "paired")
    assert read(grouped / "dataset.json")["subjects"] == 6
    for pid in range(6):
        assert (
            len({r["split"] for r in rows(grouped / "splits.csv") if r["patient_id"] == f"P{pid}"})
            == 1
        )
    shutil.copyfile(root / "imagesTr/SYN_000.nii.gz", root / "imagesTr/SYN_001.nii.gz")
    with pytest.raises(ValueError, match="Resolve"):
        prepare(cfg, root, "bad")
    assert rows(run.parent / "bad/audit.csv")[1]["qc_status"] == "error"
