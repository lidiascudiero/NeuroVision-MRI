import json
import os
import shutil
import subprocess
import sys
import zipfile

import nbformat
import pytest
import torch

from neurovision.config import load_config
from neurovision.provenance import read, rows, sha
from scripts import final_training as final
from scripts.final_training import decision, previous
from scripts.package_final import build
from scripts.restore_final import verify


def test_final_policy(tmp_path):
    cfg = load_config("configs/final.yaml")
    assert cfg["patch"] == [128] * 3 and cfg["epochs"] == 100
    assert decision(4, None, cfg) == "PAUSED"
    assert decision(34, 5, cfg) == "PAUSED"
    assert decision(35, 5, cfg) == "EARLY_STOPPED"
    assert decision(35, 35, cfg) == "PAUSED"
    assert decision(100, 95, cfg) == "COMPLETED"
    with pytest.raises(RuntimeError):
        decision(5, None, cfg)
    with pytest.raises(ValueError):
        previous(tmp_path, True)
    (tmp_path / "pilot01-real.zip").touch()
    for mode in (False, True):
        with pytest.raises(ValueError):
            previous(tmp_path, mode)


def test_validation_blocks(tmp_path, monkeypatch):
    # Simulate the controller only. No MRI or training performance is measured.
    cfg = load_config("configs/final.yaml")
    monkeypatch.setattr(final, "checked", lambda run: cfg)
    monkeypatch.setattr(final, "load", lambda run, file: {"epoch": 5})
    ends = []

    def session(run, device, hours, until):
        ends.append(until)
        (run / "checkpoints/best.pt").touch()
        return [dict(epoch=until, train_s=1, val_s=1)]

    (tmp_path / "checkpoints").mkdir()
    monkeypatch.setattr(final.nv, "session", session)
    state = final.fit(tmp_path, "cuda", tmp_path)
    assert ends == [5, 10, 15, 20, 25, 30, 35]
    assert state["status"] == "EARLY_STOPPED"
    with pytest.raises(ValueError, match="finished"):
        final.fit(tmp_path, "cuda", tmp_path)


def test_restore_contract(tmp_path):
    # Only the preflight metadata. Full restore and checksum checks run in test_pipeline.
    path = tmp_path / "fixture.zip"
    for status in ("PAUSED", "COMPLETED"):
        with zipfile.ZipFile(path, "w") as z:
            files = {
                "checkpoints/best.pt": "",
                "checkpoints/last.pt": "",
                "splits.csv": final.SPLIT,
            }
            z.writestr("BUNDLE.json", json.dumps(dict(run="final01", synthetic=False, files=files)))
            z.writestr("dataset.json", json.dumps(dict(sha256=final.METADATA)))
            z.writestr("config.json", json.dumps(load_config("configs/final.yaml")))
            z.writestr("progress.json", json.dumps(dict(status=status, epoch=100, best_epoch=95)))
        path.with_suffix(".zip.sha256").write_text(sha(path))
        if status == "PAUSED":
            with pytest.raises(ValueError, match="incompleto"):
                verify(path)
        else:
            assert verify(path)["epochs"] == 100


def test_final_requires_cuda(monkeypatch):
    template = nbformat.read("notebooks/NeuroVision_final.ipynb", as_version=4)
    install = next(c.source for c in template.cells if c.id == "install")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Enable a GPU"):
        exec(install, {})


def test_final_notebooks(tmp_path):
    dist = tmp_path / "dist"
    source = build(dist)
    inputs = tmp_path / "input"
    inputs.mkdir()
    shutil.copy(source, inputs)
    for epoch, suffix in [(1, ""), (2, "_resume")]:
        nb = nbformat.read(dist / f"NeuroVision_final{suffix}.ipynb", as_version=4)
        nbformat.validate(nb)
        # All local CPU overrides live here. Neither distributed notebook has a test switch.
        cells = {c.id: c.source for c in nb.cells if c.cell_type == "code"}
        assert f"RESUME = {epoch == 2}" in cells["settings"]
        assert "HOURS = 4" in cells["settings"]
        assert "nv.hardware()" in cells["device"]
        assert "final.dataset(INPUT)" in cells["prepare"]
        for cell in nb.cells:
            assert "smoke" not in cell.source.lower() and "synthetic" not in cell.source.lower()
        del cells["install"]  # Dependencies are already installed on the CPU test host.
        work = tmp_path / f"session{epoch}"
        cells["settings"] = (
            cells["settings"]
            .replace("/kaggle/input", inputs.as_posix())
            .replace("/kaggle/working", work.as_posix())
        )
        cells["imports"] += """
from functools import partial
assert Path(final.__file__).resolve().is_relative_to(SOURCE.resolve())
nv.hardware = partial(nv.hardware, synthetic=True)
final.previous = partial(final.previous, smoke=True)
final.dataset = partial(final.dataset, smoke=True)
final.prepare = partial(final.prepare, smoke=True)
"""
        code = "\n".join(cells.values())
        env = dict(
            os.environ,
            PYTHONIOENCODING="utf8",
            TEMP=str(tmp_path),
            TMP=str(tmp_path),
            TMPDIR=str(tmp_path),
        )
        subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)
        run = work / "runs/synthetic/final-smoke"
        assert not (run / "test").exists()
        assert len(rows(run / "history.csv")) == epoch
        state = read(work / "progress.json")
        assert state["epoch"] == epoch and state["synthetic"]
        assert state["status"] == ("PAUSED" if epoch == 1 else "COMPLETED")
        with zipfile.ZipFile(work / "final-smoke-synthetic.zip") as z:
            assert {
                "progress.json",
                "checkpoints/last.pt",
                "checkpoints/best.pt",
                "policy.json",
                "history.csv",
                "curves.png",
            }.issubset(z.namelist())
        if epoch == 1:
            (inputs / source.name).unlink()
            with zipfile.ZipFile(source) as z:
                z.extractall(inputs / "source")
            output = inputs / "previous"
            for name in ("final-smoke-synthetic.zip", "final-smoke-synthetic.zip.sha256"):
                output.mkdir(exist_ok=True)
                shutil.copy(work / name, output)
            with pytest.raises(ValueError):
                previous(inputs, False, smoke=True)
        else:
            with pytest.raises(ValueError, match="finished"):
                previous(work, True, smoke=True)
            (work / "final-smoke-synthetic.zip.sha256").write_text("wrong")
            with pytest.raises(ValueError, match="checksum"):
                previous(work, True, smoke=True)
