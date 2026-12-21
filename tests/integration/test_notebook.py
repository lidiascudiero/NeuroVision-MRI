"""Exercise the actual Kaggle cells twice, each time in a fresh Python process."""

import os
import subprocess
import sys
from pathlib import Path

import nbformat

from neurovision.provenance import rows
from neurovision.transfer import bundle


def test_notebook(tmp_path):
    for path in Path("notebooks").glob("*.ipynb"):
        nbformat.validate(nbformat.read(path, as_version=4))
    package = bundle(tmp_path / "input/neurovision-source.zip")
    nb = nbformat.read("notebooks/03_kaggle_training.ipynb", as_version=4)
    cells = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    env = {**os.environ, "NV_NOTEBOOK_SMOKE": "1", "NV_INPUT": str(package.parent)}
    for epoch in (1, 2):
        work = tmp_path / str(epoch)
        env["NV_WORK"] = str(work)
        subprocess.run([sys.executable, "-c", cells], cwd=tmp_path, env=env, check=True)
        run = work / "runs/synthetic/synthetic-notebook"
        assert len(rows(run / "history.csv")) == epoch
        assert not (run / "test").exists()
        env["NV_PREVIOUS"] = str(work / "synthetic-notebook-synthetic.zip")
        assert Path(env["NV_PREVIOUS"]).exists()
