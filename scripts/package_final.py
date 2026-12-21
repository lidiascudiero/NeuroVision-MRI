"""Build the Kaggle inputs from the current checkout without touching pilot artifacts."""

import shutil
import zipfile
from pathlib import Path

import nbformat

from neurovision.transfer import bundle

ROOT = Path(__file__).resolve().parents[1]


def build(out):
    out.mkdir(exist_ok=True, parents=True)
    path = bundle(out / "neurovision-final-source.zip")
    with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("__init__.py", "extract_task01.py", "final_training.py"):
            z.write(ROOT / "scripts" / name, "scripts/" + name)
    template = ROOT / "notebooks/NeuroVision_final.ipynb"
    shutil.copyfile(template, out / template.name)
    nb = nbformat.read(template, as_version=4)
    config = next(c for c in nb.cells if c.id == "settings")
    if "RESUME = False" not in config.source:
        raise ValueError("Check notebook settings before generating the resume copy")
    config.source = config.source.replace("RESUME = False", "RESUME = True")
    nb.cells[0].source = """# NeuroVision | Resume final01 on MSD Task01

Import this file into a **new private Kaggle notebook**. Enable **GPU** and **Internet**.

1. Attach the same **neurovision-final-source** package used in the first session.
2. Attach the output of the most recent successful **PAUSED** version only. It must include
   `final01-real.zip` and `final01-real.zip.sha256`. Task01 downloads automatically unless attached.
3. Choose **Save Version > Save & Run All (Commit) > Save**. No cell edits are required.

The notebook resumes after the last completed epoch. A missing or incompatible checkpoint stops the run.
The test set stays closed. For research use only."""
    nbformat.validate(nb)
    nbformat.write(nb, out / "NeuroVision_final_resume.ipynb")
    return path


if __name__ == "__main__":
    print(build(ROOT / "dist"))
