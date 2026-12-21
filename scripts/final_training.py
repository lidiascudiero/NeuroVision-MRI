"""Final experiment orchestration. Keep the pilot's hashed neurovision package intact."""

import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from neurovision import kaggle as nv
from neurovision.config import checked, load_config
from neurovision.engine.checkpoints import load
from neurovision.provenance import read, sha, write
from scripts.extract_task01 import extract

WORKFLOW_VERSION = 2
URL = "https://msd-for-monai.s3.us-west-2.amazonaws.com/Task01_BrainTumour.tar"
MD5 = "240a19d752f0d9e9101544901065d872"
# Measured on the user's completed pilot. The 128^3 geometry will differ.
SPLIT = "6962122c39cc6f72ab3e2c78e7607a5ec775c3ba65275287cdb33beac12fb590"
METADATA = "77f38db2fcf1a39ad4923f482f30c948cc7349fa7823cd307ceb3145adb81412"
ROOT = Path(__file__).resolve().parents[1]


def previous(inputs, resume, smoke=False):
    """A missing or ambiguous previous output must never silently start a new run."""
    name = "final-smoke" if smoke else "final01"
    suffix = "synthetic" if smoke else "real"
    files = [p for p in inputs.rglob(f"*-{suffix}.zip") if p.is_file()]
    if not resume:
        if files or any(inputs.rglob("last.pt")):
            raise ValueError(
                "Detach previous outputs to start from scratch, or use the resume notebook."
            )
        return None
    expected = f"{name}-{suffix}.zip"
    if len(files) != 1 or files[0].name != expected:
        raise ValueError(
            f"Attach only the latest output containing {expected} and its .sha256 file."
        )
    archive = files[0]
    checksum = archive.with_suffix(".zip.sha256")
    if not checksum.is_file() or checksum.read_text().split()[:1] != [sha(archive)]:
        raise ValueError("Missing or invalid .zip.sha256 checksum.")
    with zipfile.ZipFile(archive) as z:
        bundle = json.loads(z.read("BUNDLE.json"))
        state = json.loads(z.read("progress.json"))
        if bundle["run"] != name or bundle["synthetic"] != smoke:
            raise ValueError("Incompatible run.")
        if state["status"] != "PAUSED" or "freeze.json" in z.namelist():
            raise ValueError("Training has finished. Continue with local evaluation.")
        required = {"checkpoints/last.pt", "history.csv", "progress.json"}
        if state["best_epoch"] is not None:
            required.add("checkpoints/best.pt")
        if not required.issubset(bundle["files"]) or not required.issubset(z.namelist()):
            raise ValueError("Incomplete checkpoint.")
    return archive


def download_task01(base):
    """Use the same archive locally and on Kaggle. Keep the original NIfTI bytes."""
    from monai.apps.utils import download_url

    base.mkdir(parents=True, exist_ok=True)
    target = base / "Task01_BrainTumour"
    if target.exists():
        return target
    tar = base / "Task01_BrainTumour.tar"
    if shutil.disk_usage(base).free < (8 if tar.exists() else 16) * 10**9:
        raise OSError("Insufficient disk space for MSD Task01.")
    print("Downloading and verifying MSD Task01 (7.6 GB)", URL, flush=True)
    download_url(URL, tar, hash_val=MD5, hash_type="md5", progress=False)
    print("Extracting labelled image-mask pairs", flush=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        extract(tar, Path(tmp) / target.name).rename(target)
    return target


def dataset(inputs, smoke=False):
    if smoke:
        from neurovision.data.synthetic import phantom

        return phantom(Path(tempfile.mkdtemp()) / "fixture")
    roots = [
        p.parent
        for p in inputs.rglob("dataset.json")
        if all((p.parent / sub).is_dir() for sub in ("imagesTr", "labelsTr"))
    ]
    if len(roots) > 1:
        raise ValueError("Attach only one extracted copy of Task01.")
    root = roots[0] if roots else download_task01(Path(tempfile.gettempdir()) / "nv-msd")
    if sha(root / "dataset.json") != METADATA:
        raise ValueError("Task01 metadata differs from the pilot.")
    print(root, "Labelled cases", len(read(root / "dataset.json")["training"]), flush=True)
    return root


def prepare(work, data, archive, smoke=False):
    config = ROOT / "configs" / ("smoke.yaml" if smoke else "final.yaml")
    name = "final-smoke" if smoke else "final01"
    run = nv.start(config, data, name, work, archive)
    cfg = checked(run)
    if cfg != load_config(config):
        raise ValueError("Configuration differs from the original session.")
    info = read(run / "dataset.json")
    if not smoke and (
        info["counts"] != {"train": 339, "val": 73, "test": 72}
        or sha(run / "splits.csv") != SPLIT
        or info["sha256"] != METADATA
    ):
        raise ValueError("Dataset or split differs from the pilot.")
    policy = {
        "scripts": {
            p: sha(ROOT / "scripts" / p) for p in ("final_training.py", "extract_task01.py")
        },
        "source": URL if not smoke else "SYNTHETIC",
        "synthetic": smoke,
    }
    if archive:
        if read(run / "policy.json") != policy:
            raise ValueError("Use the original source package from the first session.")
        state = read(run / "progress.json")
        ck = load(run, "last.pt")
        if state["status"] != "PAUSED" or ck["epoch"] != state["epoch"]:
            raise ValueError("Checkpoint and session state do not match.")
        print("Resuming at epoch", ck["epoch"] + 1, flush=True)
    else:
        write(run / "policy.json", policy)
    nv.preview(run)
    return run


def decision(epoch, best_epoch, cfg):
    every = cfg["validate_every"]
    if epoch >= every and best_epoch is None:
        raise RuntimeError("Validation did not produce a valid checkpoint.")
    if epoch >= cfg["epochs"]:
        return "COMPLETED"
    patience = cfg.get("patience_validations")
    if patience and best_epoch is not None and epoch - best_epoch >= patience * every:
        return "EARLY_STOPPED"
    return "PAUSED"


def fit(run, device, work, hours=4):
    """Delegate each block through the next validation to the existing resumable trainer."""
    cfg = checked(run)
    deadline = time.monotonic() + 3600 * hours
    progress = run / "progress.json"
    epoch = 0
    if progress.exists():
        state = read(progress)
        if state["status"] != "PAUSED":
            raise ValueError("Training has finished.")
        epoch = state["epoch"]
    if (run / "checkpoints/last.pt").exists() != bool(epoch):
        raise ValueError("Inconsistent resume state.")
    while True:
        every = cfg["validate_every"]
        end = min((epoch // every + 1) * every, cfg["epochs"])
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("Session budget exhausted.")
        print(f"Epochs {epoch + 1}–{end} of {cfg['epochs']}", flush=True)
        history = nv.session(run, device, hours=remaining / 3600, until=end)
        epoch = history[-1]["epoch"]
        best = None
        if (run / "checkpoints/best.pt").exists():
            best = load(run, "best.pt")["epoch"]
        state = dict(
            status=decision(epoch, best, cfg),
            epoch=epoch,
            best_epoch=best,
            max_epochs=cfg["epochs"],
            synthetic=cfg["synthetic"],
        )
        write(progress, state)
        print(state, flush=True)
        # Leave time for exporting, including after a validation just at the boundary.
        reserve = max(r["train_s"] + r["val_s"] for r in history) * 1.25
        if (
            state["status"] != "PAUSED"
            or epoch < end
            or cfg["synthetic"]
            or time.monotonic() + reserve >= deadline
        ):
            break
    return state


def finish(run, work):
    archive = nv.finish(run, work)
    if (run / "progress.json").exists():
        shutil.copyfile(run / "progress.json", work / "progress.json")
    return archive
