"""Notebook entry points. Workdir can also be a local test directory."""

import os
from pathlib import Path

from .config import cases, checked
from .data.audit import prepare
from .data.dataset import load_case
from .engine.infer import device_for
from .engine.train import train
from .provenance import environment, read
from .transfer import export_run, restore


def hardware(synthetic=False):
    import torch

    device = device_for("cpu" if synthetic else "cuda")
    (torch.ones(2, 2, device=device) @ torch.ones(2, 2, device=device)).cpu()
    state = environment()
    print({k: state[k] for k in ("gpu", "cuda", "vram_bytes", "python")}, torch.__version__)
    return device


def start(config, dataset, name, working, previous=None, published=None):
    os.environ["NV_RUNS"] = str(Path(working) / "runs")
    if previous:
        run = restore(previous, dataset)
        if run.name != name:
            raise ValueError("Use the original run ID")
    else:
        run = prepare(config, dataset, name, published)
    print(read(run / "dataset.json"))
    return run


def preview(run):
    from .analysis.report import qc

    cfg = checked(run)
    qc(run)
    example = cases(run, "train")[0]
    x, y, _ = load_case(run, example, labels=True)
    print(
        "Preprocessed training example",
        example["case_id"],
        x.shape,
        y.shape,
        "Patch",
        cfg["patch"],
        "Epochs",
        cfg["epochs"],
    )
    return x.shape, y.shape


def session(run, device, hours=8, until=None):
    cfg = checked(run)
    if not cfg["synthetic"] and device != "cuda":
        raise RuntimeError("Kaggle real training requires CUDA")
    return train(
        run, resume=(run / "checkpoints/last.pt").exists(), device=device, until=until, hours=hours
    )


def finish(run, working):
    from .analysis.report import curves

    if (run / "history.csv").exists():
        curves(run)
    archive = export_run(run, working)
    print("Retain both the ZIP and its checksum:", archive)
    return archive
