import math
import os
from pathlib import Path

import yaml

from .provenance import BANNER, code_hash, identifier, read, rows, sha, write


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if base := cfg.pop("extends", None):
        cfg = load_config(path.parent / base) | cfg
    cfg.setdefault("synthetic", False)
    cfg["radiomics"] = yaml.safe_load((path.parent / "radiomics.yaml").read_text())
    divisor = math.prod(cfg["model"]["strides"])
    if len(cfg["patch"]) != 3 or any(n <= divisor or n % divisor for n in cfg["patch"]):
        raise ValueError("Invalid 3D patch for model strides")
    if min(cfg[key] for key in ["batch_size", "crops_per_case", "epochs", "validate_every"]) < 1:
        raise ValueError("Expected positive batch, crop and epoch counts")
    return cfg


def root_for(cfg):
    return Path(os.getenv("NV_RUNS", "runs")) / ("synthetic" if cfg["synthetic"] else "real")


def locate(name):
    identifier(name)
    found = [
        p
        for synthetic in (False, True)
        if (p := root_for(dict(synthetic=synthetic)) / name / "config.json").exists()
    ]
    if len(found) != 1:
        raise ValueError(f"Missing or ambiguous run {name}")
    return found[0].parent


def identity(run):
    return {f: sha(run / f) for f in ("config.json", "manifest.csv", "splits.csv")} | {
        "code": code_hash(),
        "dataset": sha(run / "dataset.json"),
        "geometry": {p.name: sha(p) for p in (run / "geometry").glob("*.json")},
    }


def checked(run):
    cfg = read(run / "config.json")
    if cfg["synthetic"]:
        print(BANNER)
    if read(run / "identity.json") != identity(run):
        raise ValueError(
            "Run code, config, manifest or split changed. Use the original source bundle."
        )
    return cfg


def dataset_path(run):
    return Path(read(run / "dataset.local.json")["path"])


def bind(run, dataset):
    root = Path(dataset).resolve(strict=True)
    if sha(root / "dataset.json") != read(run / "dataset.json")["sha256"]:
        raise ValueError("dataset.json differs from training")
    for row in rows(run / "manifest.csv"):
        if row["qc_status"] == "ok":
            for key, digest in [("image_path", "checksum"), ("label_path", "label_checksum")]:
                path = (root / row[key]).resolve(strict=True)
                if not path.is_relative_to(root) or sha(path) != row[digest]:
                    raise ValueError(f"Dataset mismatch: {row['case_id']}")
    write(run / "dataset.local.json", {"path": root})


def cases(run, split):
    index = {r["case_id"]: r for r in rows(run / "manifest.csv")}
    return [index[row["case_id"]] for row in rows(run / "splits.csv") if row["split"] == split]
