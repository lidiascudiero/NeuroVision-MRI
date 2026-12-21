"""Verify a completed Kaggle run, then bind it to a local copy of MSD Task01."""

import argparse
import json
import os
import zipfile
from pathlib import Path

from neurovision.config import load_config, root_for
from neurovision.provenance import sha
from neurovision.transfer import restore
from scripts.final_training import METADATA, ROOT, SPLIT, decision, download_task01


def verify(archive):
    checksum = archive.with_suffix(".zip.sha256")
    if not checksum.exists() or checksum.read_text().split()[:1] != [sha(archive)]:
        raise ValueError("Checksum .zip.sha256 mancante o errato")
    with zipfile.ZipFile(archive) as z:
        info = json.loads(z.read("BUNDLE.json"))
        if info["run"] != "final01" or info["synthetic"]:
            raise ValueError("Serve final01-real.zip")
        cfg = json.loads(z.read("config.json"))
        state = json.loads(z.read("progress.json"))
        # Earlier exports used Italian status values.
        state["status"] = {"COMPLETO": "COMPLETED", "ARRESTO_ANTICIPATO": "EARLY_STOPPED"}.get(
            state["status"], state["status"]
        )
        if cfg != load_config(ROOT / "configs/final.yaml"):
            raise ValueError("Usa la stessa versione dei sorgenti del training")
        if (
            state["status"] not in ("COMPLETED", "EARLY_STOPPED")
            or state["best_epoch"] is None
            or state["status"] != decision(state["epoch"], state["best_epoch"], cfg)
        ):
            raise ValueError("Training incompleto. Riprendi su Kaggle.")
        files = info["files"]
        if (
            not {"checkpoints/last.pt", "checkpoints/best.pt"}.issubset(files)
            or files["splits.csv"] != SPLIT
            or json.loads(z.read("dataset.json"))["sha256"] != METADATA
        ):
            raise ValueError("Controlla checkpoint, dataset e split")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("dist/final01-real.zip"))
    parser.add_argument("--dataset", type=Path, default=os.getenv("NV_DATASET"))
    args = parser.parse_args()
    cfg = verify(args.archive)
    if (root_for(cfg) / "final01").exists():
        raise FileExistsError("final01 esiste già. Il ripristino va eseguito una sola volta.")
    data = args.dataset or download_task01(Path.home() / "NeuroVision-data")
    print(restore(args.archive, data))


if __name__ == "__main__":
    main()
