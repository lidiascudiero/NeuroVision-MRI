import nibabel as nib
import numpy as np

from ..config import cases, checked, dataset_path, identity
from ..data.geometry import same_grid, save_like
from ..engine.infer import best_model, device_for, export_prediction
from ..provenance import read, record, sha, table, write
from .bootstrap import summary
from .errors import error_map
from .metrics import measure
from .regions import REGIONS, regions


def protocol(run):
    cfg = checked(run)
    return dict(
        identity=identity(run),
        best=sha(run / "checkpoints/best.pt"),
        geometry={p.name: sha(p) for p in (run / "geometry").glob("*.json")},
        threshold=cfg["inference"]["threshold"],
        analysis=cfg["radiomics"],
        regions=list(REGIONS),
        masks="independent",
        empty="both: NA, one: Dice 0, HD95 NA",
        endpoints=["WT dice", "WT abs_error_ml"],
        bootstrap=1000,
        unit="first lexicographic scan per patient",
        synthetic=cfg["synthetic"],
    )


def freeze(run):
    if (run / "freeze.json").exists():
        raise FileExistsError("Already frozen")
    state = protocol(run)
    if read(run / "val/complete.json")["best"] != state["best"]:
        raise ValueError("Validate this checkpoint before freeze")
    write(run / "freeze.json", state)
    record(run, "freeze", digest=sha(run / "freeze.json"))


def cohort(run, split):
    selected = {}
    for row in sorted(cases(run, split), key=lambda r: r["case_id"]):
        selected.setdefault(row["patient_id"], row)
    return list(selected.values())


def masks(run, row, split):
    folder = run / split / row["case_id"]
    root = dataset_path(run)
    img = nib.load(root / row["image_path"])
    label = nib.load(root / row["label_path"])
    prediction = nib.load(folder / "pred_regions.nii.gz")
    info = read(folder / "prediction.json")
    if (
        info["regions_sha256"] != sha(folder / "pred_regions.nii.gz")
        or info["checkpoint_sha256"] != read(run / split / "complete.json")["best"]
    ):
        raise ValueError("Stale predictions")
    same_grid(img, label)
    same_grid(img, prediction)
    return (
        img,
        regions(np.asanyarray(label.dataobj)),
        np.moveaxis(np.asanyarray(prediction.dataobj), -1, 0).astype(bool),
    )


def evaluate(run, split="val", device="auto"):
    cfg = checked(run)
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    out = run / split
    if split == "test":
        if not (run / "freeze.json").is_file() or read(run / "freeze.json") != protocol(run):
            raise ValueError("Matching freeze.json required before test")
        if (out / "complete.json").exists():
            raise ValueError("Test already evaluated. Use saved predictions.")
    device = device_for(device)
    model = best_model(run, cfg, device)
    digest = sha(run / "checkpoints/best.pt")
    record(run, "evaluation_started", split=split, best=digest)
    metrics = []
    for row in cohort(run, split):
        cid = row["case_id"]
        folder = out / cid
        if split == "test" and (folder / "metrics.csv").exists():
            from ..provenance import rows

            if read(folder / "prediction.json")["checkpoint_sha256"] != digest:
                raise ValueError("Partial test belongs to another checkpoint")
            metrics.extend(rows(folder / "metrics.csv"))
            continue
        img, pred = export_prediction(run, row, model, cfg, device, split, digest)
        label = nib.load(dataset_path(run) / row["label_path"])
        same_grid(img, label)
        truth = regions(np.asanyarray(label.dataobj))
        current = []
        for region, p, r in zip(REGIONS, pred, truth, strict=False):
            save_like(img, error_map(p, r), folder / f"error_{region}.nii.gz")
            current.append(
                dict(
                    run_id=run.name,
                    case_id=cid,
                    patient_id=row["patient_id"],
                    region=region,
                    split=split,
                    synthetic=cfg["synthetic"],
                    **measure(p, r, img.affine),
                )
            )
        table(folder / "metrics.csv", current)
        metrics.extend(current)
    table(out / "metrics.csv", metrics)
    table(out / "summary.csv", summary(metrics, cfg["seed"]))
    write(out / "complete.json", dict(best=digest, metrics_sha256=sha(out / "metrics.csv")))
    record(run, "evaluation_complete", split=split, best=digest)
    return out
