import nibabel as nib
import numpy as np

from ..config import checked, dataset_path
from ..data.geometry import same_grid, save_like
from ..evaluation.errors import error_map
from ..evaluation.evaluate import cohort, masks
from ..evaluation.regions import MODALITIES, REGIONS, regions
from ..provenance import BANNER, identifier, rows, write
from .meshes import mesh


def export(run, split, selected=None):
    cfg = checked(run)
    out = run / split
    entries = []
    atlas_ok = (
        {r["case_id"] for r in rows(out / "atlas_qc.csv") if r["status"] == "ok"}
        if (out / "atlas_qc.csv").exists()
        else set()
    )
    if split == "test" and not (out / "complete.json").exists():
        raise ValueError("Test is closed")
    for row in cohort(run, split):
        cid = identifier(row["case_id"])
        if selected and cid != selected:
            continue
        dest = out / "viewer" / cid
        metrics = {}
        if (out / "complete.json").exists():
            img, ref, pred = masks(run, row, split)
            metrics = {r["region"]: r for r in rows(out / "metrics.csv") if r["case_id"] == cid}
        else:
            img = nib.load(dataset_path(run) / row["image_path"])
            lab = nib.load(dataset_path(run) / row["label_path"])
            same_grid(img, lab)
            ref, pred = regions(np.asanyarray(lab.dataobj)), None
        assets = []
        for i, k in enumerate(MODALITIES):
            save_like(img, np.asarray(img.dataobj[..., i], dtype=np.float32), dest / f"{k}.nii.gz")
            assets.append(f"{k}.nii.gz")
        for i, k in enumerate(REGIONS):
            channels = {"Reference": ref[i]}
            if pred is not None:
                err = error_map(pred[i], ref[i])
                channels.update(Prediction=pred[i], TP=err == 1, FP=err == 2, FN=err == 3)
            for name, mask in channels.items():
                stem = f"{k}_{name}"
                save_like(img, mask.astype("uint8"), dest / (stem + ".nii.gz"))
                assets.append(stem + ".nii.gz")
                if mesh(mask, img.affine, dest / (stem + ".ply")):
                    assets.append(stem + ".ply")
        if cid in atlas_ok:
            atlas = nib.load(out / cid / "mapping/atlas.nii.gz")
            same_grid(img, atlas)
            save_like(img, np.asanyarray(atlas.dataobj), dest / "atlas.nii.gz")
            assets.append("atlas.nii.gz")
        points = np.argwhere(ref[0])
        center = points.mean(0) if len(points) else np.array(img.shape[:3]) / 2
        entries.append(
            dict(
                id=cid,
                assets=assets,
                metrics=metrics,
                affine=img.affine.tolist(),
                center=nib.affines.apply_affine(img.affine, center).tolist(),
                prediction=pred is not None,
            )
        )
    if not entries:
        raise ValueError("No matching case")
    write(
        out / "viewer/index.json",
        dict(
            cases=entries,
            split=split,
            run=run.name,
            banner=BANNER
            if cfg["synthetic"]
            else "Research only • Approximate atlas location • Mass effect may distort anatomy",
        ),
    )
    return out / "viewer"
