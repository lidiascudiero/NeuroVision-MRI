"""Physical-space atlas overlap. Real overlays require explicit per-case review."""

from collections import Counter

import nibabel as nib
import numpy as np

from ..config import checked
from ..data.geometry import same_grid, save_like, validate_grid
from ..evaluation.evaluate import cohort, masks
from ..evaluation.metrics import voxel_ml
from ..evaluation.regions import REGIONS
from ..provenance import BANNER, read, rows, sha, table, write
from .radiomics import physical

UNKNOWN = ("Unassigned", "Unassigned")


def intersections(atlas, lookup, ref, pred, affine):
    parts = sorted(set(lookup.values()) | {UNKNOWN})
    for region, r, p in zip(REGIONS, ref, pred, strict=False):
        counts = []
        for mask in (r, p):
            result = Counter()
            ids, n = np.unique(atlas[mask], return_counts=True)
            for i, v in zip(ids, n, strict=False):
                result[lookup.get(int(i), UNKNOWN)] += int(v)
            if sum(result.values()) != mask.sum():
                raise ValueError("Incomplete coverage")
            counts.append(result)
        for key in parts:
            a, b = [100 * c[key] / sum(c.values()) if sum(c.values()) else None for c in counts]
            yield dict(
                region=region,
                hemisphere=key[0],
                lobe=key[1],
                reference_ml=counts[0][key] * voxel_ml(affine),
                prediction_ml=counts[1][key] * voxel_ml(affine),
                reference_pct=a,
                prediction_pct=b,
                delta_pp=b - a if None not in (a, b) else None,
            )


def overlay(folder, mri, labels):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    for axis, ax in enumerate(axes):
        index = mri.shape[axis] // 2
        ax.imshow(np.take(mri, index, axis).T, cmap="gray", origin="lower")
        plane = np.take(labels, index, axis).T
        ax.imshow(
            np.ma.masked_equal(plane, 0),
            alpha=0.35,
            cmap="turbo",
            origin="lower",
            interpolation="nearest",
        )
        ax.set_title(f"Native axis {axis} · {index}")
    fig.suptitle("Registration QA • review required before anatomical analysis")
    fig.savefig(folder / "overlay.png")
    plt.close(fig)


def align(img, folder, root):
    import SimpleITK as sitk

    info = read(root / "source.json")
    if not all(info.get(k) for k in ("source", "version", "license", "space", "verified")):
        raise ValueError("Missing atlas provenance or review")
    if info["verified"] is not True:
        raise ValueError("Atlas provenance not verified")
    lookup = {}
    for r in rows(root / "atlas_labels.tsv"):
        i = int(r["id"])
        if i in lookup or not r["source"] or not r["name"]:
            raise ValueError("Invalid atlas lookup")
        lookup[i] = (r["hemisphere"] or "Unassigned", r["lobe"] or "Unassigned")
    lookup[0] = UNKNOWN
    tpl, lab = [nib.load(root / n) for n in ("template.nii.gz", "labels.nii.gz")]
    same_grid(tpl, lab)
    for obj in [tpl, lab]:
        validate_grid(obj)
        if len(obj.shape) != 3 or obj.header.get_xyzt_units()[0] != "mm":
            raise ValueError("Expected 3D atlas in mm")
    arr = np.asanyarray(lab.dataobj)
    if not np.isin(arr, list(lookup)).all() or arr.max() > 65535 or arr.min() < 0:
        raise ValueError("Unrecognised atlas label")
    mri = np.asarray(img.dataobj[..., 1], dtype=np.float32)
    fixed = physical(mri, img.affine)
    moving = physical(tpl.get_fdata(dtype=np.float32), tpl.affine)
    mode = info["mode"]
    if mode == "rigid":
        tx = sitk.CenteredTransformInitializer(
            fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
        )
        reg = sitk.ImageRegistrationMethod()
        reg.SetNumberOfThreads(1)
        reg.SetInitialTransform(tx, inPlace=True)
        reg.SetMetricAsMattesMutualInformation(32)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.05, seed=13)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=1, minStep=0.001, numberOfIterations=150
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([2, 1, 0])
        reg.Execute(fixed, moving)
    elif mode == "shared":
        tx = sitk.Transform(3, sitk.sitkIdentity)
    else:
        raise ValueError("Unknown atlas mode")
    sitk.WriteTransform(tx.GetInverse(), str(folder / "template_to_subject_lps.tfm"))
    res = sitk.Resample(
        physical(arr.astype("uint16"), lab.affine), fixed, tx, sitk.sitkNearestNeighbor, 0
    )
    labels = sitk.GetArrayFromImage(res).T
    if not np.any((labels != 0) & (mri != 0)):
        raise ValueError("No atlas overlap")
    save_like(img, labels, folder / "candidate.nii.gz")
    overlay(folder, mri, labels)
    hashes = {
        n: sha(root / n)
        for n in ["source.json", "template.nii.gz", "labels.nii.gz", "atlas_labels.tsv"]
    }
    hashes["candidate"] = sha(folder / "candidate.nii.gz")
    write(folder / "atlas_identity.json", hashes)
    review = folder / "review.json"
    if not review.exists():
        write(
            folder / "review.example.json",
            dict(approved=False, identity=hashes, landmark_pairs_ras_mm=[]),
        )
        raise ValueError("Review overlay and asymmetric landmarks")
    qc = read(review)
    if qc["approved"] is not True or qc["identity"] != hashes:
        raise ValueError("Missing or stale registration approval")
    pairs = np.asarray(qc["landmark_pairs_ras_mm"], float)
    if (
        pairs.ndim != 3
        or pairs.shape[0] < 3
        or pairs.shape[1:] != (2, 3)
        or not np.isfinite(pairs).all()
    ):
        raise ValueError("Supply at least three template/subject landmark pairs")
    if np.linalg.matrix_rank(pairs[:, 0] - pairs[0, 0]) < 2:
        raise ValueError("Use non-collinear landmarks")
    flip = np.array([-1, -1, 1])
    for template, subject in pairs:
        for point, grid in ((template, tpl), (subject, img)):
            xyz = nib.affines.apply_affine(np.linalg.inv(grid.affine), point)
            if np.any(xyz < 0) or np.any(xyz >= grid.shape[:3]):
                raise ValueError("Landmark outside image")
        if np.linalg.norm(tx.GetInverse().TransformPoint(template * flip) - subject * flip) > 3:
            raise ValueError("Landmark error exceeds 3 mm")
    return labels, lookup


def analyze(run, split, root):
    cfg = checked(run)
    out = run / split
    results, status = [], []
    for row in cohort(run, split):
        cid = row["case_id"]
        folder = out / cid / "mapping"
        folder.mkdir(exist_ok=True)
        try:
            img, ref, pred = masks(run, row, split)
            if cfg["synthetic"]:
                grid = np.indices(img.shape[:3])[0]
                atlas = np.where(grid < 12, 1, 2).astype("uint16")
                lookup = {1: ("R", "Fixture A"), 2: ("L", "Fixture B")}
                note = BANNER
            else:
                atlas, lookup = align(img, folder, root)
                note = "Approximate atlas location. Mass effect can distort correspondence."
            result = list(intersections(atlas, lookup, ref, pred, img.affine))
            save_like(img, atlas, folder / "atlas.nii.gz")
            results.extend(dict(case_id=cid, note=note, **r) for r in result)
            status.append(dict(case_id=cid, status="ok", reason=note))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as err:
            status.append(dict(case_id=cid, status="disabled", reason=str(err)))
    table(out / "atlas_qc.csv", status)
    if results:
        table(out / "atlas.csv", results)
    elif (out / "atlas.csv").exists():
        (out / "atlas.csv").unlink()
    print("Atlas cases enabled", sum(s["status"] == "ok" for s in status), "/", len(status))
