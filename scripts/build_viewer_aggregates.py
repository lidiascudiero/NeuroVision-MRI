"""Build exploratory group-level viewer maps from saved real final01 outputs.

The public output contains only group means and thresholded group maps. The
registrations are candidates and do not support validated anatomical claims.
"""

import argparse
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from neurovision.analysis.radiomics import physical
from neurovision.config import checked, dataset_path
from neurovision.evaluation.regions import MODALITIES, REGIONS, regions
from neurovision.provenance import read, rows, sha
from neurovision.viewer.meshes import mesh

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/real/final01"
ATLAS = ROOT / "data/atlas"


def save(data, affine, path):
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resample(array, affine, grid, transform, nearest=False):
    source = physical(np.ascontiguousarray(array), affine)
    result = sitk.Resample(
        source, grid, transform,
        sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear, 0,
        sitk.sitkUInt8 if nearest else sitk.sitkFloat32,
    )
    return sitk.GetArrayFromImage(result).T


def mean_metrics(path):
    records = rows(path)
    result = {}
    for region in REGIONS:
        selected = [r for r in records if r["region"] == region]
        result[region] = {}
        for key in ("dice", "hd95_mm", "ref_ml", "pred_ml"):
            values = [float(r[key]) for r in selected if r[key] != ""]
            result[region][key] = str(float(np.mean(values))) if values else ""
            result[region]["n_" + key] = str(len(values))
    return result


def build_group(split, label, destination, grid, affine, shape):
    out = RUN / split
    complete = read(out / "complete.json")
    freeze = read(RUN / "freeze.json")
    if complete["best"] != freeze["best"] or complete["metrics_sha256"] != sha(out / "metrics.csv"):
        raise ValueError("Evaluation identity changed")
    checks = "registration_review.csv" if split == "val" else "registration_checks.csv"
    registrations = {r["case_id"]: r for r in rows(out / checks)}
    manifest = {r["case_id"]: r for r in rows(RUN / "manifest.csv")}
    identifiers = sorted(registrations)
    expected = 73 if split == "val" else 72
    if len(identifiers) != expected:
        raise ValueError("Unexpected group size")
    support = np.zeros(shape, dtype=np.uint16)
    sums = np.zeros((len(MODALITIES), *shape), dtype=np.float32)
    ref_counts = np.zeros((3, *shape), dtype=np.uint16)
    pred_counts = np.zeros_like(ref_counts)
    dataset = dataset_path(RUN)
    for number, cid in enumerate(identifiers, 1):
        row = manifest[cid]
        folder = out / cid
        mapping = folder / "mapping"
        transform_path = mapping / "template_to_subject_lps.tfm"
        if sha(transform_path) != registrations[cid]["transform_sha256"]:
            raise ValueError("Registration changed: " + cid)
        image_path = dataset / row["image_path"]
        label_path = dataset / row["label_path"]
        if sha(image_path) != row["checksum"] or sha(label_path) != row["label_checksum"]:
            raise ValueError("Input changed: " + cid)
        prediction = folder / "pred_regions.nii.gz"
        meta = read(folder / "prediction.json")
        if meta["regions_sha256"] != sha(prediction) or meta["checkpoint_sha256"] != freeze["best"]:
            raise ValueError("Prediction changed: " + cid)
        image = nib.load(image_path)
        data = np.asarray(image.dataobj, dtype=np.float32)
        truth = nib.load(label_path)
        pred = nib.load(prediction)
        if not (np.allclose(image.affine, truth.affine) and np.allclose(image.affine, pred.affine)):
            raise ValueError("Unexpected image grid: " + cid)
        tx = sitk.ReadTransform(str(transform_path))
        brain = data[..., 1] != 0
        valid = resample(brain.astype(np.uint8), image.affine, grid, tx, nearest=True) > 0
        support += valid
        for channel in range(len(MODALITIES)):
            values = data[..., channel]
            present = values != 0
            sample = values[present]
            if not sample.size or not np.isfinite(sample).all() or sample.std() < 1e-6:
                raise ValueError("Invalid image intensities: " + cid)
            norm = np.zeros(values.shape, dtype=np.float32)
            norm[present] = (sample - sample.mean()) / sample.std()
            sums[channel] += resample(norm, image.affine, grid, tx) * valid
        ref = regions(np.asarray(truth.dataobj))
        predicted = np.moveaxis(np.asarray(pred.dataobj, dtype=np.uint8), -1, 0)
        if predicted.shape != ref.shape:
            raise ValueError("Unexpected prediction shape: " + cid)
        for channel in range(3):
            ref_counts[channel] += resample(ref[channel].astype(np.uint8), image.affine, grid, tx, True)
            pred_counts[channel] += resample(predicted[channel], image.affine, grid, tx, True)
        print(f"{split} {number}/{len(identifiers)}", flush=True)

    n = len(identifiers)
    min_support = math.ceil(n * .5)
    min_count = max(5, math.ceil(n * .1))
    covered = support >= min_support
    folder = destination / label
    folder.mkdir()
    assets = []
    for channel, name in enumerate(MODALITIES):
        average = sums[channel] / np.maximum(support, 1)
        display = np.where(covered, np.clip((average + 2.5) * 51, 0, 255), 0).astype(np.uint8)
        save(display, affine, folder / (name + ".nii.gz"))
        assets.append(name + ".nii.gz")
    atlas = nib.load(ATLAS / "labels.nii.gz")
    save(np.asarray(atlas.dataobj[::2, ::2, ::2], dtype=np.uint8), affine, folder / "atlas.nii.gz")
    assets.append("atlas.nii.gz")
    ref_maps = (ref_counts >= min_count) & covered
    pred_maps = (pred_counts >= min_count) & covered
    if not ref_maps[0].any():
        raise ValueError("No visible group map")
    for region, ref, prediction in zip(REGIONS, ref_maps, pred_maps, strict=True):
        layers = {"Reference": ref, "Prediction": prediction, "TP": ref & prediction,
                  "FP": prediction & ~ref, "FN": ref & ~prediction}
        for layer, mask in layers.items():
            stem = region + "_" + layer
            save(mask.astype(np.uint8), affine, folder / (stem + ".nii.gz"))
            assets.append(stem + ".nii.gz")
            if mesh(mask, affine, folder / (stem + ".ply")):
                assets.append(stem + ".ply")
    center = nib.affines.apply_affine(affine, np.argwhere(ref_maps[0]).mean(axis=0))
    return dict(id=label, label=("Internal test" if split == "test" else "Validation") +
                f" · {n} scans", assets=assets, center=center.tolist(), affine=affine.tolist(),
                metrics=mean_metrics(out / "metrics.csv"), prediction=True,
                aggregate=dict(n=n, min_count=min_count, min_support=min_support))


def build(destination):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    cfg = checked(RUN)
    if cfg["synthetic"] or read(RUN / "freeze.json")["synthetic"]:
        raise ValueError("Expected the real frozen study")
    template = nib.load(ATLAS / "template.nii.gz")
    affine = template.affine @ np.diag([2, 2, 2, 1])
    shape = tuple((n + 1) // 2 for n in template.shape)
    grid = physical(np.zeros(shape, dtype=np.uint8), affine)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    destination.mkdir(parents=True)
    cases = [build_group("test", "Test_group", destination, grid, affine, shape),
             build_group("val", "Validation_group", destination, grid, affine, shape)]
    write_json(destination / "index.json", dict(
        banner="RESEARCH GROUP MAPS · Real study aggregates in SRI24 space. "
               "Candidate registrations have no independent landmark approval. "
               "No individual scans are included.",
        run="Study aggregates", split="Exploratory", cases=cases,
    ))
    write_json(destination / "PROVENANCE.json", dict(
        anatomy="SRI24 SPGR and LPBA40, sampled at 2 mm",
        atlas_source="https://github.com/muschellij2/sri24/tree/1910b84536976ba5c72498ac19a6ebca40d8d943/inst/extdata",
        atlas_license="https://creativecommons.org/licenses/by-sa/3.0/",
        dataset_source="https://registry.opendata.aws/msd/",
        dataset_license="https://creativecommons.org/licenses/by-sa/4.0/",
        checkpoint_sha256=read(RUN / "freeze.json")["best"],
        method="Resample native images and masks to the candidate SRI24 rigid space. "
               "Average per-scan z-scored intensities where at least half the group has T1 support. "
               "Threshold reference and prediction counts at 10% of each group. "
               "Error layers compare thresholded group maps. Display intensities are clipped "
               "to [-2.5, 2.5] and mapped to 8-bit. Metrics are original scan-level means.",
        limitations="Post-hoc visualisation only. Candidate registrations are unapproved. "
                    "These maps do not establish anatomical localisation or clinical performance.",
    ))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.out))


if __name__ == "__main__":
    main()
