import re
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from ..config import identity, load_config, root_for
from ..evaluation.regions import regions
from ..provenance import BANNER, environment, identifier, read, record, rows, sha, table, write
from .geometry import geometry, same_grid, validate_grid
from .split import matches_reference, split_cases
from .transforms import normalize


def check_metadata(meta):
    def canonical(value):
        return re.sub("[^a-z0-9]", "", value.lower().replace("tumour", "tumor"))

    seq = [{"flair", "t2flair"}, {"t1w", "t1"}, {"t1gd", "t1ce"}, {"t2w", "t2"}]
    labs = [
        {"background"},
        {"edema", "oedema"},
        {"nonenhancingtumor", "nonenhancing", "nonenhancingtumorcore"},
        {"enhancingtumor", "enhancing"},
    ]
    for key, expected in (("modality", seq), ("labels", labs)):
        if set(meta.get(key, {})) != set("0123") or not all(
            canonical(meta[key][str(i)]) in options for i, options in enumerate(expected)
        ):
            raise ValueError(f"Ambiguous Task01 {key}: {meta.get(key)}")


def index_files(directory):
    found = {}
    for path in directory.iterdir():
        if path.name.startswith(".") or not path.name.endswith((".nii.gz", ".nii")):
            continue
        key = identifier(path.name.split(".nii")[0])
        if key in found or path.is_symlink():
            raise ValueError(f"Duplicate or linked input {key}")
        found[key] = path
    return found


def inspect(image, label, cfg):
    img, mask = nib.load(image), nib.load(label)
    validate_grid(img)
    validate_grid(mask)
    same_grid(img, mask)
    if len(img.shape) != 4 or img.shape[-1] != 4 or len(mask.shape) != 3:
        raise ValueError("Expected XYZ4 MRI and XYZ mask")
    if any(v.get_data_dtype().kind not in "iuf" for v in (img, mask)):
        raise ValueError("Unexpected NIfTI data type")
    data = img.get_fdata(dtype=np.float32)
    normalize(data)
    if any(np.array_equal(data[..., i], data[..., j]) for i in range(4) for j in range(i)):
        raise ValueError("Duplicate channels")
    regions(np.asanyarray(mask.dataobj))
    unknown = any(o.header.get_xyzt_units()[0] == "unknown" for o in (img, mask))
    if unknown and not np.allclose(nib.affines.voxel_sizes(img.affine), 1, atol=1e-3):
        raise ValueError("Unknown units on a non-unit grid")
    info = dict(
        shape=str(img.shape),
        orientation="".join(nib.aff2axcodes(img.affine)),
        spacing_mm=" ".join(map(str, nib.affines.voxel_sizes(img.affine))),
        units="assumed mm (Task01)" if unknown else "mm",
        dtype=str(img.get_data_dtype()),
        label_dtype=str(mask.get_data_dtype()),
        qform=int(img.header["qform_code"]),
        sform=int(img.header["sform_code"]),
    )
    return geometry(data, img.affine, cfg["patch"], cfg["margin"]), info


def prepare(config, dataset, name, published=None):
    cfg = load_config(config)
    root = Path(dataset).resolve(strict=True)
    meta = read(root / "dataset.json")
    check_metadata(meta)
    if bool(meta.get("synthetic", False)) != cfg["synthetic"]:
        raise ValueError("Synthetic and real profiles must stay separate")
    if cfg["synthetic"]:
        print(BANNER)
    run = root_for(cfg) / identifier(name)
    run.mkdir(parents=True, exist_ok=False)
    images, labels = index_files(root / "imagesTr"), index_files(root / "labelsTr")
    people = {}
    patient_table = root / "patients.csv"
    if patient_table.exists():
        for r in rows(patient_table):
            key = identifier(r["case_id"])
            if key in people:
                raise ValueError("Ambiguous patient mapping")
            people[key] = identifier(r["patient_id"])
    declared = {}
    for pair in meta["training"]:

        def key(field, pair=pair):
            return identifier(Path(pair[field]).name.split(".nii")[0])

        cid = key("image")
        if cid in declared or cid != key("label"):
            raise ValueError("Ambiguous training pairs in dataset.json")
        declared[cid] = pair
        if pair.get("patient_id") is not None:
            pid = identifier(str(pair["patient_id"]))
            if people.setdefault(cid, pid) != pid:
                raise ValueError(f"Conflicting patient IDs: {cid}")
    records, hashes = [], {}
    for cid in sorted(set(images) | set(labels) | set(declared)):
        row = dict(case_id=cid, patient_id=people.get(cid, cid), qc_status="error", reason="")
        try:
            if cid not in declared or cid not in images or cid not in labels:
                raise ValueError("Missing or undeclared training pair")
            if people and cid not in people:
                raise ValueError("Incomplete patient table")
            image, label = images[cid], labels[cid]
            row.update(
                image_path=image.relative_to(root).as_posix(),
                label_path=label.relative_to(root).as_posix(),
                checksum=sha(image),
                label_checksum=sha(label),
            )
            digest = row["checksum"]
            if digest in hashes:
                raise ValueError("Duplicate image of " + hashes[digest])
            hashes[digest] = cid
            geo, info = inspect(image, label, cfg)
            write(run / "geometry" / (cid + ".json"), geo)
            row.update(info, qc_status="ok")
        except (ValueError, OSError, nib.filebasedimages.ImageFileError, EOFError) as exc:
            row["reason"] = str(exc)
        records.append(row)
        if len(records) % 20 == 0:
            print(f"QC {len(records)}/{len(declared)}", flush=True)
    table(run / "manifest.csv", records)
    issues = []
    if len(declared) != meta["numTraining"] or (not cfg["synthetic"] and len(declared) != 484):
        issues.append(dict(case_id="cohort", qc_status="warning", reason="Unexpected count"))
    table(run / "audit.csv", records + issues)
    valid = [r for r in records if r["qc_status"] == "ok"]
    if len(valid) != len(records):
        raise ValueError(f"Resolve failed cases in {run / 'audit.csv'} and use a new run ID")
    split = split_cases(valid, cfg["seed"], published)
    table(run / "splits.csv", split)
    write(run / "config.json", cfg)
    write(run / "dataset.local.json", dict(path=root))
    info = dict(
        sha256=sha(root / "dataset.json"),
        name=meta.get("name"),
        expected=meta["numTraining"],
        subjects=len(set(r["patient_id"] for r in split)),
        grouping="patient_id" if people else "case ID proxy, repeated visits unverified",
        split_source="IbaadGEO verified assignments"
        if published or matches_reference(split)
        else "seeded reproduction, not verified replica",
        counts=dict(Counter(r["split"] for r in split)),
        synthetic=cfg["synthetic"],
    )
    write(run / "dataset.json", info)
    write(run / "environment.json", environment())
    write(run / "identity.json", identity(run))
    record(run, "prepared", **info)
    print(info)
    return run
