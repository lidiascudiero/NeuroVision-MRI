"""Install the pinned SRI24 SPGR and LPBA40 data locally, without changing training code."""

import argparse
import csv
import shutil
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass

from neurovision.data.geometry import same_grid, save_like, validate_grid
from neurovision.provenance import read, rows, sha, write

ROOT = Path(__file__).resolve().parents[1]
REV = "1910b84536976ba5c72498ac19a6ebca40d8d943"
MIRROR = f"https://github.com/muschellij2/sri24/tree/{REV}/inst/extdata"
SOURCE = ROOT / "data/atlas-source" / REV
DEST = ROOT / "data/atlas"
HASHES = {
    "inst/extdata/spgr.nii.gz": "f3901d9eb4b942a222f517f5d8eddb3b4e1411b18e0d00e8db6cb6f4b32cee88",
    "inst/extdata/lpba40.nii.gz": "7b792a027aca22b551544f916b568d7af3b5ff914f241fa72b00a780a299f92b",
    "inst/extdata/LPBA40-labels.txt": "4928dd7b3a583fadd8c0d69f2ef4541120fe913f45edb320d609f4254b8ea64a",
    "README.md": "6120b7a77520506a171337ad569604e9516cef4a333100aa729143eca1ff6915",
    "LICENSE": "35b6ea8bfe7c3d060001a55ed51ca826f6d9320194e2b93b0505069919472b90",
}
# Project reporting categories, keyed by source names rather than label numbers.
GROUPS = {
    "Frontal": (
        "superior_frontal_gyrus",
        "middle_frontal_gyrus",
        "inferior_frontal_gyrus",
        "precentral_gyrus",
        "middle_orbitofrontal_gyrus",
        "lateral_orbitofrontal_gyrus",
        "gyrus_rectus",
    ),
    "Parietal": (
        "postcentral_gyrus",
        "superior_parietal_gyrus",
        "supramarginal_gyrus",
        "angular_gyrus",
        "precuneus",
    ),
    "Occipital": (
        "superior_occipital_gyrus",
        "middle_occipital_gyrus",
        "inferior_occipital_gyrus",
        "cuneus",
    ),
    "Temporal": ("superior_temporal_gyrus", "middle_temporal_gyrus", "inferior_temporal_gyrus"),
    "Insular": ("insular_cortex",),
    "Unassigned": (
        "parahippocampal_gyrus",
        "lingual_gyrus",
        "fusiform_gyrus",
        "cingulate_gyrus",
        "caudate",
        "putamen",
        "hippocampus",
        "cerebellum",
        "brainstem",
    ),
}


def originals(offline):
    SOURCE.mkdir(parents=True, exist_ok=True)
    for name, digest in HASHES.items():
        dest = SOURCE / Path(name).name
        if not dest.exists() and not offline:
            url = f"https://raw.githubusercontent.com/muschellij2/sri24/{REV}/{name}"
            with tempfile.TemporaryDirectory(dir=SOURCE) as tmp:
                candidate = Path(tmp) / dest.name
                with (
                    urllib.request.urlopen(url, timeout=90) as response,
                    candidate.open("xb") as out,
                ):
                    shutil.copyfileobj(response, out)
                if sha(candidate) != digest:
                    raise ValueError(f"Unexpected download for {name}")
                candidate.rename(dest)
        if not dest.is_file() or sha(dest) != digest:
            raise ValueError(f"Missing or modified original {name}")


def lookup():
    groups = {name: group for group, names in GROUPS.items() for name in names}
    result = []
    with (SOURCE / "LPBA40-labels.txt").open(encoding="utf-8") as file:
        for raw in csv.reader(file, delimiter="\t"):
            idx, label = int(raw[0]), raw[1]
            if idx == 0:
                continue
            side, name = (
                (label[0], label[2:]) if label.startswith(("L_", "R_")) else ("Unassigned", label)
            )
            result.append(
                dict(
                    id=str(idx),
                    name=label,
                    hemisphere=side,
                    lobe=groups[name],
                    source=MIRROR + "/LPBA40-labels.txt",
                )
            )
    return result


def audit(folder):
    template, labels = [nib.load(folder / f"{stem}.nii.gz") for stem in ("template", "labels")]
    for image, file in [(template, "spgr.nii.gz"), (labels, "lpba40.nii.gz")]:
        original = nib.load(SOURCE / file)
        validate_grid(image)
        validate_grid(original)
        same_grid(image, original)
        if image.shape != (240, 240, 155) or image.header.get_xyzt_units()[0] != "mm":
            raise ValueError("Unexpected SRI24 dimensions or units")
        if not np.allclose(nib.affines.voxel_sizes(image.affine), 1):
            raise ValueError("Expected 1 mm isotropic spacing")
        if not np.array_equal(
            np.asarray(image.dataobj), np.asarray(original.dataobj).squeeze(axis=3)
        ):
            raise ValueError("Voxel values changed")
    same_grid(template, labels)
    lut = rows(folder / "atlas_labels.tsv")
    arr = np.asarray(labels.dataobj)
    ids = [int(item["id"]) for item in lut]
    if lut != lookup() or len(set(ids)) != 56 or set(np.unique(arr)) != {0, *ids}:
        raise ValueError("LPBA40 lookup mismatch")
    centers = center_of_mass((arr > 0).astype("uint8"), arr, ids)
    xs = nib.affines.apply_affine(labels.affine, np.array(centers))[:, 0]
    by_name = {r["name"]: x for r, x in zip(lut, xs, strict=True)}
    mid = nib.affines.apply_affine(labels.affine, (np.array(labels.shape) - 1) / 2)[0]
    pairs = [k[2:] for k in by_name if k.startswith("L_")]
    if len(pairs) != 27 or not all(by_name["L_" + k] < mid < by_name["R_" + k] for k in pairs):
        raise ValueError("LPBA40 hemisphere check failed")
    return dict(
        shape=list(labels.shape),
        spacing_mm=[1, 1, 1],
        labels=len(ids),
        paired_regions=len(pairs),
        orientation="".join(nib.aff2axcodes(labels.affine)),
        voxel_values_unchanged=True,
    )


def install(offline=False):
    originals(offline)
    if DEST.exists():
        info = read(DEST / "source.json")
        if info.get("version") != REV or not info.get("verified") or info.get("mode") != "rigid":
            raise ValueError("Existing atlas configuration differs. No files replaced.")
        if audit(DEST) != info["checks"]:
            raise ValueError("Atlas check mismatch")
        for file in ("template.nii.gz", "labels.nii.gz", "atlas_labels.tsv"):
            if sha(DEST / file) != info["sha256"][file]:
                raise ValueError("Installed file changed: " + file)
        return info["checks"]
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        stage = Path(tmp) / "atlas"
        stage.mkdir()
        for src, dst in [("spgr", "template"), ("lpba40", "labels")]:
            original = nib.load(SOURCE / (src + ".nii.gz"))
            save_like(
                original, np.asarray(original.dataobj).squeeze(axis=3), stage / (dst + ".nii.gz")
            )
        with (stage / "atlas_labels.tsv").open("w", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(
                out,
                fieldnames=["id", "name", "hemisphere", "lobe", "source"],
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(lookup())
        checks = audit(stage)
        shutil.copyfile(SOURCE / "LICENSE", stage / "LICENSE.txt")
        info = dict(
            source=MIRROR,
            version=REV,
            space="SRI24 native grid, 1 mm isotropic",
            license="CC BY-SA 3.0 Unported",
            license_url="https://creativecommons.org/licenses/by-sa/3.0/",
            project="https://www.nitrc.org/projects/sri24/",
            installed_utc=datetime.now(timezone.utc).isoformat(),
            citation="Rohlfing T, Zahr NM, Sullivan EV, Pfefferbaum A (2010). Human Brain Mapping 31:798-819. doi:10.1002/hbm.20906",
            template="SPGR T1, skull-stripped",
            parcellation="LPBA40 in SRI24",
            processing="Removed singleton 4th axis and set documented mm units. No resampling. Project-specific lobar grouping in scripts/setup_sri24.py.",
            checks=checks,
            original_sha256=HASHES,
            sha256={p.name: sha(p) for p in stage.iterdir()},
            verified=True,
            mode="rigid",
            scope="Atlas files only. Each subject still requires landmark review.",
        )
        write(stage / "source.json", info)
        stage.rename(DEST)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify using cached originals only")
    print(DEST, install(parser.parse_args().offline))
