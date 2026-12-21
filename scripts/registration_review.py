"""Read-only registration checks and native T1 panels. Never grants atlas approval."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter

from neurovision.config import cases, checked, dataset_path
from neurovision.provenance import read, rows, sha, table


def checks(run, split, atlas):
    checked(run)
    out = run / split
    if not (out / "complete.json").is_file():
        raise ValueError("Run the evaluation first")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    fixed = sitk.ReadImage(str(atlas / "template.nii.gz"))
    lab = sitk.ReadImage(str(atlas / "labels.nii.gz"), sitk.sitkUInt16)
    ident = {
        n: sha(atlas / n)
        for n in ("source.json", "template.nii.gz", "labels.nii.gz", "atlas_labels.tsv")
    }
    lr = {int(r["id"]): r["hemisphere"] for r in rows(atlas / "atlas_labels.tsv")}
    lr_ids = {k: [i for i in lr if lr[i] == k] for k in ("L", "R")}
    dataset = dataset_path(run)
    subjects = {s["case_id"]: s for s in cases(run, split)}
    records = []
    panels = out / "registration_panels"
    panels.mkdir(exist_ok=True)
    for i, status in enumerate(rows(out / "atlas_qc.csv")):
        cid = status["case_id"]
        folder = out / cid / "mapping"
        candidate = folder / "candidate.nii.gz"
        xf = folder / "template_to_subject_lps.tfm"
        if read(folder / "atlas_identity.json") != dict(ident, candidate=sha(candidate)):
            raise ValueError("Registration identity mismatch " + cid)
        tx = sitk.ReadTransform(str(xf))
        mat = np.array(tx.GetMatrix()).reshape(3, 3)
        if not (
            np.allclose(mat.T @ mat, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(mat), 1.0)
        ):
            raise ValueError("Non-rigid or reflected transform " + cid)
        img = nib.load(dataset / subjects[cid]["image_path"])
        mri = np.asarray(img.dataobj[..., 1], dtype=np.float32)
        mapped = nib.load(candidate)
        if (
            mapped.shape != mri.shape
            or not np.allclose(mapped.affine, img.affine)
            or nib.aff2axcodes(img.affine) != ("R", "A", "S")
        ):
            raise ValueError("Unexpected grid " + cid)
        grid = sitk.ReadImage(str(candidate))
        refit = sitk.Resample(lab, grid, tx.GetInverse(), sitk.sitkNearestNeighbor, 0)
        array = np.asarray(mapped.dataobj)
        if not np.array_equal(sitk.GetArrayViewFromImage(refit).T, array):
            raise ValueError("Resampling disagreement " + cid)
        tpl = sitk.Resample(fixed, grid, tx.GetInverse(), sitk.sitkNearestNeighbor, 0)
        support = sitk.GetArrayViewFromImage(tpl).T != 0
        brain = mri != 0
        fg = array != 0
        ids = np.array([0] + list(lr))
        if not np.isin(array, ids).all():
            raise ValueError("Unexpected IDs " + cid)
        # Compare centroids of homologous parcellations in subject RAS.
        cnt = np.bincount(array.ravel())
        sums = np.bincount(
            array.ravel(),
            weights=np.broadcast_to(np.arange(array.shape[0])[:, None, None], array.shape).ravel(),
        )
        means = sums / np.maximum(cnt, 1)
        if not (
            np.allclose(img.affine[:3, :3], np.eye(3))
            and len(lr_ids["L"]) == len(lr_ids["R"]) == 27
            and all(cnt[j] for j in lr)
        ):
            raise ValueError("Incomplete bilateral check " + cid)
        ordered = sum(int(means[k] < means[k + 1]) for k in lr_ids["L"] if lr[k + 1] == "R")
        dice = 2 * np.count_nonzero(support & brain) / (support.sum() + brain.sum())
        outside = 100 * np.count_nonzero(fg & ~brain) / fg.sum()
        angle = np.degrees(np.arccos(np.clip((np.trace(mat) - 1) / 2, -1, 1)))
        example = read(folder / "review.example.json")
        records.append(
            dict(
                case_id=cid,
                status=status["status"],
                reason=status["reason"],
                t1_nonzero_dice=round(dice, 6),
                labels_outside_t1_pct=round(outside, 4),
                rotation_deg=round(angle, 4),
                determinant=round(np.linalg.det(mat), 6),
                lr_ordered_pairs=ordered,
                labels_reproduced=True,
                native_grid=True,
                candidate_sha256=sha(candidate),
                transform_sha256=sha(xf),
                overlay_sha256=sha(folder / "overlay.png"),
                review_file=(folder / "review.json").exists(),
                example_pairs=len(example["landmark_pairs_ras_mm"]),
            )
        )
        if i % 8 == 0:
            sheet = Image.new("RGB", (1480, 4 * 474), "#0d1822")
            pen = ImageDraw.Draw(sheet)
            font = (
                ImageFont.truetype("DejaVuSans.ttf", 17)
                if Path("DejaVuSans.ttf").exists()
                else ImageFont.load_default(size=17)
            )
        x, y = (i % 2) * 740, (i % 8 // 2) * 474
        title = f"{cid}      T1 overlap {dice:.3f}      labels outside T1 {outside:.2f}%      rotation {angle:.1f} deg"
        pen.text((x + 10, y + 5), title, font=font, fill="white")
        with Image.open(folder / "overlay.png") as original:
            for j, left in enumerate([40, 373, 707]):
                raw = original.crop((left, 68, left + 290, 359)).resize((223, 223))
                sheet.paste(raw, (x + 14 + j * 243, y + 31))
        for axis, pos in enumerate([87, 94, 103]):
            t = np.take(mri, pos, axis).T[::-1]
            c = np.take(array, pos, axis).T[::-1]
            m = np.take(support, pos, axis).T[::-1]
            z = np.clip(t * (210 / max(1, np.percentile(t, 99.7))), 0, 255)
            rgb = np.repeat(z[:, :, None].astype(np.uint8), 3, axis=2)
            edge = (maximum_filter(c, size=3) != minimum_filter(c, size=3)) & (c != 0)
            rgb[edge] = (rgb[edge].astype(float) * 0.45 + [0, 128, 128]).astype(np.uint8)
            rgb[m & ~binary_erosion(m)] = (255, 178, 15)
            w, h = rgb.shape[1], rgb.shape[0]
            panel = Image.fromarray(rgb).resize((210, int(210 * h / w)))
            sheet.paste(panel, (x + 21 + axis * 243, y + 258 + (210 - panel.height) // 2))
        if (i + 1) % 8 == 0 or i + 1 == len(subjects):
            sheet.crop((0, 0, 1480, (i % 8 // 2 + 1) * 474)).save(
                panels / f"sheet_{i // 8 + 1:02d}.png"
            )
            print("Checked", i + 1, cid, flush=True)
    if {r["case_id"] for r in records} != set(subjects) or len(records) != len(subjects):
        raise ValueError("Incomplete cohort")
    table(out / "registration_checks.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/real/final01"))
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--atlas", type=Path, default=Path("data/atlas"))
    args = p.parse_args()
    checks(args.run, args.split, args.atlas)
