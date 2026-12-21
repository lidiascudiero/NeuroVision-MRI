"""All evaluation figures use saved predictions and never invoke the network."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib

from ..config import cases, checked, dataset_path
from ..evaluation.evaluate import cohort, masks
from ..evaluation.regions import MODALITIES, REGIONS
from ..provenance import BANNER, read, rows, sha, table, write


def title(run):
    return (
        BANNER if read(run / "config.json")["synthetic"] else f"{run.name} • Internal research only"
    )


def finish(fig, path, run):
    fig.suptitle(title(run), fontsize=10, color="#984020")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def curves(run):
    data = rows(run / "history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, keys, name in zip(
        axes,
        [["loss"], ["lr"], REGIONS],
        ["Training loss", "Learning rate", "Validation Dice"],
        strict=False,
    ):
        for k in keys:
            ax.plot(
                [int(r["epoch"]) for r in data if r.get(k)],
                [float(r[k]) for r in data if r.get(k)],
                "o-",
                label=k,
            )
        ax.set(xlabel="Epoch", ylabel=name)
        ax.legend()
    return finish(fig, run / "curves.png", run)


def qc(run):
    row = cases(run, "train")[0]
    root = dataset_path(run)
    img, mask = [
        nib.as_closest_canonical(nib.load(root / row[k])) for k in ("image_path", "label_path")
    ]
    data, lab = img.get_fdata(dtype=np.float32), np.asanyarray(mask.dataobj)
    center = np.argwhere(lab > 0).mean(0).astype(int) if lab.any() else np.array(lab.shape) // 2
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), layout="constrained")
    for i, mod in enumerate(MODALITIES):
        values = data[..., i]
        axes[0, i].imshow(values[:, :, center[2]].T, cmap="gray", origin="lower")
        axes[0, i].set_title(mod)
        axes[1, i].hist(values[values != 0], bins=60, color="#007d78")
    for i, plane in enumerate(
        ["Sagittal P → A / I → S", "Coronal L → R / I → S", "Axial L → R / P → A"]
    ):
        ax = axes[2, i]
        ax.imshow(data[..., 0].take(center[i], i).T, cmap="gray", origin="lower")
        ax.contour(lab.take(center[i], i).T, [0.5, 1.5, 2.5], colors=["cyan", "orange", "magenta"])
        ax.set_title(plane, fontsize=10)
    axes[2, 3].axis("off")
    axes[2, 3].text(
        0, 0.5, f"Training · {row['case_id']}\nRAS+ voxel indices\nReference WT / TC / ET"
    )
    return finish(fig, run / "training_qc.png", run)


def summarize(run, split):
    cfg = checked(run)
    out = run / split
    completed = read(out / "complete.json")
    if sha(out / "metrics.csv") != completed["metrics_sha256"]:
        raise ValueError("Metrics changed")
    curves(run)
    data = rows(out / "metrics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for region in REGIONS:
        subset = [r for r in data if r["region"] == region]
        for ax, x, y in zip(
            axes.flat,
            [None, "ref_ml", "dice", "ref_ml"],
            ["dice", "dice", "hd95_mm", "pred_ml"],
            strict=False,
        ):
            ax.scatter(
                [float(r[x]) if x else i for i, r in enumerate(subset) if r[y] and (not x or r[x])],
                [float(r[y]) for r in subset if r[y] and (not x or r[x])],
                s=18,
                alpha=0.7,
                label=region,
            )
            ax.set(xlabel=x or "Patient index", ylabel=y)
            ax.legend()
    limit = max(float(r[f]) for r in data for f in ("ref_ml", "pred_ml"))
    axes[1, 1].plot([0, limit], [0, limit], "k--")
    finish(fig, out / "errors.png", run)
    et = [r for r in data if r["region"] == "ET"]
    table(
        out / "et_groups.csv",
        [
            dict(
                **r,
                group="absent"
                if not float(r["ref_ml"])
                else "under 1 mL"
                if float(r["ref_ml"]) < 1
                else "at least 1 mL",
            )
            for r in et
        ],
    )
    wt = sorted(
        [r for r in data if r["region"] == "WT" and r["dice"]],
        key=lambda r: (float(r["dice"]), r["case_id"]),
    )
    if wt:
        # Cases with similar volumes can have almost disjoint masks.
        table(
            out / "wt_volume_overlap.csv",
            sorted(wt, key=lambda r: (float(r["abs_error_ml"]), float(r["dice"]), r["case_id"])),
        )
    selected = [
        ("Largest ET error", min(et, key=lambda r: (-float(r["abs_error_ml"]), r["case_id"])))
    ]
    if wt:
        selected += [
            ("Best WT", min(wt, key=lambda r: (-float(r["dice"]), r["case_id"]))),
            ("Median WT", wt[(len(wt) - 1) // 2]),
            ("Worst WT", wt[0]),
        ]
    by_id = {r["case_id"]: r for r in cohort(run, split)}
    fig, axes = plt.subplots(1, len(selected), figsize=(12, 4), layout="constrained", squeeze=False)
    for ax, (caption, r) in zip(axes.flat, selected, strict=False):
        img, ref, pred = masks(run, by_id[r["case_id"]], split)
        idx = REGIONS.index(r["region"])
        z = int((ref[idx] | pred[idx]).sum((0, 1)).argmax())
        ax.imshow(np.asarray(img.dataobj[:, :, z, 0]).T, cmap="gray", origin="lower")
        for a, color in [(ref, "cyan"), (pred, "orange")]:
            plane = a[idx, :, :, z].T
            if plane.any() and not plane.all():
                ax.contour(plane, [0.5], colors=color)
        ax.set_title(f"{caption}\n{r['case_id']} · z {z}")
        ax.axis("off")
    finish(fig, out / "examples.png", run)
    lines = [
        "# " + title(run),
        "",
        f"Run {run.name} / {split}",
        "",
        "![Curves](../curves.png)",
        "![Error distributions](errors.png)",
        "![Examples](examples.png)",
        "Cyan shows the reference. Orange shows the prediction on native FLAIR slices.",
        "",
        "|Region|Metric|Valid / total|Mean|95% CI|Median|IQR|",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows(out / "summary.csv"):

        def number(k, row=row):
            return f"{float(row[k]):.4g}" if row.get(k) else "NA"

        lines.append(
            f"|{row['region']}|{row['metric']}|{row['n']} / {row['total']}|{number('mean')}|"
            f"{number('ci_low')} – {number('ci_high')}|{number('median')}|{number('iqr')}|"
        )
    lines += [
        "",
        "Empty-mask exclusions are recorded in [summary](summary.csv).",
        "An internal split cannot establish external generalisation or clinical utility.",
    ]
    for path in [
        "et_groups.csv",
        "wt_volume_overlap.csv",
        "agreement.csv",
        "paired_errors.csv",
        "feature_counts.csv",
        "atlas_qc.csv",
        "atlas.csv",
    ]:
        if (out / path).exists():
            lines.append(f"- [{path}]({path})")
    write(
        out / "report_identity.json",
        dict(**completed, identity=read(run / "identity.json"), synthetic=cfg["synthetic"]),
    )
    report = out / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
