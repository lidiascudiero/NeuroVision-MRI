"""Local notebook presentation helpers. Never train, freeze or initiate test evaluation."""

import base64
import os
from html import escape
from pathlib import Path

import nibabel as nib
import numpy as np
from IPython.display import HTML, Image, display

from neurovision.analysis.report import finish, summarize, title
from neurovision.config import checked, dataset_path, locate
from neurovision.evaluation.evaluate import cohort, masks, protocol
from neurovision.evaluation.regions import REGIONS
from neurovision.provenance import read, rows, sha

ROOT = Path(__file__).resolve().parents[1]


def session(validation_only=False):
    os.environ.setdefault("NV_RUNS", str(ROOT / "runs"))
    name = os.getenv("NV_RUN_ID", "final01")
    try:
        run = locate(name)
    except ValueError as exc:
        raise ValueError(
            f"Check run {name}. Restore final01 first with python -m scripts.restore_final."
        ) from exc
    cfg = checked(run)
    split = "val" if validation_only else os.getenv("NV_SPLIT", "val")
    if split not in ("val", "test"):
        raise ValueError("Choose val or test.")
    if name == "final01":
        if cfg["synthetic"] or not (run / "progress.json").exists():
            raise ValueError("Expected a restored final01 run.")
        if read(run / "progress.json")["status"] not in (
            "COMPLETED",
            "EARLY_STOPPED",
            "COMPLETO",
            "ARRESTO_ANTICIPATO",
        ):
            raise ValueError("Training is unfinished. Resume on Kaggle first.")
    if split == "test":
        if not (run / "freeze.json").exists() or read(run / "freeze.json") != protocol(run):
            raise ValueError("Test is closed. Review validation and freeze the protocol first.")
        require_evaluation(run, split)
    print(title(run), "|", split, "|", run)
    return run, split, cfg


def require_evaluation(run, split):
    out = run / split
    if not (out / "complete.json").exists():
        raise ValueError(
            f"No completed {split} evaluation. Run notebook 06 for validation. "
            "Test evaluation is a separate, explicit CLI step."
        )
    meta = read(out / "complete.json")
    if meta["best"] != sha(run / "checkpoints/best.pt") or meta["metrics_sha256"] != sha(
        out / "metrics.csv"
    ):
        raise ValueError("Evaluation and selected checkpoint do not match or metrics changed.")
    return out


def select_case(run, split, preferred=None):
    records = cohort(run, split)
    selected = os.getenv("NV_CASE") or preferred or records[0]["case_id"]
    for row in records:
        if row["case_id"] == selected:
            return row
    raise ValueError(f"Choose NV_CASE from the evaluated {split} cohort.")


def grid(records, fields, limit=12):
    records = list(records)

    def cell(value):
        if value is None or value == "":
            return "NA"
        try:
            if isinstance(value, float) or (isinstance(value, str) and "." in value):
                return f"{float(value):.4g}"
        except ValueError:
            pass
        return escape(str(value))

    head = "".join(f"<th>{escape(k.replace('_', ' '))}</th>" for k in fields)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell(r.get(k))}</td>" for k in fields) + "</tr>"
        for r in records[:limit]
    )
    note = f"<small>Showing {limit} of {len(records)} rows</small>" if len(records) > limit else ""
    return f"<div style='overflow:auto'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{note}</div>"


def show(records, fields, limit=12):
    display(HTML(grid(records, fields.split(), limit)))


def picture(path):
    display(Image(filename=str(path)))


def prediction_preview(run, row, folder):
    import matplotlib.pyplot as plt

    metadata = read(folder / "prediction.json")
    if metadata["regions_sha256"] != sha(folder / "pred_regions.nii.gz") or metadata[
        "checkpoint_sha256"
    ] != sha(run / "checkpoints/best.pt"):
        raise ValueError("Stale prediction.")
    image = nib.load(dataset_path(run) / row["image_path"])
    labels = nib.load(folder / "pred_regions.nii.gz")
    probability = nib.load(folder / "prob.nii.gz")
    from neurovision.data.geometry import same_grid

    for other in (labels, probability):
        same_grid(image, other)
    binary = np.asarray(labels.dataobj)
    counts = binary.any(-1).sum((0, 1))
    z = int(counts.argmax()) if counts.any() else image.shape[2] // 2
    plane = np.asarray(image.dataobj[:, :, z, 0]).T
    probs = np.asarray(probability.dataobj[:, :, z, :])
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), layout="constrained")
    for ax in axes:
        ax.imshow(plane, cmap="gray", origin="lower")
        ax.axis("off")
    axes[0].set_title(f"FLAIR · native z={z}")
    for i, key in enumerate(REGIONS):
        ax = axes[i + 1]
        layer = ax.imshow(probs[..., i].T, cmap="magma", vmin=0, vmax=1, origin="lower", alpha=0.72)
        mask = binary[:, :, z, i].T
        if mask.any() and not mask.all():
            ax.contour(mask, levels=[0.5], colors="#42efdc")
        ax.set_title(key)
    fig.colorbar(layer, ax=axes[1:].tolist(), label="Model probability", shrink=0.7)
    return finish(fig, folder / "inference_preview.png", run)


def error_preview(run, row, split):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from neurovision.evaluation.errors import error_map

    img, ref, pred = masks(run, row, split)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    flair = np.asarray(img.dataobj[..., 0])
    for key, ax, r, p in zip(REGIONS, axes, ref, pred, strict=True):
        errors = error_map(p, r)
        disagreement = (errors >= 2).sum((0, 1))
        z = (
            int(disagreement.argmax())
            if disagreement.any()
            else int(r.sum((0, 1)).argmax())
            if r.any()
            else flair.shape[2] // 2
        )
        ax.imshow(flair[:, :, z].T, origin="lower", cmap="gray")
        layer = np.ma.masked_equal(errors[:, :, z].T, 0)
        ax.imshow(
            layer,
            origin="lower",
            interpolation="nearest",
            alpha=0.8,
            vmin=1,
            vmax=3,
            cmap=ListedColormap(["#13bfb4", "#fc8b32", "#ac7af5"]),
        )
        ax.set_title(f"{key} · native z={z}")
        ax.axis("off")
    return finish(fig, run / split / row["case_id"] / "error_review.png", run)


def surface_preview(run, row, split):
    """Show sampled boundary points in scanner coordinates. The viewer uses full meshes."""
    import matplotlib.pyplot as plt
    from scipy.ndimage import binary_erosion

    img, ref, pred = masks(run, row, split)
    fig = plt.figure(figsize=(11, 5.6))
    fig.subplots_adjust(left=0.01, right=0.96, bottom=0.15, top=0.88, wspace=0.04)
    xyz = []
    panels = []
    for pos, (label, volumes) in enumerate([("Reference", ref), ("Prediction", pred)], 1):
        ax = fig.add_subplot(1, 2, pos, projection="3d")
        panels.append(ax)
        for key, mask, color in zip(
            REGIONS, volumes, ["#087d84", "#e69012", "#a04bb2"], strict=True
        ):
            pts = np.argwhere(mask & ~binary_erosion(mask))
            if len(pts):
                points = nib.affines.apply_affine(img.affine, pts[:: max(1, len(pts) // 5000)])
                xyz.append(points)
                ax.scatter(*points.T, s=1.5, alpha=0.45, color=color, label=key)
        ax.set(title=label, xlabel="R (mm)", ylabel="A (mm)", zlabel="S (mm)")
        if ax.collections:
            ax.legend(markerscale=4)
        else:
            ax.text2D(0.25, 0.6, "No positive voxels", transform=ax.transAxes)
    if xyz:
        points = np.vstack(xyz)
        center = (points.max(0) + points.min(0)) / 2
        half = max(1.0, float(np.ptp(points, axis=0).max()) * 0.55)
        for ax in panels:
            ax.set_box_aspect((1, 1, 1))
            for setter, mid in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], center, strict=True):
                setter(mid - half, mid + half)
    return finish(fig, run / split / row["case_id"] / "surface_review.png", run)


def report(run, split):
    """One offline HTML report for the requested split. Keep individual examples private."""
    out = require_evaluation(run, split)
    summarize(run, split)
    cfg = checked(run)
    data = read(run / "dataset.json")
    summary = rows(out / "summary.csv")
    primary = [
        r for r in summary if r["region"] == "WT" and r["metric"] in ("dice", "abs_error_ml")
    ]
    fields = "region metric n total mean ci_low ci_high median iqr".split()

    def figure(path, caption):
        image = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<figure><img alt="{caption}" src="data:image/png;base64,{image}"><figcaption>{caption}</figcaption></figure>'

    counts = data["counts"]
    cohort_text = " · ".join(f"{key} {int(counts[key])}" for key in ("train", "val", "test"))
    progress = run / "progress.json"
    training = ""
    if progress.exists():
        state = read(progress)
        training = (
            f"<p>{escape(state['status'])} · Last epoch {int(state['epoch'])}"
            f" · Selected epoch {int(state['best_epoch'])}</p>"
        )
    warning = ""
    decisions = run / "protocol_decisions.json"
    if decisions.exists() and (run / "overlap_audit/membership.csv").is_file():
        note = read(decisions)
        sizes = [len(cases) for cases in note["sensitivity_members"].values()]
        warning = (
            '<aside style="border-left:4px solid #aa5a0b;background:#fff2dc;padding:1em">'
            "<strong>Exploratory results · Cross-split image overlap</strong><br>"
            "Near-identical MRI volumes occur under different scan IDs across partitions. "
            "Patient independence is unverified. Bootstrap intervals use scan IDs. "
            f"The pre-test audit defined sensitivity cohorts of {sizes[0]} and {sizes[1]} scans. "
            "See protocol_decisions.json and overlap_audit/membership.csv.</aside>"
        )
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><title>NeuroVision | Internal review</title>
        <style>body{font:16px/1.5 system-ui;color:#162e45;max-width:1080px;margin:3em auto;padding:0 2em}
        h1,h2{color:#075c63}small,figcaption{color:#425a6b}img{width:100%}figure{margin:2em 0;break-inside:avoid}
        table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:.45em;text-align:right}
        th{background:#124554;color:white}tr:nth-child(even){background:#e8f4f4}
        code{overflow-wrap:anywhere}h2{margin-top:2em}</style><body>""",
        f"<strong>{escape(title(run))}</strong>",
        "<h1>NeuroVision · "
        + ("Internal test" if split == "test" else "Validation review")
        + "</h1>",
        warning,
        f"<p>Run {escape(run.name)} · {cohort_text} · {escape(data['grouping'])}</p>",
        training,
        f"<p>Threshold {cfg['inference']['threshold']} · Native image grid · One scan per recorded patient ID</p>",
        "<h2>Primary endpoints</h2>",
        grid(primary, fields),
        "<p>Absolute volume error is in mL. Intervals are 95% bootstrap intervals for the mean by recorded patient ID. "
        "Check valid counts before comparing regions.</p>",
        "<h2>Regional metrics</h2>",
        grid(summary, fields, 30),
        "<p>Blank values are unavailable. Both masks empty excludes Dice. Either empty excludes HD95.</p>",
        figure(run / "curves.png", "Training history and validation scores"),
        figure(out / "errors.png", "Patient-level error distributions"),
        figure(out / "examples.png", "Reference in cyan and prediction in orange on native FLAIR"),
    ]
    viewer = out / "viewer/index.json"
    if viewer.exists():
        from neurovision.provenance import identifier

        for item in read(viewer)["cases"]:
            cid = identifier(item["id"])
            preview = out / cid / "surface_review.png"
            if preview.is_file():
                parts.append(
                    figure(preview, f"{cid} · Sampled region boundaries in RAS millimetres")
                )
                break
    parts.append("<h2>Paired radiomics</h2>")
    if (out / "agreement.csv").exists():
        parts += [
            "<p>Differences are prediction minus reference. ICC uses absolute agreement. Unstable estimates require caution.</p>",
            grid(
                rows(out / "agreement.csv"),
                "region modality feature n total bias mae icc ci_low ci_high status".split(),
                30,
            ),
        ]
    else:
        parts.append("<p>Radiomics pending.</p>")
    parts.append("<h2>Atlas review</h2>")
    if (out / "atlas_qc.csv").exists():
        audit = rows(out / "atlas_qc.csv")
        parts.append(
            f"<p>Enabled cases: {sum(r['status'] == 'ok' for r in audit)} of {len(audit)}. "
            "See atlas_qc.csv for exclusions. Anatomical correspondence is approximate.</p>"
        )
    else:
        parts.append("<p>Atlas mapping pending.</p>")
    parts += [
        "<h2>Provenance</h2>",
        f"<p>Checkpoint SHA-256 <code>{sha(run / 'checkpoints/best.pt')}</code></p>",
        f"<p>Split SHA-256 <code>{sha(run / 'splits.csv')}</code></p>",
        "<p>Private research output. Internal results cannot establish external generalisation or clinical utility.</p></body></html>",
    ]
    path = out / "review.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
