import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference

from ..config import cases, checked
from ..data.dataset import load_case
from ..data.geometry import geometry, invert, save_like, transform, validate_grid
from ..data.transforms import normalize
from ..evaluation.regions import REGIONS, exclusive
from ..models.unet3d import build
from ..provenance import identifier, read, sha, write
from .checkpoints import load


def device_for(request="auto"):
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Enable a GPU in Kaggle Settings.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if request == "auto" else request
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device


def autocast(device):
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device, dtype=dtype, enabled=device == "cuda")


@torch.inference_mode()
def predict(model, run, row, cfg, device):
    model.eval()
    if "external" in row:
        img = nib.load(row["external"])
        validate_grid(img)
        if len(img.shape) != 4 or img.shape[-1] != 4 or img.header.get_xyzt_units()[0] != "mm":
            raise ValueError("Provide a Task01-compatible XYZ4 image in mm")
        raw = img.get_fdata(dtype=np.float32)
        geo = geometry(raw, img.affine, cfg["patch"], cfg["margin"])
        x = np.moveaxis(normalize(transform(raw, geo)), -1, 0)
        write(run / "external" / row["case_id"] / "geometry.json", geo)
    else:
        img, geo, x = load_case(run, row)
    infer = cfg["inference"]
    with autocast(device):
        logits = sliding_window_inference(
            torch.from_numpy(x[None]),
            tuple(cfg["patch"]),
            1,
            model,
            overlap=infer["overlap"],
            mode=infer["blend"],
            sw_device=device,
            device="cpu",
        )
    probs = logits[0].float().sigmoid().numpy()
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite probabilities")
    native = invert(np.moveaxis(probs, 0, -1), geo)
    return img, native, np.moveaxis(native > infer["threshold"], -1, 0)


def best_model(run, cfg, device):
    model = build(cfg)
    model.load_state_dict(load(run, "best.pt")["model"])
    return model.to(device).eval()


def export_prediction(run, row, model, cfg, device, split, checkpoint_sha):
    folder = run / split / identifier(row["case_id"])
    img, prob, pred = predict(model, run, row, cfg, device)
    labels, violations = exclusive(pred)
    save_like(img, prob, folder / "prob.nii.gz")
    save_like(img, np.moveaxis(pred.astype("uint8"), 0, -1), folder / "pred_regions.nii.gz")
    save_like(img, labels, folder / "pred_labels.nii.gz")
    write(
        folder / "prediction.json",
        dict(
            version="0.1.0",
            affine=img.affine.tolist(),
            units="mm",
            order=REGIONS,
            threshold=cfg["inference"]["threshold"],
            checkpoint_sha256=checkpoint_sha,
            violations=violations,
            synthetic=cfg["synthetic"],
            regions_sha256=sha(folder / "pred_regions.nii.gz"),
        ),
    )
    return img, pred


def infer(run, case, device="auto", image=None):
    cfg = checked(run)
    device = device_for(device)
    model = best_model(run, cfg, device)
    if image is not None:
        checksum = sha(image)
        if checksum in {r["checksum"] for r in cases(run, "test")}:
            raise ValueError("Test requires frozen evaluation")
        cid = identifier(image.name.split(".nii")[0])
        folder = run / "external" / cid
        folder.mkdir(parents=True, exist_ok=False)
        write(folder / "input.json", dict(sha256=checksum, synthetic=cfg["synthetic"]))
        export_prediction(
            run,
            {"case_id": cid, "external": image},
            model,
            cfg,
            device,
            "external",
            sha(run / "checkpoints/best.pt"),
        )
        return folder
    for split in ("val", "train"):
        for row in cases(run, split):
            if row["case_id"] == case:
                digest = sha(run / "checkpoints/best.pt")
                folder = run / split / case
                if (folder / "prediction.json").exists():
                    if read(folder / "prediction.json")["checkpoint_sha256"] != digest:
                        raise ValueError("Re-evaluate validation with current checkpoint")
                    return folder
                export_prediction(run, row, model, cfg, device, split, digest)
                return folder
    raise ValueError("Select a training or validation case. Test requires frozen evaluation.")
