import numpy as np

from ..config import checked
from ..data.transforms import normalize
from ..evaluation.evaluate import cohort, masks
from ..evaluation.metrics import voxel_ml
from ..evaluation.regions import MODALITIES, REGIONS
from ..provenance import table, write
from .agreement import agreement

UNITS = dict(
    VoxelVolume="mL",
    MeshVolume="mm3",
    SurfaceArea="mm2",
    Mean="z",
    Median="z",
    Variance="z2",
    Entropy="bits",
    JointEntropy="bits",
    Contrast="bins2",
)


def physical(data, affine):
    import SimpleITK as sitk

    lps = np.diag([-1, -1, 1, 1]) @ affine
    spacing = np.linalg.norm(lps[:3, :3], axis=0)
    direction = lps[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise ValueError("Sheared grid is unsupported for radiomics")
    image = sitk.GetImageFromArray(np.ascontiguousarray(data.T))
    image.SetSpacing(spacing.tolist())
    image.SetOrigin(lps[:3, 3].tolist())
    image.SetDirection(direction.ravel().tolist())
    return image


def extract(extractor, values, mask, affine, params):
    result, reason = {}, ""
    if not mask.any():
        reason = "absent"
    elif mask.sum() < 2 or sum(np.ptp(np.argwhere(mask), axis=0) > 0) < 2:
        reason = "too small"
    else:
        try:
            image = physical(values, affine)
            roi = physical(mask.astype("uint8"), affine)
            result = extractor.execute(image, roi)
        except (ValueError, RuntimeError, IndexError) as error:
            reason = str(error)
    yield "VoxelVolume", float(mask.sum() * voxel_ml(affine)), ""
    for group, names in params["features"].items():
        for name in names:
            value = float(result.get(f"original_{group}_{name}", np.nan))
            if np.isfinite(value):
                yield name, value, ""
            else:
                yield name, None, reason or "non-finite or missing feature"


def analyze(run, split):
    import radiomics
    import SimpleITK as sitk
    from radiomics.featureextractor import RadiomicsFeatureExtractor

    cfg = checked(run)
    params = cfg["radiomics"]
    ext = RadiomicsFeatureExtractor(**params["settings"])
    ext.disableAllFeatures()
    ext.enableFeaturesByName(**params["features"])
    features = []
    out = run / split
    write(
        out / "radiomics.json",
        dict(
            version=radiomics.__version__,
            simpleitk=sitk.Version_VersionString(),
            settings=params,
            synthetic=cfg["synthetic"],
        ),
    )
    for row in cohort(run, split):
        img, ref, pred = masks(run, row, split)
        data = normalize(img.get_fdata(dtype=np.float32))
        for region, mod in params["pairs"].items():
            values = data[..., MODALITIES.index(mod)]
            for src, seg in [("reference", ref), ("prediction", pred)]:
                roi = seg[REGIONS.index(region)]
                levels = len(np.unique(np.floor(values[roi] / params["settings"]["binWidth"])))
                for key, val, reason in extract(ext, values, roi, img.affine, params):
                    features.append(
                        dict(
                            case_id=row["case_id"],
                            region=region,
                            modality=mod,
                            mask_source=src,
                            feature=key,
                            value=val,
                            unit=UNITS.get(key, "1"),
                            status="NA" if reason else "ok",
                            reason=reason,
                            gray_levels=levels,
                            synthetic=cfg["synthetic"],
                        )
                    )
    table(out / "features_long.csv", features)
    agreement(out, features, cfg["seed"], cfg["synthetic"])
    if not any(r["feature"] == "MeshVolume" and r["value"] is not None for r in features):
        raise ValueError("No valid radiomic ROI. Inspect features_long.csv")
