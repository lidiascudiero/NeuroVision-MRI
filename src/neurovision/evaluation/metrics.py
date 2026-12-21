import numpy as np
from nibabel.affines import apply_affine
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def hd95(pred, ref, affine):
    def surface(mask):
        points = np.argwhere(mask & ~binary_erosion(mask))
        return apply_affine(affine, points)

    a, b = surface(pred), surface(ref)
    return float(max(np.percentile(cKDTree(x).query(y)[0], 95) for x, y in [(a, b), (b, a)]))


def voxel_ml(affine):
    return abs(np.linalg.det(affine[:3, :3])) / 1000


def measure(pred, ref, affine):
    pred, ref = pred.astype(bool), ref.astype(bool)
    n, m = int(pred.sum()), int(ref.sum())
    tp = int((pred & ref).sum())
    status = ("present" if m else "false_positive") if n else ("missed" if m else "both_empty")
    scale = voxel_ml(affine)
    return dict(
        tp=tp,
        fp=n - tp,
        fn=m - tp,
        dice=2 * tp / (n + m) if n + m else None,
        hd95_mm=hd95(pred, ref, affine) if n and m else None,
        precision=tp / n if n else None,
        recall=tp / m if m else None,
        ref_ml=m * scale,
        pred_ml=n * scale,
        delta_ml=(n - m) * scale,
        abs_error_ml=abs(n - m) * scale,
        error_pct=100 * (n - m) / m if m else None,
        status=status,
    )
