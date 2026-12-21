"""Lossless voxel permutations and a reversible brain crop. No label interpolation."""

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform


def validate_grid(img):
    a = img.affine
    if not np.isfinite(a).all() or abs(np.linalg.det(a[:3, :3])) < 1e-10:
        raise ValueError("Invalid affine")
    if img.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("Only millimetre space is supported")
    q, s = img.get_qform(coded=True), img.get_sform(coded=True)
    if not q[1] and not s[1]:
        raise ValueError("No coded physical transform")
    if q[1] and s[1] and not np.allclose(q[0], s[0], atol=1e-3):
        raise ValueError("Conflicting qform/sform")
    if not np.allclose(nib.affines.voxel_sizes(a), img.header.get_zooms()[:3], atol=1e-3):
        raise ValueError("Inconsistent spacing")


def same_grid(img, other):
    if img.shape[:3] != other.shape[:3] or not np.allclose(img.affine, other.affine, atol=1e-4):
        raise ValueError("Grid mismatch")


def save_like(img, array, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    header = img.header.copy()
    header.set_data_dtype(array.dtype)
    header.set_xyzt_units("mm")
    obj = nib.Nifti1Image(array, img.affine, header)
    obj.set_sform(img.affine, code=img.get_sform(coded=True)[1] or 2)
    nib.save(obj, out)
    restored = nib.load(out)
    same_grid(img, restored)
    if restored.shape != array.shape:
        raise ValueError("Export shape mismatch")


def geometry(x, affine, patch, margin):
    native = io_orientation(affine)
    ras = axcodes2ornt(("R", "A", "S"))
    forward = ornt_transform(native, ras)
    mask = apply_orientation(np.any(x != 0, axis=-1), forward)
    if not mask.any():
        raise ValueError("No MRI foreground")
    bounds = []
    for axis in range(3):
        indices = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        bounds.append(
            [max(0, int(indices[0]) - margin), min(mask.shape[axis], int(indices[-1]) + margin + 1)]
        )
    need = np.maximum(0, np.array(patch) - np.diff(bounds, axis=1).ravel())
    geo = dict(
        shape=list(x.shape[:3]),
        affine=affine.tolist(),
        ras_shape=list(mask.shape),
        forward=forward.tolist(),
        inverse=ornt_transform(ras, native).tolist(),
        bounds=bounds,
        pad=np.stack([need // 2, need - need // 2], axis=1).tolist(),
    )
    if not np.array_equal(
        invert(transform(mask_native := np.any(x != 0, axis=-1), geo), geo), mask_native
    ):
        raise ValueError("Geometry round-trip failed")
    return geo


def transform(array, geo):
    cropped = apply_orientation(array, np.array(geo["forward"]))[
        tuple(slice(*b) for b in geo["bounds"])
    ]
    return np.pad(cropped, geo["pad"] + [[0, 0]] * (array.ndim - 3))


def invert(array, geo):
    unpad = tuple(slice(low, -high or None) for low, high in geo["pad"])
    out = np.zeros((*geo["ras_shape"], *array.shape[3:]), dtype=array.dtype)
    out[tuple(slice(*b) for b in geo["bounds"])] = array[unpad]
    return apply_orientation(out, np.array(geo["inverse"]))
