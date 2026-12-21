import numpy as np
from nibabel.affines import apply_affine
from skimage.measure import marching_cubes


def mesh(mask, affine, path):
    if not mask.any():
        return False
    points, faces, _, _ = marching_cubes(np.pad(mask.astype("uint8"), 1), level=0.5)
    points = apply_affine(affine, points - 1).astype("<f4")
    triangles = np.empty(len(faces), dtype=[("size", "u1"), ("face", "<i4", (3,))])
    triangles["size"] = 3
    triangles["face"] = faces
    with path.open("wb") as stream:
        stream.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
                f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
            ).encode()
        )
        stream.write(points.tobytes())
        stream.write(triangles.tobytes())
    return True
