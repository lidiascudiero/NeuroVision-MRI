"""Generated fixtures. Never mix with Task01 data."""

import nibabel as nib
import numpy as np

from ..provenance import BANNER, write


def phantom(root, count=12):
    root.mkdir(parents=True, exist_ok=False)
    print(BANNER)
    metadata = dict(
        name="SYNTHETIC",
        synthetic=True,
        numTraining=count,
        training=[],
        modality=dict(enumerate(["FLAIR", "T1w", "t1gd", "T2w"])),
        labels=dict(enumerate(["background", "edema", "non-enhancing tumor", "enhancing tumour"])),
    )
    rng = np.random.default_rng(42)
    x, y, z = np.indices((24, 22, 18))
    brain = ((x - 12) / 10) ** 2 + ((y - 11) / 9) ** 2 + ((z - 9) / 7) ** 2 < 1
    affine = np.array([[-1.0, 0, 0, 12], [0, 1, 0, -11], [0, 0, 1, -9], [0, 0, 0, 1]])
    for i in range(count):
        radius = np.sqrt((x - (7 + i % 3)) ** 2 + (y - 10 - i % 2) ** 2 + (z - 9) ** 2)
        lab = ((radius < 4).astype("uint8") + (radius < 3) + ((radius < 2) & (i % 4 != 0))) * brain
        data = np.stack(
            [
                (rng.normal(100, 8, x.shape) + x * 0.5 + lab * (20 + 6 * c)) * brain
                for c in range(4)
            ],
            axis=-1,
        ).astype("float32")
        paths = {}
        for key, sub, arr in [("image", "imagesTr", data), ("label", "labelsTr", lab)]:
            name = f"{sub}/SYN_{i:03}.nii.gz"
            paths[key] = "./" + name
            (root / sub).mkdir(exist_ok=True)
            img = nib.Nifti1Image(arr, affine)
            img.header.set_xyzt_units("mm")
            nib.save(img, root / name)
        metadata["training"].append(paths)
    write(root / "dataset.json", metadata)
    return root
