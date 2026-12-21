import nibabel as nib
import numpy as np
from torch.utils.data import Dataset

from ..config import cases, dataset_path
from ..evaluation.regions import regions
from ..provenance import read
from .geometry import transform
from .transforms import normalize, patch_sample


def load_case(run, row, labels=False):
    root = dataset_path(run)
    img = nib.load(root / row["image_path"])
    geo = read(run / "geometry" / (row["case_id"] + ".json"))
    if list(img.shape[:3]) != geo["shape"] or not np.allclose(img.affine, geo["affine"]):
        raise ValueError("MRI geometry changed")
    raw = transform(img.get_fdata(dtype=np.float32), geo)
    x = np.moveaxis(normalize(raw), -1, 0)
    if not labels:
        return img, geo, x
    label = nib.load(root / row["label_path"])
    y = regions(transform(np.asanyarray(label.dataobj), geo))
    return x, y, np.any(raw != 0, axis=-1)


class Patches(Dataset):
    def __init__(self, run, cfg, epoch):
        self.run, self.cfg, self.epoch = run, cfg, epoch
        self.rows = cases(run, "train")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rng = np.random.default_rng([self.cfg["seed"], self.epoch, index])
        case = load_case(self.run, self.rows[index], labels=True)
        return tuple(
            np.stack(items)
            for items in zip(
                *[patch_sample(*case, self.cfg, rng) for _ in range(self.cfg["crops_per_case"])],
                strict=False,
            )
        )
