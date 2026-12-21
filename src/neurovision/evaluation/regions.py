import numpy as np

REGIONS = ("WT", "TC", "ET")
MODALITIES = ("FLAIR", "T1", "T1gd", "T2")


def regions(label):
    if not np.isin(label, [0, 1, 2, 3]).all():
        raise ValueError("Unexpected Task01 label")
    return np.stack([label > 0, label >= 2, label == 3])


def exclusive(pred):
    wt, tc, et = pred.astype(bool)
    violations = {"ET_outside_TC": int((et & ~tc).sum()), "TC_outside_WT": int((tc & ~wt).sum())}
    return np.where(et, 3, np.where(tc, 2, wt)).astype("uint8"), violations
