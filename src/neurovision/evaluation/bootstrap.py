from collections import Counter

import numpy as np

from .regions import REGIONS


def summary(data, seed=0):
    patients = sorted(set(r["patient_id"] for r in data))
    draws = np.random.default_rng(seed).integers(0, len(patients), (1000, len(patients)))
    for region in REGIONS:
        subset = sorted([r for r in data if r["region"] == region], key=lambda r: r["patient_id"])
        if [r["patient_id"] for r in subset] != patients:
            raise ValueError("Expected one case per evaluated patient")
        for key in [
            "dice",
            "abs_error_ml",
            "hd95_mm",
            "precision",
            "recall",
            "delta_ml",
            "error_pct",
        ]:
            values = np.array(
                [float(r[key]) if r[key] not in ("", None) else np.nan for r in subset]
            )
            valid = np.isfinite(values)
            row = dict(
                region=region,
                metric=key,
                n=valid.sum(),
                total=len(values),
                excluded=dict(
                    Counter(r["status"] for r, v in zip(subset, valid, strict=False) if not v)
                ),
            )
            if valid.any():
                samples = values[draws]
                lengths = np.isfinite(samples).sum(1)
                means = np.nansum(samples, axis=1)[lengths > 0] / lengths[lengths > 0]
                low, high = np.percentile(means, [2.5, 97.5])
                q1, med, q3 = np.percentile(values[valid], [25, 50, 75])
                row.update(
                    mean=values[valid].mean(),
                    median=med,
                    q1=q1,
                    q3=q3,
                    iqr=q3 - q1,
                    ci_low=low,
                    ci_high=high,
                    valid_draws=len(means),
                )
            yield row
