from collections import Counter, defaultdict

import numpy as np

from ..provenance import BANNER, rows, table


def icc(a, b):
    """Two-way absolute agreement for one measurement, last axis subjects."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    n = x.shape[-1]
    if n < 2:
        return np.nan
    ms_subject = 2 * np.var((x + y) / 2, axis=-1, ddof=1)
    ms_method = n * np.mean(x - y, axis=-1) ** 2 / 2
    ms_error = np.var(x - y, axis=-1, ddof=1) / 2
    denominator = ms_subject + ms_error + 2 * (ms_method - ms_error) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, (ms_subject - ms_error) / denominator, np.nan)


def agreement(out, features, seed, synthetic):
    import matplotlib.pyplot as plt

    groups = defaultdict(lambda: defaultdict(dict))
    metrics = {(r["case_id"], r["region"]): r for r in rows(out / "metrics.csv")}
    for r in features:
        key = r["region"], r["modality"], r["feature"]
        groups[key][r["case_id"]][r["mask_source"]] = r["value"]
    stats, paired = [], []
    for key, all_cases in groups.items():
        region, modality, feature = key
        base = dict(region=region, modality=modality, feature=feature, synthetic=synthetic)
        pairs = [
            (k, p["reference"], p["prediction"])
            for k, p in all_cases.items()
            if all(v is not None for v in p.values()) and len(p) == 2
        ]
        n = len(pairs)
        info = dict(**base, n=n, total=len(all_cases), status="undefined")
        stats.append(info)
        if not n:
            continue
        _, a, b = zip(*pairs, strict=False)
        a, b = np.array(a), np.array(b)
        x, d = (a + b) / 2, b - a
        for (cid, _, _), diff in zip(pairs, d, strict=False):
            m = metrics[(cid, region)]
            paired.append(
                dict(
                    **base,
                    case_id=cid,
                    abs_difference=abs(diff),
                    difference=diff,
                    **{k: m[k] for k in ("dice", "ref_ml", "hd95_mm")},
                )
            )
        info.update(mae=np.mean(abs(d)), bias=d.mean())
        if n > 1:
            low, high = d.mean() + np.array([-1, 1]) * 1.96 * d.std(ddof=1)
            info.update(loa_low=low, loa_high=high)
            value = icc(a, b)
            idx = np.random.default_rng(seed).integers(0, n, (1000, n))
            boots = icc(a[idx], b[idx])
            valid = boots[np.isfinite(boots)]
            if np.isfinite(value) and len(valid):
                lower, upper = np.percentile(valid, [2.5, 97.5])
                info.update(
                    icc=float(value),
                    ci_low=lower,
                    ci_high=upper,
                    valid_draws=len(valid),
                    status="unstable" if n < 10 or len(valid) < 950 else "ok",
                )
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        ax.scatter(x, d, color="#007d78")
        for label in ["bias", "loa_low", "loa_high"]:
            if label in info:
                ax.axhline(info[label], color="#6f3a98", ls="-" if label == "bias" else "--")
        ax.set(xlabel="Pair mean", ylabel="Prediction − reference", title=" / ".join(key))
        if synthetic:
            fig.suptitle(BANNER, fontsize=9)
        (out / "agreement").mkdir(exist_ok=True)
        fig.savefig(out / "agreement" / ("_".join(key) + ".png"))
        plt.close(fig)
    table(out / "agreement.csv", stats)
    if paired:
        table(out / "paired_errors.csv", paired)
    counts = Counter(
        (
            r["region"],
            r["feature"],
            r["mask_source"],
            r["reason"],
            metrics[(r["case_id"], r["region"])]["ref_ml"]
            and float(metrics[(r["case_id"], r["region"])]["ref_ml"]) < 1,
        )
        for r in features
    )
    table(
        out / "feature_counts.csv",
        [
            dict(region=k[0], feature=k[1], method=k[2], reason=k[3], ref_under_1ml=k[4], n=v)
            for k, v in counts.items()
        ],
    )
