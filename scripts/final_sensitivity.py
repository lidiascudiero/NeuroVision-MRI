"""Summarize saved final01 predictions and paired measurements. No inference."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from neurovision.analysis.agreement import agreement
from neurovision.config import checked
from neurovision.evaluation.bootstrap import summary
from neurovision.evaluation.evaluate import protocol
from neurovision.provenance import read, rows, sha, table, write


def groups(run):
    frozen = read(run / "pretest_hashes.json")
    if any(sha(run / k) != v for k, v in frozen.items()):
        raise ValueError("Frozen record mismatch")
    if read(run / "freeze.json") != protocol(run):
        raise ValueError("Frozen protocol mismatch")
    decisions = read(run / "protocol_decisions.json")
    for path in ["overlap_audit/membership.csv", "overlap_audit/pairs.csv"]:
        orig = Path("runs/real/final01") / path
        if sha(run / path) != decisions["files_sha256"][orig.as_posix()]:
            raise ValueError("Frozen membership mismatch")
    test = run / "test"
    complete = read(test / "complete.json")
    if (
        complete["metrics_sha256"] != sha(test / "metrics.csv")
        or complete["best"] != read(run / "freeze.json")["best"]
    ):
        raise ValueError("Stale test")
    base = {r["case_id"] for r in rows(run / "splits.csv") if r["split"] == "test"}
    a, b = [set(decisions["sensitivity_members"][k]) for k in ("near_duplicate", "possible_repeat")]
    c = {
        r["case_id"]
        for r in rows(run / "overlap_audit/supplementary_groups.csv")
        if r["exploratory_keep"] == "True"
    }
    if not (c <= b <= a <= base and tuple(map(len, (base, a, b, c))) == (72, 44, 36, 29)):
        raise ValueError("Unexpected final01 cohorts")
    return {"all": base, "A": a, "B": b, "C_posthoc": c, "near_overlap": base - a}


def counts(data):
    et = [r for r in data if r["region"] == "ET"]
    wt = [r for r in data if r["region"] == "WT"]
    groups = {}
    for key, keep in [
        ("absent", lambda x: x == 0),
        ("under_1", lambda x: 0 < x < 1),
        ("at_least_1", lambda x: x >= 1),
    ]:
        group = [r for r in et if keep(float(r["ref_ml"]))]
        valid = [float(r["dice"]) for r in group if r["dice"]]
        groups[key] = dict(
            n=len(group),
            status=dict(Counter(r["status"] for r in group)),
            valid_dice=len(valid),
            mean_dice=np.mean(valid) if valid else None,
        )
    return dict(
        cases=len(wt),
        ET_reference_ml=groups,
        status=dict(Counter(r["region"] + "_" + r["status"] for r in data)),
        WT_over=sum(float(r["delta_ml"]) > 0 for r in wt),
        WT_under=sum(float(r["delta_ml"]) < 0 for r in wt),
    )


def summarize_saved(run, paired=False):
    cfg = checked(run)
    out = run / "test"
    audit = out / "sensitivity"
    audit.mkdir(exist_ok=True)
    data = rows(out / "metrics.csv")
    if len(data) != 216 or any(r["split"] != "test" or r["synthetic"] != "False" for r in data):
        raise ValueError("Expected 216 regional measurements from the real test")
    cohorts = groups(run)
    if paired:
        import matplotlib

        matplotlib.use("Agg")
        features = rows(out / "features_long.csv")
        if len(features) != 2880 or any(r["synthetic"] != "False" for r in features):
            raise ValueError("Missing or invalid radiomics")
        for r in features:
            r["value"] = float(r["value"]) if r["value"] else None
    profiles = {}
    aggregate = []
    agreements = []
    for name, ids in cohorts.items():
        dest = audit / name
        dest.mkdir(exist_ok=True)
        subset = [r for r in data if r["case_id"] in ids]
        if len(subset) != 3 * len(ids):
            raise ValueError(name)
        profiles[name] = counts(subset)
        table(dest / "metrics.csv", subset)
        metrics = list(summary(subset, cfg["seed"]))
        table(dest / "summary.csv", metrics)
        if name == "all" and sha(dest / "summary.csv") != sha(out / "summary.csv"):
            raise ValueError("Published summary mismatch")
        aggregate.extend(dict(cohort=name, **m) for m in metrics)
        if paired:
            if name == "all":
                comparisons = rows(out / "agreement.csv")
            else:
                selected = [r for r in features if r["case_id"] in ids]
                if len(selected) != len(ids) * 40:
                    raise ValueError("Pair count")
                agreement(dest, selected, cfg["seed"], False)
                comparisons = rows(dest / "agreement.csv")
            if len(comparisons) != 20:
                raise ValueError("Expected 20 comparisons")
            for r in comparisons:
                if r["feature"] == "VoxelVolume":
                    mae = next(
                        x["mean"]
                        for x in metrics
                        if x["region"] == r["region"] and x["metric"] == "abs_error_ml"
                    )
                    if not np.isclose(float(r["mae"]), mae):
                        raise ValueError("Volume mismatch")
            agreements.extend(dict(cohort=name, **r) for r in comparisons)
        print(
            name,
            len(ids),
            [
                (r["region"], r["metric"], round(r["mean"], 4))
                for r in metrics
                if r["metric"] in ("dice", "abs_error_ml")
            ],
        )
    table(audit / "summary.csv", aggregate)
    if paired:
        table(audit / "agreement.csv", agreements)
    write(audit / "counts.json", profiles)
    table(
        audit / "membership.csv",
        [
            dict(case_id=k, **{n: k in v for n, v in cohorts.items()})
            for k in sorted(cohorts["all"])
        ],
    )
    violations = [
        dict(case_id=k, **read(out / k / "prediction.json")["violations"])
        for k in sorted(cohorts["all"])
    ]
    table(audit / "nesting.csv", violations)
    write(
        audit / "definitions.json",
        dict(
            all="Original 72 test IDs. Exploratory due to image overlap.",
            A="Pre-test sensitivity. Exclude near matches across partitions and collapse within-test groups.",
            B="Pre-test sensitivity. Also group possible repeats using intensity similarities.",
            C_posthoc="After freeze, extra audit of FLAIR nonzero support. Screen Dice >=0.985 sampled, flag >=0.995 full and combine with B using connected components. No evidence of independence.",
            near_overlap="Descriptive complement of A. Includes training and validation overlap.",
            sampling="1000 resamples of scan IDs for mean intervals. Sensitivity groups use one retained scan per image cluster. No refit or new inference.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paired", action="store_true", help="Include radiomic agreement after notebook 08."
    )
    summarize_saved(Path("runs/real/final01"), parser.parse_args().paired)
