"""Rebuild the final tables from the two published trial series (no retraining)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REGIME = ["model", "dataset", "epsilon", "ratio"]
ARM = REGIME + ["arm"]
SPLIT = ARM + ["split_id"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_trials(model):
    if model == "mlp":
        df = pd.read_parquet(RESULTS / "author2_mlp_repeats/trials.parquet")
    else:
        df = pd.read_csv(RESULTS / "author2_robustness/trials.csv")
        df = df.rename(columns={"repeat": "model_repeat"})
        df["model"] = "lr"
        df["calibration_repeat"] = 0

    require(len(df) == {"lr": 8100, "mlp": 74700}[model], "Unexpected trial count")
    keys = REGIME + ["strategy", "method", "split_id", "model_repeat", "calibration_repeat"]
    require(not df.duplicated(keys).any(), "Duplicate trial")
    negatives = df.n_test - df.n_positive
    require(df.FN.between(0, df.n_positive).all() and df.FP.between(0, negatives).all(),
            "Invalid confusion counts")
    require((df.cost == df.ratio * df.FN + df.FP).all(), "Cost mismatch")
    approval = 100 * (negatives - df.FP + df.FN) / df.n_test
    if model == "mlp":
        np.testing.assert_allclose(df.approval_pct, approval, atol=1e-10)
    df["approval_pct"] = approval
    df["approve_all"] = df.ratio * df.n_positive
    df["reject_all"] = negatives
    prefix = df.strategy.map({"reuse": "reuse_", "separate_split": "split_", "no_calib": ""})
    require(prefix.notna().all(), "Unknown strategy")
    df["arm"] = (prefix + df.method).where(df.strategy != "no_calib", "baseline")
    return df


def aggregate(trials):
    metrics = ["cost", "approval_pct", "approve_all", "reject_all", "n_test", "FN", "FP"]
    grouped = trials.groupby(SPLIT + ["model_repeat"])
    sizes = grouped.size().reset_index(name="n")
    expected = np.where((sizes.model == "mlp") & ~sizes.arm.isin(["baseline", "reuse_raw", "split_raw"]), 10, 1)
    require((sizes.n == expected).all(), "Incomplete calibration repeats")
    means = grouped[metrics].mean().reset_index()
    require((means.groupby(SPLIT).size() == 10).all(), "Incomplete training repeats")
    splits = means.groupby(SPLIT)[metrics].mean().reset_index()
    require((splits.groupby(ARM).size() == 5).all(), "Incomplete splits")
    baseline = splits.loc[splits.arm == "baseline", REGIME + ["split_id", "cost"]]
    splits = splits.merge(baseline.rename(columns={"cost": "baseline"}), on=REGIME + ["split_id"],
                          validate="many_to_one")
    benchmark = splits[["baseline", "approve_all", "reject_all"]].min(axis=1)
    splits["gain_per_1000"] = 1000 * (benchmark - splits.cost) / splits.n_test
    splits["strict_win"] = splits.gain_per_1000 > 1e-9
    overall = splits.groupby(ARM).agg(
        mean_cost=("cost", "mean"), mean_FN=("FN", "mean"), mean_FP=("FP", "mean"),
        approval_pct=("approval_pct", "mean"), mean_gain_per_1000=("gain_per_1000", "mean"),
        worst_split_gain_per_1000=("gain_per_1000", "min"), wins_of_5=("strict_win", "sum"),
    ).reset_index()
    return splits, overall


def main():
    trials = pd.concat([read_trials("lr"), read_trials("mlp")], ignore_index=True)
    splits, overall = aggregate(trials)
    published = pd.read_csv(RESULTS / "tables/economics_repeated_models.csv").set_index(ARM)
    rebuilt = overall.set_index(ARM)
    require(len(rebuilt) == len(published) == 360 and rebuilt.index.difference(published.index).empty,
            "Incomplete comparison grid")
    columns = ["mean_cost", "mean_FN", "mean_FP", "approval_pct"]
    np.testing.assert_allclose(rebuilt[columns], published.loc[rebuilt.index, columns], rtol=0, atol=1e-8)
    output = RESULTS / "final"
    output.mkdir(exist_ok=True)
    for name, table in [("by_split", splits), ("by_regime", overall)]:
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.8f")
    methods = ["shift", "direct", "direct_joint"]
    selected = overall[overall.arm.isin([f"{s}_{m}" for s in ["split", "reuse"] for m in methods])]
    counts = selected.assign(all_five=selected.wins_of_5 == 5).groupby(["model", "arm"]).agg(
        regimes=("all_five", "size"), wins_all_five=("all_five", "sum")
    )
    counts.to_csv(output / "robust_wins.csv")
    print(f"Verified {len(trials)} trial rows, {len(splits)} split means and {len(overall)} overall means.")
    print(counts.to_string())


if __name__ == "__main__":
    main()
