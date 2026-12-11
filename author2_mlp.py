"""Cross-evaluation on saved MLP logits. Run python author2_mlp.py from the repository."""
import hashlib
import math
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from opacus.accountants import PRVAccountant
from opacus.optimizers import DPOptimizer
from opacus.utils.uniform_sampler import UniformWithReplacementSampler
from scipy.special import expit

import common as c
from author2_robustness import GRID, RATIOS, REPEATS, class_scores, draw, errors, seed_for

OUT = c.ROOT / "results" / "author2_mlp"
GROUP = ["dataset", "epsilon", "ratio"]


def calibration_seed(run_id, dimensions):
    key = f"author2/{run_id}/{dimensions}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


@lru_cache(maxsize=128)
def prv_cost(history, delta):
    accountant = PRVAccountant()
    accountant.history = list(history)
    return float(accountant.get_epsilon(delta=delta))


def verify_mlp(meta):
    base = ((meta["sigma_model"], meta["q_model"], meta["steps_model"]),)
    cal = ((meta["sigma_cal"], c.CAL_Q, c.CAL_STEPS),)
    delta = meta["delta"]
    if meta["strategy"] == "reuse":
        total = prv_cost(base + cal, delta)
    elif meta["strategy"] == "separate_split":
        total = max(prv_cost(base, delta), prv_cost(cal, delta))
    else:
        total = prv_cost(base, delta)
    if not math.isfinite(total) or total > meta["target_epsilon"] + 1e-8:
        raise ValueError(f"PRV: ������ ��������, �������� {total}")
    return total


def calibrate_mlp(z, y, sigma, seed, dimensions=1):
    scores = torch.as_tensor(np.clip(z, -c.LOGIT_CLIP_B, c.LOGIT_CLIP_B), dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32)
    parameter = torch.nn.Parameter(torch.tensor([0.] if dimensions == 1 else [1., 0.]))
    sampler = UniformWithReplacementSampler(
        num_samples=len(y), sample_rate=c.CAL_Q, steps=c.CAL_STEPS,
        generator=torch.Generator().manual_seed(seed))
    optimizer = DPOptimizer(
        optimizer=torch.optim.Adam([parameter], lr=0.05), noise_multiplier=sigma,
        max_grad_norm=1.0, expected_batch_size=int(c.CAL_Q * len(y)),
        generator=torch.Generator().manual_seed(seed + 2**32 + 17))
    with torch.no_grad():
        for indices in sampler:
            optimizer.zero_grad()
            x = scores[indices]
            a = parameter[0] if dimensions == 2 else 1.0
            residual = torch.sigmoid(a * x + parameter[-1]) - labels[indices]
            if dimensions == 1:
                parameter.grad_sample = residual[:, None]
            else:
                parameter.grad_sample = torch.stack((x * residual, residual), dim=1)
            optimizer.step()
    a = max(float(parameter[0].detach()), 0.1) if dimensions == 2 else 1.0
    return a, float(parameter[-1].detach())


def select_boundaries(frame, meta, run_id):
    """Only train_cal or train_full can enter selection. Each method is a separate release."""
    if meta["strategy"] == "no_calib":
        return []
    reuse = meta["strategy"] == "reuse"
    calibration = frame[frame.role == ("train_full" if reuse else "train_cal")]
    z, y = calibration.logit.to_numpy(), calibration.y_true.to_numpy()
    scores = class_scores(z, y)
    eps = meta["target_epsilon"]
    base = ((meta["sigma_model"], meta["q_model"], meta["steps_model"]),)
    spent = prv_cost(base, meta["delta"])
    assert abs(spent - meta["eps_model"]) < 1e-6
    # For pure DP exponential selection on reused data use basic sequential composition.
    # The reserved PRV calibration epsilon cannot simply be reassigned to this mechanism.
    remaining = eps - spent if reuse else eps
    assert remaining > 0
    candidates = {}
    for ratio in RATIOS:
        thresholds = -np.log(ratio) - GRID
        fn, fp = errors(scores, thresholds)
        candidates[ratio] = thresholds, -(ratio * fn + fp)
    choices = []
    for repeat in range(REPEATS):
        for dimensions, method in [(1, "shift"), (2, "affine")]:
            seed = (calibration_seed(run_id, dimensions) if repeat == 0
                    else seed_for("mlp", run_id, repeat, method))
            a, b = calibrate_mlp(z, y, meta["sigma_cal"], seed, dimensions)
            for ratio in RATIOS:
                boundary = (-np.log(ratio) - b) / a
                choices.append((repeat, method, ratio, seed, boundary, a, b, None))
        for ratio, (thresholds, utility) in candidates.items():
            for method, budget in [("direct", remaining), ("direct_joint", remaining / len(RATIOS))]:
                seed = seed_for("mlp", run_id, repeat, method, ratio)
                selected = draw(utility, ratio, budget, seed)
                choices.append((repeat, method, ratio, seed, thresholds[selected], None, None, budget))
    return choices


def evaluate(frame, meta, run_id):
    n = int((frame.role == ("train_model" if meta["strategy"] == "separate_split" else "train_full")).sum())
    assert n == meta["n_train"]
    assert meta["steps_model"] == meta["epochs"] * (n // meta["batch_size"])
    assert math.isclose(meta["q_model"], meta["batch_size"] / n)
    total = verify_mlp(meta)
    assert abs(total - meta["verified_total_eps"]) < 1e-6
    choices = select_boundaries(frame, meta, run_id)
    choices.extend([(-1, "raw", r, None, -np.log(r), 1., 0., None) for r in RATIOS])
    test = frame[frame.role == "test"]
    scores = class_scores(test.logit.to_numpy(dtype=float), test.y_true.to_numpy())
    positive, negative = map(len, scores)
    records = []
    for repeat, method, ratio, seed, boundary, a, b, budget in choices:
        fn, fp = errors(scores, boundary)
        if budget is not None:
            release = budget * (len(RATIOS) if method == "direct_joint" else 1)
            bound = (release + meta["eps_model"] if meta["strategy"] == "reuse"
                     else max(release, meta["eps_model"]))
        else:
            bound = meta["eps_model"] if method == "raw" else total
        assert bound <= meta["target_epsilon"] + 1e-8
        records.append(dict(dataset=meta["dataset"], epsilon=meta["target_epsilon"],
                            split_id=meta["split_id"], strategy=meta["strategy"], method=method,
                            ratio=ratio, calibration_repeat=repeat, seed=seed, logit_threshold=boundary,
                            threshold=expit(boundary), a=a, b=b, eps_model=meta["eps_model"],
                            eps_em_draw=budget, eps_bound=bound, delta=meta["delta"],
                            FN=fn, FP=fp, cost=ratio*fn+fp, approve_all=ratio*positive, reject_all=negative,
                            approval_pct=100*(negative-fp+fn)/(positive+negative)))
    return records


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    c.validate_runs("mlp")
    rows = []
    for dataset in c.DATASETS:
        for split_id in c.SPLIT_SEEDS:
            for eps in c.EPSILONS[1:]:
                for strategy in c.STRATEGIES:
                    run_id = c.make_run_id(dataset, "mlp", strategy, eps, split_id)
                    frame, meta = c.load_run(run_id)
                    rows.extend(evaluate(frame, meta, run_id))
            print(dataset, split_id, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["seed"] = df.seed.astype("Int64")
    assert len(df) == 7470 and df.seed.nunique() == 4800
    assert not df.duplicated(GROUP + ["split_id", "strategy", "method", "calibration_repeat"]).any()
    df.to_csv(OUT/"trials.csv", index=False)
    return df


def summarize(df):
    """Average within each fitted model first. The paired comparison has five split units."""
    rows = df.copy()
    rows["arm"] = rows.strategy.replace({"separate_split": "split"}) + "_" + rows.method
    rows.loc[rows.strategy == "no_calib", "arm"] = "baseline"
    keys = GROUP + ["split_id", "arm"]
    split = rows.groupby(keys).agg(
        cost=("cost", "mean"), calibration_sd=("cost", "std"), FN=("FN", "mean"),
        FP=("FP", "mean"), approval_pct=("approval_pct", "mean"),
        approve_all=("approve_all", "first"), reject_all=("reject_all", "first"),
        threshold=("threshold", "mean"), draws=("cost", "size")).reset_index()
    assert len(split) == 990
    assert np.array_equal(split.draws, np.where(split.arm.str.endswith("raw") |
                                               (split.arm == "baseline"), 1, REPEATS))
    wide = split.pivot(index=GROUP + ["split_id"], columns="arm", values="cost")
    assert not wide.isna().any().any()
    means = wide.groupby(level=GROUP).mean()
    summary = split.groupby(GROUP + ["arm"]).agg(
        mean_cost=("cost","mean"), split_sd=("cost","std"), mean_FN=("FN","mean"),
        mean_FP=("FP","mean"), approval_pct=("approval_pct","mean"),
        mean_threshold=("threshold","mean"), approve_all=("approve_all","mean"),
        reject_all=("reject_all","mean")).reset_index()
    summary = summary.merge(means.baseline.rename("base_cost").reset_index(), on=GROUP)
    summary["saving_pct"] = 100 * (1 - summary.mean_cost / summary.base_cost)
    summary["beats_both_constants"] = summary.mean_cost < summary[["approve_all","reject_all"]].min(axis=1)
    comparisons = []
    targets = ["shift", "affine", "direct", "direct_joint"]
    pairs = [("reuse_"+m, "split_"+m) for m in targets]
    for prefix in ("split_", "reuse_"):
        pairs += [(prefix+m, "baseline") for m in targets]
        pairs += [(prefix+m, prefix+"raw") for m in targets]
        pairs += [(prefix+m, prefix+"shift") for m in targets[1:]]
        pairs.append((prefix+"direct_joint", prefix+"direct"))
    for left, right in pairs:
        delta = (wide[left]-wide[right]).unstack("split_id")
        stats = pd.DataFrame(index=means.index)
        stats["left"], stats["right"] = left, right
        stats["mean_diff"] = delta.mean(axis=1)
        stats["saving_pct"] = -100 * stats.mean_diff / means[right]
        stats["wins_of_5"] = (delta < 0).sum(axis=1)
        stats["ties_of_5"] = (delta == 0).sum(axis=1)
        comparisons.append(stats.join(delta.add_prefix("split_")))
    split.to_csv(OUT/"by_split.csv", index=False, float_format="%.10g")
    summary.to_csv(OUT/"strategies.csv", index=False, float_format="%.10g")
    pd.concat(comparisons).reset_index().to_csv(OUT/"contrasts.csv", index=False, float_format="%.10g")
    return summary


def plot(summary):
    import matplotlib.pyplot as plt

    labels = {
        "baseline": ("Полный бюджет без поправки", "#58677a", "o"),
        "split_shift": ("Сдвиг · отдельно", "#087969", "o"),
        "reuse_shift": ("Сдвиг · повторно", "#087969", "^"),
        "split_direct": ("Порог · отдельно", "#b04a25", "o"),
        "reuse_direct": ("Порог · повторно", "#b04a25", "^")
    }
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.7))
    fig.subplots_adjust(left=.08, right=.975, top=.79, bottom=.16, hspace=.38, wspace=.28)
    fig.text(.04, .939, "Как выбор порога влияет на затраты MLP", weight="bold", size=19)
    fig.text(.04, .89, "Стоимость ошибок на 1 000 заявок. Меньше — лучше. Цена пропуска дефолта в 10 раз выше цены ложного отказа.", size=11)
    for i, (dataset, size) in enumerate([("gmsc", 30000), ("uci", 6000)]):
        for j, eps in enumerate(c.EPSILONS[1:]):
            ax = axes[i, j]
            data = summary[(summary.dataset == dataset) & (summary.epsilon == eps)
                           & (summary.ratio == 10)].set_index("arm")
            reference = min(data.iloc[0].approve_all, data.iloc[0].reject_all) * 1000 / size
            ax.axhline(reference, color="#8e8295", linestyle="--", label="Лучшая постоянная стратегия")
            for pos, (arm, (title, color, marker)) in enumerate(labels.items()):
                value = data.loc[arm,"mean_cost"] * 1000 / size
                ax.plot(pos, value, marker=marker, color=color, markersize=9, ls="", label=title)
                ax.annotate(f"{value:.0f}", (pos,value), ha="center", xytext=(0,10),
                            textcoords="offset points", size=9, color=color, weight="bold")
            ax.set_title(f"{dataset.upper()}   ·   ε = {eps:g}".replace(".", ","), loc="left", fontsize=12)
            ax.set_xticks(range(5), ["База", "Сд. О", "Сд. П", "Пр. О", "Пр. П"], fontsize=9)
            ax.set_xlim(-.5,4.5)
            ax.margins(y=.3)
            ax.grid(axis="y", alpha=.16)
            ax.spines[["right","top","left"]].set_visible(False)
            ax.tick_params(length=0, pad=5)
    handles, names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5,.023))
    fig.savefig(OUT/"cost_10.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(summarize(run()))
