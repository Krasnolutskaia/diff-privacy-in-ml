"""Повторные запуски LR по общим разбиениям. Запуск из корня проекта:
python author2_robustness.py
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from diffprivlib.accountant import BudgetAccountant
from diffprivlib.models import LogisticRegression
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

import common as c

REPEATS = 10
RATIOS = (5, 10, 20)
GRID = np.linspace(-3.0, 3.0, 61)
ROOT = c.ROOT / "results" / "author2_robustness"
KEY = ["dataset", "epsilon", "split_id", "repeat", "ratio"]
BASE = "no_calib"
SPLIT = "separate_split"
REUSE = "reuse"


def seed_for(*parts):
    # Separate deterministic streams per model, repetition and calibration.
    label = json.dumps(["lr-robust-v1", *parts], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big")


def draw(utility, sensitivity, epsilon, seed):
    weights = softmax((utility - utility.max()) * epsilon / (2 * sensitivity))
    return int(np.random.default_rng(seed).choice(len(weights), p=weights))


def log_loss_shift(z, y, eps, seed):
    # Same sensitivity and grid as author2_lr_cal.ipynb.
    signed = 1.0 - 2.0 * y
    clipped = np.clip(z, -c.LOGIT_CLIP_B, c.LOGIT_CLIP_B)
    utility = np.array([-np.logaddexp(0, signed * (clipped + b)).sum() for b in GRID])
    sensitivity = np.logaddexp(0, c.LOGIT_CLIP_B + max(abs(GRID)))
    return GRID[draw(utility, sensitivity, eps, seed)]


def class_scores(z, y):
    return np.sort(z[y == 1]), np.sort(z[y == 0])


def errors(scores, thresholds):
    positive, negative = scores
    fn = np.searchsorted(positive, thresholds, side="left")
    fp = len(negative) - np.searchsorted(negative, thresholds, side="left")
    return fn, fp


def fit_once(X, y, roles, dataset, sid, eps, repeat, strategy):
    separate = strategy == SPLIT
    fit_ids = roles["train_model" if separate else "train_full"]
    test_ids = roles["test"]
    model_eps, cal_eps = c.plan_lr_eps(strategy, eps)
    total = max(model_eps, cal_eps) if separate else model_eps + cal_eps
    assert np.isclose(total, eps)
    stream = (dataset, sid, eps, repeat, strategy)
    model_seed = seed_for(*stream, "fit")
    model = LogisticRegression(
        epsilon=model_eps, data_norm=1.0, C=1.0, max_iter=1000,
        random_state=model_seed, accountant=BudgetAccountant())
    model.fit(X[fit_ids], y[fit_ids])
    if model.n_iter_[0] >= 1000:
        raise RuntimeError(f"Convergence failure: {stream}")
    # The one log-loss draw is shared by all three cost scenarios.
    choices = []
    if strategy != BASE:
        cal_ids = roles["train_cal" if separate else "train_full"]
        z = model.decision_function(X[cal_ids])
        labels = y[cal_ids]
        shift_seed = seed_for(*stream, "log_loss")
        b = log_loss_shift(z, labels, cal_eps, shift_seed)
        calibration_scores = class_scores(z, labels)
    for ratio in RATIOS:
        boundary = -np.log(ratio)
        choices.append((ratio, "raw", boundary, 0., 0., None))
        if strategy == BASE:
            continue
        choices.append((ratio, "shift", boundary - b, b, cal_eps, shift_seed))
        # Same 61 candidate boundaries as for b. Direct utility uses empirical cost.
        thresholds = boundary - GRID
        fn, fp = errors(calibration_scores, thresholds)
        utility = -(ratio * fn + fp)
        # One record contributes 0, 1 or ratio. Sensitivity at fixed model is ratio.
        for method, budget in [("direct", cal_eps), ("direct_joint", cal_eps / len(RATIOS))]:
            seed = seed_for(*stream, method, ratio)
            index = draw(utility, ratio, budget, seed)
            choices.append((ratio, method, thresholds[index], np.nan, budget, seed))
    # No test rows used until every operating point is frozen.
    scores = class_scores(model.decision_function(X[test_ids]), y[test_ids])
    rows = []
    for ratio, method, threshold, b_value, eps_draw, seed in choices:
        fn, fp = errors(scores, threshold)
        rows.append(dict(dataset=dataset, epsilon=eps, split_id=sid, repeat=repeat,
                         strategy=strategy, ratio=ratio, method=method,
                         n_train=len(fit_ids), n_test=len(test_ids), n_positive=len(scores[0]),
                         model_seed=model_seed, selection_seed=seed, eps_model=model_eps,
                         eps_draw=eps_draw, b=b_value, logit_threshold=threshold,
                         probability_threshold=expit(threshold), FN=fn, FP=fp, cost=ratio*fn+fp))
    return rows


def experiment(workers=3):
    if version("diffprivlib") != "0.6.6":
        raise RuntimeError("Use diffprivlib 0.6.6 from requirements.txt")
    ROOT.mkdir(parents=True, exist_ok=True)
    # Invalidate checkpoints when code, input files or libraries change.
    signature = hashlib.sha256(Path(__file__).read_bytes() + Path(c.__file__).read_bytes())
    for lib in ["numpy", "pandas", "scipy", "scikit-learn", "diffprivlib", "pyarrow"]:
        signature.update(version(lib).encode())
    for path in sorted(c.PROCESSED_DIR.glob("*.parquet")):
        signature.update(path.read_bytes())
    cache = ROOT / ".cache" / signature.hexdigest()[:16]
    cache.mkdir(exist_ok=True, parents=True)
    all_parts = []
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        for dataset in c.DATASETS:
            X, y, splits = c.load_dataset(dataset)
            for sid in c.SPLIT_SEEDS:
                part = splits[splits.split_id == sid]
                roles = {role: part.loc[part.role_sep == role, "row_id"].to_numpy()
                         for role in ("train_model", "train_cal", "test")}
                roles["train_full"] = part.loc[part.role_full == "train_full", "row_id"].to_numpy()
                assert np.array_equal(np.sort(np.concatenate([roles["train_model"], roles["train_cal"]])),
                                      roles["train_full"])
                assert np.array_equal(np.sort(np.concatenate([roles["train_full"], roles["test"]])),
                                      np.arange(len(y)))
                for eps in c.EPSILONS[1:]:
                    path = cache / f"{dataset}-{sid}-{eps}.parquet"
                    if not path.exists():
                        pending = [pool.submit(fit_once, X, y, roles, dataset, sid, eps, r, s)
                                   for r in range(REPEATS) for s in c.STRATEGIES]
                        block = pd.DataFrame([row for future in pending for row in future.result()])
                        block["selection_seed"] = block.selection_seed.astype("Int64")
                        temp = path.with_suffix(f".{os.getpid()}.tmp")
                        block.to_parquet(temp, index=False)
                        os.replace(temp, path)
                    all_parts.append(pd.read_parquet(path))
                    print(dataset, sid, eps, "completed", len(all_parts)*3*REPEATS, "fits", flush=True)
    data = pd.concat(all_parts, ignore_index=True)
    assert len(data) == 8100 and not data.duplicated(KEY + ["strategy", "method"]).any()
    assert data.model_seed.nunique() == 900 and data.selection_seed.nunique() == 4200
    assert (data.cost == data.ratio * data.FN + data.FP).all()
    data.to_csv(ROOT / "trials.csv", index=False)
    return data


if __name__ == "__main__":
    experiment()
