"""Economic validation of 900 saved MLPs, with ten calibration draws per model.

NONPRIVATE research artifacts: public reproducibility seeds and test statistics.
No neural network or LR retraining. Original results and common.py are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from opacus.accountants import PRVAccountant
from opacus.optimizers import DPOptimizer
from opacus.utils.uniform_sampler import UniformWithReplacementSampler
from scipy.special import expit

import common as c
import author2_mlp as previous
from author2_robustness import GRID, RATIOS, class_scores, draw, errors, seed_for

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "author2_mlp_repeats"
INPUT = ROOT / "results" / "author1_robustness" / "repeats"
MODEL_REPEATS = CAL_REPEATS = 10
FROZEN_COMMON = "c0ba0f37398345546ba68e673a0f5208e05cce610ed6c6e3d521e6e2e521c657"
GROUP = ["dataset", "epsilon", "ratio"]
UNIT = GROUP + ["split_id", "model_repeat"]
METHODS = ("shift", "affine", "direct", "direct_joint")
torch.set_num_threads(1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def jobs(pilot=False):
    for r, name, split, eps, strategy in itertools.product(range(10), c.DATASETS,
            c.SPLIT_SEEDS, c.EPSILONS[1:], c.STRATEGIES):
        if not pilot or (name, split, eps) == ("gmsc", 0, 1.):
            yield (r, name, split, eps, strategy)


def paths(job):
    r, name, split, eps, strategy = job
    rid = c.make_run_id(name, "mlp", strategy, eps, split)
    return rid, INPUT / f"repeat_{r:02d}" / "runs", OUT / "runs" / f"repeat_{r:02d}"


@lru_cache(maxsize=2)
def source_dataset(name):
    return c.load_dataset(name)


def read_source(job):
    r, name, split, eps, strategy = job
    rid, source, _ = paths(job)
    assert c.run_exists(rid, runs_dir=source), f"Missing source: {source / rid}"
    meta = json.loads((source / f"{rid}.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(source / f"{rid}.parquet").sort_values("row_id")
    # Use the frozen common validators with a cached dataset, avoiding repeated
    # decoding of unchanged feature/split files. No monkey-patching common.py.
    c._check_meta(rid, meta)
    c._check_predictions(frame, meta, source_dataset(name))
    assert meta["repeat_id"] == r and meta["model"] == "mlp"
    n = int(frame.role.eq("train_model" if strategy == "separate_split" else "train_full").sum())
    assert n == meta["n_train"]
    assert meta["steps_model"] == meta["epochs"] * (n // meta["batch_size"])
    assert meta["q_model"] == meta["batch_size"] / n
    cal_role = "train_cal" if strategy == "separate_split" else "train_full"
    cal_ids = frame.loc[frame.role == cal_role, "row_id"]
    test_ids = frame.loc[frame.role == "test", "row_id"]
    assert set(cal_ids).isdisjoint(test_ids)
    return frame, meta


def calibration_seed(rid, model_repeat, calibration_repeat, method, ratio=None):
    if model_repeat == 0:
        if method in ("shift", "affine"):
            if calibration_repeat == 0:
                return previous.calibration_seed(rid, 1 if method == "shift" else 2)
            return seed_for("mlp", rid, calibration_repeat, method)
        return seed_for("mlp", rid, calibration_repeat, method, ratio)
    label = json.dumps(["mlp-economics-v1", rid, model_repeat, calibration_repeat,
                        method, ratio], separators=(",", ":"))
    # 63-bit streams avoid birthday collisions in 48,000 selection seeds.
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little") % (2**63-2**32-18)


def calibrate(z, y, sigma, seed, dimensions):
    """Numerically identical to Author 2, plus an actual PRV step hook."""
    scores = torch.as_tensor(np.clip(z, -c.LOGIT_CLIP_B, c.LOGIT_CLIP_B), dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32)
    parameter = torch.nn.Parameter(torch.tensor([0.] if dimensions == 1 else [1., 0.]))
    sampler = UniformWithReplacementSampler(num_samples=len(y), sample_rate=c.CAL_Q,
        steps=c.CAL_STEPS, generator=torch.Generator().manual_seed(seed))
    optimizer = DPOptimizer(torch.optim.Adam([parameter], lr=.05), noise_multiplier=sigma,
        max_grad_norm=1., expected_batch_size=int(c.CAL_Q*len(y)),
        generator=torch.Generator().manual_seed(seed+2**32+17))
    accountant = PRVAccountant()
    optimizer.attach_step_hook(accountant.get_optimizer_hook_fn(sample_rate=c.CAL_Q))
    with torch.no_grad():
        for indices in sampler:
            optimizer.zero_grad()
            x = scores[indices]
            a = parameter[0] if dimensions == 2 else 1.
            residual = torch.sigmoid(a*x+parameter[-1])-labels[indices]
            parameter.grad_sample = (residual[:, None] if dimensions == 1
                                     else torch.stack((x*residual, residual), dim=1))
            optimizer.step()
    assert accountant.history == [(float(sigma), c.CAL_Q, c.CAL_STEPS)]
    a = max(float(parameter[0].detach()), .1) if dimensions == 2 else 1.
    b = float(parameter[-1].detach())
    assert math.isfinite(a) and math.isfinite(b)
    return a, b


@lru_cache(maxsize=64)
def budget(name, strategy, eps, sigma_model, q, steps, sigma_cal):
    meta = dict(strategy=strategy, target_epsilon=eps, sigma_model=sigma_model,
                q_model=q, steps_model=steps, sigma_cal=sigma_cal, delta=c.DELTA[name])
    model_history = ((sigma_model, q, steps),)
    spent = previous.prv_cost(model_history, c.DELTA[name])
    total = previous.verify_mlp(meta)
    remaining = eps-spent if strategy == "reuse" else eps
    assert spent <= eps+1e-8 and total <= eps+1e-8 and remaining > 0
    cal_eps = 0. if sigma_cal is None else previous.prv_cost(((sigma_cal, c.CAL_Q, c.CAL_STEPS),), c.DELTA[name])
    return dict(eps_model=spent, calibration_epsilon=cal_eps, eps_bound=total,
                direct_epsilon=remaining, sigma_cal=sigma_cal, delta=c.DELTA[name])


def budget_for(meta):
    b = budget(meta["dataset"], meta["strategy"], meta["target_epsilon"], meta["sigma_model"],
               meta["q_model"], meta["steps_model"], meta["sigma_cal"])
    assert math.isclose(b["eps_model"], meta["eps_model"], abs_tol=1e-6)
    assert math.isclose(b["eps_bound"], meta["verified_total_eps"], abs_tol=1e-6)
    return b


def evaluate(job, frame, meta, b):
    r, name, split, eps, strategy = job
    rid, _, _ = paths(job)
    test = frame.loc[frame.role == "test"]
    zt, yt = test.logit.to_numpy(dtype=float), test.y_true.to_numpy()
    scores = class_scores(zt, yt)
    positive, negative = map(len, scores)
    rows = []

    def record(method, k, ratio, seed, threshold, a, intercept, eps_draw, bound, quality):
        fn, fp = map(int, errors(scores, threshold))
        tp = positive-fn
        rows.append(dict(dataset=name, model="mlp", epsilon=eps, split_id=split,
            model_repeat=r, strategy=strategy, method=method, ratio=ratio,
            calibration_repeat=k, seed=seed, noise_seed=None if seed is None or method.startswith("direct") else seed+2**32+17,
            logit_threshold=float(threshold), threshold=float(expit(threshold)), a=a, b=intercept,
            eps_model=b["eps_model"], eps_em_draw=eps_draw, eps_bound=bound, delta=b["delta"],
            sigma_cal=meta["sigma_cal"] if method in ("shift", "affine") else None,
            q_cal=c.CAL_Q if method in ("shift", "affine") else None,
            steps_cal=c.CAL_STEPS if method in ("shift", "affine") else 0,
            FN=fn, FP=fp, cost=int(ratio*fn+fp), n_test=len(yt), n_positive=positive,
            approve_all=int(ratio*positive), reject_all=negative,
            approval_pct=100*(negative-fp+fn)/len(yt),
            F1_operating=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.,
            Brier_post=quality[0], F1_at_0p5_post=quality[1],
            probability_adjusted=method in ("shift", "affine")))

    def quality(a, intercept):
        fn, fp = errors(scores, -intercept/a)
        tp = positive-fn
        return float(np.mean((expit(a*zt+intercept)-yt)**2)), float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.

    raw_quality = quality(1., 0.)
    for ratio in RATIOS:
        record("raw", -1, ratio, None, -np.log(ratio), 1., 0., None, b["eps_model"], raw_quality)
    if strategy == "no_calib":
        return pd.DataFrame(rows)
    cal_role = "train_cal" if strategy == "separate_split" else "train_full"
    cal = frame.loc[frame.role == cal_role]
    z, y = cal.logit.to_numpy(), cal.y_true.to_numpy()
    cal_scores = class_scores(z, y)
    candidates = {}
    for ratio in RATIOS:
        thresholds = -np.log(ratio)-GRID
        fn, fp = errors(cal_scores, thresholds)
        candidates[ratio] = thresholds, -(ratio*fn+fp)
    for k in range(CAL_REPEATS):
        for dimensions, method in ((1, "shift"), (2, "affine")):
            seed = calibration_seed(rid, r, k, method)
            a, intercept = calibrate(z, y, meta["sigma_cal"], seed, dimensions)
            q = quality(a, intercept)
            for ratio in RATIOS:
                record(method, k, ratio, seed, (-np.log(ratio)-intercept)/a,
                       a, intercept, None, b["eps_bound"], q)
        for ratio, (thresholds, utility) in candidates.items():
            for method, eps_draw in (("direct", b["direct_epsilon"]),
                                     ("direct_joint", b["direct_epsilon"]/len(RATIOS))):
                seed = calibration_seed(rid, r, k, method, ratio)
                threshold = thresholds[draw(utility, ratio, eps_draw, seed)]
                release = eps_draw*(len(RATIOS) if method == "direct_joint" else 1)
                bound = release+b["eps_model"] if strategy == "reuse" else max(release, b["eps_model"])
                record(method, k, ratio, seed, threshold, None, None, eps_draw, bound, raw_quality)
    result = pd.DataFrame(rows)
    assert len(result) == 123 and result.eps_bound.le(eps+1e-8).all()
    return result


@lru_cache(maxsize=1)
def computation_hash():
    h = hashlib.sha256(b"mlp-economic-repeats-v1")
    for f in (calibration_seed, calibrate, evaluate, read_source, budget, budget_for):
        h.update(inspect.getsource(f).encode())
    for file in (ROOT/"common.py", ROOT/"author2_mlp.py", ROOT/"author2_robustness.py"):
        h.update(file.read_bytes())
    for package in ("numpy", "pandas", "torch", "opacus", "scipy", "pyarrow"):
        h.update(version(package).encode())
    return h.hexdigest()


def signature(job):
    rid, source, _ = paths(job)
    inputs = {suffix: sha(source / f"{rid}.{suffix}") for suffix in ("json", "parquet")}
    value = hashlib.sha256((computation_hash()+inputs["json"]+inputs["parquet"]).encode()).hexdigest()
    return value, inputs


def complete(job):
    rid, _, dest = paths(job)
    if not c.run_exists(rid, runs_dir=dest):
        return False
    return json.loads((dest/f"{rid}.json").read_text(encoding="utf-8"))["signature"] == signature(job)[0]


def worker(job, budget_record):
    assert sha(ROOT/"common.py") == FROZEN_COMMON
    frame, meta = read_source(job)
    result = evaluate(job, frame, meta, budget_record)
    rid, _, dest = paths(job)
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("seed", "noise_seed"):
        # Preserve integers exactly; DataFrame inference may otherwise cast
        # 63-bit seeds to float because raw rows have missing seeds.
        result[name] = pd.array([None if pd.isna(x) else int(x) for x in result[name]], dtype="Int64")
    # Reconstruct seed columns from identities rather than inferred floats.
    for i, row in result.iterrows():
        if row.method == "raw":
            continue
        seed = calibration_seed(rid, job[0], int(row.calibration_repeat), row.method,
                                int(row.ratio) if row.method.startswith("direct") else None)
        result.at[i, "seed"] = seed
        if row.method in ("shift", "affine"):
            result.at[i, "noise_seed"] = seed+2**32+17
    value, hashes = signature(job)
    marker = dest/f"{rid}.json"
    marker.unlink(missing_ok=True)
    temp = dest/f"{rid}.{os.getpid()}.tmp"
    result.to_parquet(temp, index=False)
    os.replace(temp, dest/f"{rid}.parquet")
    atomic_json(marker, dict(signature=value, source_hashes=hashes, source_run_id=rid,
        model_repeat=job[0], rows=len(result), calibration_fits=0 if job[-1] == "no_calib" else 20,
        calibration_history=None if job[-1] == "no_calib" else [[meta["sigma_cal"], c.CAL_Q, c.CAL_STEPS]],
        budget=budget_record, privacy_status="NONPRIVATE reproducible research artifacts"))
    return rid, job[0], len(result)


def self_test():
    rng = np.random.default_rng(42)
    z, y = rng.normal(size=40), rng.binomial(1, .2, size=40)
    tiny_batches = list(UniformWithReplacementSampler(num_samples=40, sample_rate=c.CAL_Q,
        steps=c.CAL_STEPS, generator=torch.Generator().manual_seed(123)))
    assert any(len(batch) == 0 for batch in tiny_batches)
    for d, sigma in itertools.product((1, 2), (0., 1.7)):
        old = previous.calibrate_mlp(z, y, sigma, 123, d)
        new = calibrate(z, y, sigma, 123, d)
        np.testing.assert_array_equal(new, old)
    scores = class_scores(np.array([-2., 0., 0., 3.]), np.array([0, 1, 0, 1]))
    fn, fp = errors(scores, np.array([-3., 0., 4.]))
    np.testing.assert_array_equal(fn, [0, 0, 2])
    np.testing.assert_array_equal(fp, [2, 1, 0])
    seeds = []
    noise = []
    for job in jobs():
        if job[-1] == "no_calib":
            continue
        rid = paths(job)[0]
        for k in range(10):
            for method in METHODS:
                for ratio in (RATIOS if method.startswith("direct") else (None,)):
                    seed = calibration_seed(rid, job[0], k, method, ratio)
                    seeds.append(seed)
                    if not method.startswith("direct"):
                        noise.append(seed+2**32+17)
    assert len(seeds) == len(set(seeds)) == 48000
    assert len(noise) == len(set(noise)) == 12000 and set(noise).isdisjoint(seeds)
    sampler_seeds = [x-2**32-17 for x in noise]
    effective_words = [x % 2**32 for x in sampler_seeds+noise]
    assert len(set(effective_words)) == 24000
    assert sha(ROOT/"common.py") == FROZEN_COMMON
    atomic_json(OUT/"self_test.json", dict(stock_calibrator_exact_match=True,
        empty_batches_in_synthetic_test=True, counter_ties_test=True,
        selection_seeds=48000, distinct_noise_streams=12000,
        distinct_cpu_rng_seed_words=24000, common_unchanged=True))
    print("SELF TEST PASSED: stock calibration, empty batches, ties, 60,000 distinct streams", flush=True)


def run(pilot=False, workers=4):
    assert sha(ROOT/"common.py") == FROZEN_COMMON
    OUT.mkdir(parents=True, exist_ok=True)
    pending = [job for job in jobs(pilot) if not complete(job)]
    print(f"Pending {len(pending)} / {len(list(jobs(pilot)))} source models", flush=True)
    # PRV composition is checked once per distinct history in the parent.
    budgets = []
    for job in pending:
        rid, source, _ = paths(job)
        meta = json.loads((source/f"{rid}.json").read_text(encoding="utf-8"))
        budgets.append(budget_for(meta))
    if pending:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "1"
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, job, b): job for job, b in zip(pending, budgets)}
            for n, future in enumerate(as_completed(futures), 1):
                rid, r, count = future.result()
                if n % 10 == 0 or n == len(pending):
                    print(f"COMPLETED {n}/{len(pending)} new source evaluations; last repeat={r} {rid}, rows={count}", flush=True)
    atomic_json(OUT/"protocol.json", dict(source_models=900, calibrated_models=600,
        uncalibrated_models=300, model_repeats=10, calibration_repeats=10,
        calibrator_fits=12000, expected_trials=74700, cost_ratios=list(RATIOS),
        methods=list(METHODS), input_directory=str(INPUT.relative_to(ROOT)),
        common_sha256=FROZEN_COMMON, computation_hash=computation_hash(),
        python=platform.python_version(), packages={p:version(p) for p in ("numpy","pandas","torch","opacus","scipy","pyarrow")},
        privacy="NONPRIVATE research with public seeds; PRV budgets describe the underlying randomized mechanisms with hidden randomness, not publication of these artifacts.",
        test_policy="Thresholds fixed using train_cal/train_full only. Costs evaluated afterwards on saved test rows.",
        scoring="Match Author 2: calibration inputs clipped to [-6,6], thresholds applied to raw test logits. Positive affine slope clamped only on output as in original code.",
        repeat_0="Original Author 2 seeds preserved for a controlled numerical replay of 7,470 earlier evaluations"))


def load_and_validate():
    blocks, seeds, noise_seeds, fits = [], set(), set(), 0
    old = pd.read_csv(ROOT/"results/author2_mlp/trials.csv", dtype={"seed":"Int64"})
    for i, job in enumerate(jobs(), 1):
        assert complete(job), f"Missing or stale checkpoint: {job}"
        rid, _, dest = paths(job)
        frame, meta = read_source(job)
        b = budget_for(meta)
        part = pd.read_parquet(dest/f"{rid}.parquet")
        marker = json.loads((dest/f"{rid}.json").read_text(encoding="utf-8"))
        expected = 3 if job[-1] == "no_calib" else 123
        assert len(part) == marker["rows"] == expected
        assert part.model_repeat.eq(job[0]).all()
        assert part.dataset.eq(job[1]).all() and part.split_id.eq(job[2]).all()
        assert part.epsilon.eq(job[3]).all() and part.strategy.eq(job[4]).all()
        if expected > 3:
            assert marker["calibration_history"] == [[meta["sigma_cal"], c.CAL_Q, c.CAL_STEPS]]
        fits += marker["calibration_fits"]
        test = frame.loc[frame.role == "test"]
        z, y = test.logit.to_numpy(dtype=float), test.y_true.to_numpy()
        zp, zn = z[y == 1], z[y == 0]  # unsorted: independent of the searchsorted counter
        for row in part.itertuples():
            assert row.FN == np.count_nonzero(zp < row.logit_threshold)
            assert row.FP == np.count_nonzero(zn >= row.logit_threshold)
            assert row.cost == row.ratio*row.FN+row.FP
            assert row.n_test == len(y) and row.n_positive == len(zp)
            assert math.isclose(row.approval_pct, 100*(len(zn)-row.FP+row.FN)/len(y), abs_tol=1e-10)
            assert 0 <= row.approval_pct <= 100 and 0 <= row.Brier_post <= 1
            assert row.eps_bound <= row.epsilon+1e-8
            if row.method == "raw":
                assert row.calibration_repeat == -1 and pd.isna(row.seed)
                assert math.isclose(row.eps_bound, b["eps_model"], abs_tol=1e-10)
            else:
                seed = calibration_seed(rid, job[0], row.calibration_repeat, row.method,
                    int(row.ratio) if row.method.startswith("direct") else None)
                assert int(row.seed) == seed
                seeds.add(seed)
                if row.method in ("shift", "affine"):
                    assert row.steps_cal == 50 and row.q_cal == .05
                    assert row.sigma_cal == meta["sigma_cal"]
                    assert int(row.noise_seed) == seed+2**32+17
                    noise_seeds.add(int(row.noise_seed))
                    assert math.isclose(row.eps_bound, b["eps_bound"], abs_tol=1e-10)
                else:
                    k = 3 if row.method == "direct_joint" else 1
                    assert math.isclose(row.eps_em_draw, b["direct_epsilon"]/k, abs_tol=1e-12)
                    bound = (b["eps_model"]+row.eps_em_draw*k if job[-1] == "reuse"
                             else max(b["eps_model"], row.eps_em_draw*k))
                    assert math.isclose(row.eps_bound, bound, abs_tol=1e-10)
        # Audit the previously published evaluations against the same source logits.
        if job[0] == 0:
            saved = old.loc[(old.dataset == job[1]) & (old.split_id == job[2]) &
                            (old.epsilon == job[3]) & (old.strategy == job[4])]
            assert len(saved) == expected
            for row in saved.itertuples():
                assert row.FN == np.count_nonzero(zp < row.logit_threshold)
                assert row.FP == np.count_nonzero(zn >= row.logit_threshold)
                assert row.cost == row.ratio*row.FN+row.FP
        blocks.append(part)
        if i % 50 == 0:
            print(f"VALIDATED {i}/900 source models and their economic decisions", flush=True)
    df = pd.concat(blocks, ignore_index=True)
    key = ["dataset", "epsilon", "split_id", "model_repeat", "strategy", "method", "ratio", "calibration_repeat"]
    assert len(df) == 74700 and not df.duplicated(key).any()
    assert len(seeds) == 48000 and len(noise_seeds) == 12000 and seeds.isdisjoint(noise_seeds)
    assert fits == 12000
    merge_keys = [x for x in key if x != "model_repeat"]
    replay = df.loc[df.model_repeat == 0].merge(old, on=merge_keys, suffixes=("_new", "_old"), validate="one_to_one")
    assert len(replay) == 7470
    np.testing.assert_allclose(replay.logit_threshold_new, replay.logit_threshold_old, atol=2e-4, rtol=5e-6)
    changed = replay.loc[replay.cost_new != replay.cost_old]
    changed.to_csv(OUT/"original_replay_differences.csv", index=False)
    atomic_json(OUT/"original_replay.json", dict(rows=7470,
        equal_costs=int((replay.cost_new == replay.cost_old).sum()), different_costs=len(changed),
        max_threshold_difference=float(abs(replay.logit_threshold_new-replay.logit_threshold_old).max()),
        note="Current environment may produce tiny FP32 differences from the original calibration environment. All old and new decisions were independently audited on the same saved test logits."))
    df.to_parquet(OUT/"trials.parquet", index=False)
    df.to_csv(OUT/"trials.csv", index=False)
    atomic_json(OUT/"validation.json", dict(source_models=900, calibrated_models=600,
        calibrator_fits=fits, trials=74700, source_splits_and_labels_checked=True,
        test_excluded_from_calibration=True, all_decisions_independently_recomputed=True,
        selection_seeds=len(seeds), noise_seeds=len(noise_seeds), actual_calibration_steps=50,
        all_alternative_budget_bounds_passed=True, common_unchanged=sha(ROOT/"common.py")==FROZEN_COMMON,
        computation_hash=computation_hash()))
    return df


def comparisons():
    result = [(f"reuse_{m}", f"split_{m}") for m in METHODS]
    for prefix in ("split_", "reuse_"):
        result += [(prefix+m, "baseline") for m in METHODS]
        result += [(prefix+m, prefix+"raw") for m in METHODS]
        result += [(prefix+m, prefix+"shift") for m in METHODS[1:]]
        result += [(prefix+"direct_joint", prefix+"direct")]
    return result


def summarize(df, suffix=""):
    rows = df.copy()
    rows["arm"] = rows.strategy.replace({"separate_split":"split"})+"_"+rows.method
    rows.loc[rows.strategy == "no_calib", "arm"] = "baseline"
    n_repeats = rows.model_repeat.nunique()
    by_model = rows.groupby(UNIT+["arm"]).agg(cost=("cost","mean"),
        calibration_variance=("cost","var"), FN=("FN","mean"), FP=("FP","mean"),
        approval_pct=("approval_pct","mean"), reject_all_fraction=("approval_pct", lambda x: float(x.eq(0).mean())),
        approve_all=("approve_all","first"), reject_all=("reject_all","first"),
        threshold=("threshold","mean"), Brier_post=("Brier_post","mean"),
        F1_at_0p5_post=("F1_at_0p5_post","mean"), draws=("cost","size")).reset_index()
    by_model["calibration_variance"] = by_model.calibration_variance.fillna(0.)
    assert len(by_model) == 18*5*n_repeats*11
    assert np.array_equal(by_model.draws, np.where(by_model.arm.str.endswith("raw") |
                                                  by_model.arm.eq("baseline"), 1, 10))
    by_split = by_model.groupby(GROUP+["split_id","arm"]).agg(cost=("cost","mean"),
        FN=("FN","mean"), FP=("FP","mean"), approval_pct=("approval_pct","mean"),
        threshold=("threshold","mean"), model_mean_variance=("cost","var"),
        calibration_variance=("calibration_variance","mean")).reset_index()
    summary = by_model.groupby(GROUP+["arm"]).agg(mean_cost=("cost","mean"),
        mean_FN=("FN","mean"), mean_FP=("FP","mean"), approval_pct=("approval_pct","mean"),
        reject_all_fraction=("reject_all_fraction","mean"), mean_threshold=("threshold","mean"),
        approve_all=("approve_all","mean"), reject_all=("reject_all","mean"),
        Brier_post=("Brier_post","mean"), F1_at_0p5_post=("F1_at_0p5_post","mean")).reset_index()
    variances = by_split.groupby(GROUP+["arm"]).agg(split_sd=("cost","std"),
        model_mean_variance=("model_mean_variance","mean"), calibration_variance=("calibration_variance","mean")).reset_index()
    summary = summary.merge(variances, on=GROUP+["arm"], validate="one_to_one")
    summary["conditional_model_sd"] = np.sqrt(summary.model_mean_variance)
    summary["calibration_noise_sd"] = np.sqrt(summary.calibration_variance)
    summary["training_component_sd"] = np.sqrt(np.maximum(0, summary.model_mean_variance-summary.calibration_variance/10))
    summary = summary.merge(summary.loc[summary.arm == "baseline", GROUP+["mean_cost"]].rename(columns={"mean_cost":"base_cost"}), on=GROUP)
    summary["saving_pct"] = 100*(1-summary.mean_cost/summary.base_cost)
    summary["beats_both_constants"] = summary.mean_cost < summary[["approve_all","reject_all"]].min(axis=1)
    raw = rows.loc[rows.method == "raw"]
    expanded = raw.loc[raw.index.repeat(10)].copy()
    expanded["calibration_repeat"] = np.tile(np.arange(10), len(raw))
    all_draws = pd.concat([expanded, rows.loc[rows.method != "raw"]], ignore_index=True)
    wide = all_draws.pivot(index=UNIT+["calibration_repeat"], columns="arm", values="cost")
    assert wide.shape == (18*5*n_repeats*10, 11) and not wide.isna().any().any()
    tables = []
    for left, right in comparisons():
        delta = (wide[left]-wide[right]).rename("delta")
        model = delta.groupby(level=UNIT).agg(["mean","var"])
        model["mean"] = model["mean"].round(10)
        split = model.groupby(level=GROUP+["split_id"]).agg(mean=("mean","mean"),
            variance_model_means=("mean","var"), variance_calibration=("var","mean"))
        split["mean"] = split["mean"].round(10)
        group = split.groupby(level=GROUP)
        result = group.agg(mean_diff=("mean","mean"), split_mean_sd=("mean","std"),
            model_mean_variance=("variance_model_means","mean"), calibration_variance=("variance_calibration","mean"))
        result["mean_diff"] = result.mean_diff.round(10)
        result["left"], result["right"] = left, right
        result["conditional_noise_sd"] = np.sqrt(result.model_mean_variance)
        result["mc_se_fixed_splits"] = result.conditional_noise_sd/np.sqrt(5*n_repeats)
        result["calibration_noise_sd"] = np.sqrt(result.calibration_variance)
        result["training_component_sd"] = np.sqrt(np.maximum(0, result.model_mean_variance-result.calibration_variance/10))
        result["wins_of_models"] = model["mean"].lt(0).groupby(level=GROUP).sum()
        result["ties_of_models"] = model["mean"].eq(0).groupby(level=GROUP).sum()
        result["wins_of_5_splits"] = split["mean"].lt(0).groupby(level=GROUP).sum()
        result["n_models_per_arm"] = 5*n_repeats
        means = wide.groupby(level=GROUP).mean()
        result["saving_pct"] = -100*result.mean_diff/means[right]
        result = result.join(split["mean"].unstack("split_id").add_prefix("split_"))
        tables.append(result.reset_index())
    contrasts = pd.concat(tables, ignore_index=True)
    by_model.to_csv(OUT/f"by_model{suffix}.csv", index=False)
    by_split.to_csv(OUT/f"by_split{suffix}.csv", index=False)
    summary.to_csv(OUT/f"strategies{suffix}.csv", index=False)
    contrasts.to_csv(OUT/f"contrasts{suffix}.csv", index=False)
    return summary, contrasts, by_model


def shared_tables(summary, contrasts):
    lr = pd.read_csv(ROOT/"results/author2_robustness/trials.csv")
    lr["arm"] = lr.strategy.replace({"separate_split":"split"})+"_"+lr.method
    lr.loc[lr.strategy == "no_calib", "arm"] = "baseline"
    lr["approval_pct"] = 100*(lr.n_test-lr.n_positive+lr.FN-lr.FP)/lr.n_test
    lr["reject_all"] = lr.n_test-lr.n_positive
    lr["approve_all"] = lr.ratio*lr.n_positive
    lrs = lr.groupby(GROUP+["arm"]).agg(mean_cost=("cost","mean"), mean_FN=("FN","mean"),
        mean_FP=("FP","mean"), approval_pct=("approval_pct","mean"),
        reject_all_fraction=("approval_pct",lambda x: float(x.eq(0).mean())),
        approve_all=("approve_all","mean"), reject_all=("reject_all","mean")).reset_index()
    lrs = lrs.merge(lrs.loc[lrs.arm == "baseline", GROUP+["mean_cost"]].rename(columns={"mean_cost":"base_cost"}),on=GROUP)
    lrs["saving_pct"] = 100*(1-lrs.mean_cost/lrs.base_cost)
    lrs["beats_both_constants"] = lrs.mean_cost < lrs[["approve_all","reject_all"]].min(axis=1)
    lrs["model"], lrs["delta"] = "lr", 0.
    lrs["calibration_repeats"] = np.where(lrs.arm.str.endswith("raw") | lrs.arm.eq("baseline"), 0, 1)
    mlp = summary.copy()
    mlp["model"] = "mlp"
    mlp["calibration_repeats"] = np.where(mlp.arm.str.endswith("raw") | mlp.arm.eq("baseline"), 0, 10)
    mlp["delta"] = mlp.dataset.map(c.DELTA)
    columns = GROUP+["model","arm","mean_cost","base_cost","saving_pct","mean_FN","mean_FP",
        "approval_pct","reject_all_fraction","approve_all","reject_all","beats_both_constants","delta","calibration_repeats"]
    joint = pd.concat([lrs[columns],mlp[columns]], ignore_index=True)
    joint["model_repeats"] = 10
    joint["test_n"] = joint.dataset.map({"gmsc":30000,"uci":6000})
    joint["cost_per_1000"] = joint.mean_cost*1000/joint.test_n
    assert len(joint) == 360
    tables = ROOT/"results/tables"
    joint.to_csv(tables/"economics_repeated_models.csv", index=False)
    summary.to_csv(tables/"strategies_mlp_repeated.csv", index=False)
    contrasts.to_csv(tables/"economic_contrasts_mlp_repeated.csv", index=False)
    paired = contrasts.loc[(contrasts.left.str.startswith("reuse_")) & (contrasts.right.str.startswith("split_"))]
    paired.to_csv(tables/"paired_diffs_mlp_repeated.csv", index=False)
    main = joint.loc[(joint.ratio == 10)&joint.arm.isin(["baseline","split_shift","reuse_shift","split_direct","reuse_direct"])]
    main.to_csv(tables/"research_summary.csv", index=False)
    return joint


def analyze():
    df = load_and_validate()
    summary, contrasts, _ = summarize(df)
    summarize(df.loc[df.model_repeat > 0], suffix="_excluding_original")
    joint = shared_tables(summary, contrasts)
    report(df, summary, contrasts, joint)
    print("ALL CHECKS PASSED: 900 source MLPs, 12,000 calibrator fits, 74,700 economic evaluations", flush=True)


def md_table(df, digits=2):
    def fmt(x):
        return f"{x:.{digits}f}" if isinstance(x, (float, np.floating)) else str(x)
    lines = ["| "+" | ".join(map(str, df.columns))+" |",
             "| "+" | ".join(["---"]*len(df.columns))+" |"]
    return "\n".join(lines+["| "+" | ".join(fmt(x) for x in row)+" |" for row in df.itertuples(index=False,name=None)])


def report(df, summary, contrasts, joint):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    figures = OUT/"figures"
    figures.mkdir(exist_ok=True)
    arms = ["baseline","split_shift","reuse_shift","split_direct","reuse_direct"]
    labels = ["Без поправки","Сдвиг: отдельно","Сдвиг: повторно","Порог: отдельно","Порог: повторно"]
    colors = ["#566579","#087969","#087969","#b04a25","#b04a25"]
    fig, axes = plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for i, name in enumerate(c.DATASETS):
        n = 30000 if name == "gmsc" else 6000
        for j, eps in enumerate(c.EPSILONS[1:]):
            ax = axes[i,j]
            sub = summary.loc[(summary.dataset == name)&(summary.epsilon == eps)&(summary.ratio == 10)].set_index("arm")
            ref = min(sub.iloc[0].approve_all,sub.iloc[0].reject_all)*1000/n
            ax.axhline(ref,color="gray",ls="--",lw=1,label="Лучшая постоянная стратегия")
            for k, arm in enumerate(arms):
                row = sub.loc[arm]
                ax.errorbar(k,row.mean_cost*1000/n,yerr=row.split_sd*1000/n,
                            fmt="^" if arm.startswith("reuse") else "o",color=colors[k],capsize=3,label=labels[k])
            ax.set(xticks=range(5),xticklabels=["База","Сд.О","Сд.П","Пр.О","Пр.П"],
                   title=f"{name.upper()} / ε={eps:g}",ylabel="Стоимость на 1 000 заявок")
            ax.grid(axis="y",alpha=.15)
    fig.suptitle("900 MLP: стоимость ошибок 10:1; усы — SD пяти средних по сплитам",fontsize=14)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=3,fontsize=9)
    fig.savefig(figures/"cost_10.png",dpi=170)
    plt.close(fig)
    heat_arms = [s+"_"+m for m in ("shift","direct","direct_joint") for s in ("split","reuse")]
    heat = joint.loc[joint.arm.isin(heat_arms)].pivot(index=["model"]+GROUP,columns="arm",values="saving_pct")[heat_arms]
    fig, ax = plt.subplots(figsize=(12,15),constrained_layout=True)
    ax.imshow(heat.to_numpy(),aspect="auto",cmap="BrBG",norm=TwoSlopeNorm(vmin=-20,vcenter=0,vmax=20))
    ax.set_xticks(range(6),["Сдвиг\nотдельно","Сдвиг\nповторно","Прямой\nотдельно","Прямой\nповторно","Три порога\nотдельно","Три порога\nповторно"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(heat)),[f"{m.upper()}  {d.upper()}  ε={e:g}  {r}:1" for m,d,e,r in heat.index],fontsize=9)
    for i, values in enumerate(heat.to_numpy()):
        for j, v in enumerate(values):
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=9,color="white" if abs(v)>10 else "black")
    ax.set_title("Экономия к собственной базе, %; LR: ε-DP, MLP: (ε,δ)-DP",pad=50)
    fig.savefig(figures/"savings_lr_mlp.png",dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for i, name in enumerate(c.DATASETS):
        for j, eps in enumerate(c.EPSILONS[1:]):
            ax = axes[i,j]
            sub = joint.loc[(joint.model == "mlp")&(joint.dataset == name)&(joint.epsilon == eps)&(joint.ratio == 10)].set_index("arm")
            for k, arm in enumerate(arms):
                row = sub.loc[arm]
                ax.scatter(row.approval_pct,row.cost_per_1000,color=colors[k],marker="^" if arm.startswith("reuse") else "o",s=55,label=labels[k])
            ax.set(xlabel="Одобрено заявок, %",ylabel="Стоимость на 1 000 заявок",title=f"{name.upper()} / ε={eps:g}",xlim=(-3,103))
            ax.grid(alpha=.15)
    handles, names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc="outside lower center",ncol=3,fontsize=9)
    fig.suptitle("Снижение стоимости и сохранение выдач: MLP, стоимость ошибок 10:1")
    fig.savefig(figures/"approval_cost_10.png",dpi=170)
    plt.close(fig)
    table10 = summary.loc[(summary.ratio == 10)&summary.arm.isin(arms),
        ["dataset","epsilon","arm","mean_cost","saving_pct","approval_pct","reject_all_fraction","beats_both_constants"]]
    table10.to_csv(OUT/"main_results_10.csv",index=False)
    paired = contrasts.loc[(contrasts.left == "reuse_shift")&(contrasts.right == "split_shift")]
    paired_table = paired[["dataset","epsilon","ratio","mean_diff","saving_pct","wins_of_models","wins_of_5_splits","mc_se_fixed_splits"]]
    zero = summary.loc[(summary.ratio == 10)&summary.arm.isin(arms)&summary.approval_pct.lt(1e-10)]
    check = json.loads((OUT/"original_replay.json").read_text(encoding="utf-8"))
    g = summary.loc[(summary.dataset == "gmsc")&(summary.epsilon == 1)&(summary.ratio == 10)].set_index("arm")
    strict = paired.loc[(paired.dataset == "gmsc")&(paired.epsilon == .1)&(paired.ratio == 10)].iloc[0]
    direct_strict = contrasts.loc[(contrasts.dataset == "gmsc")&(contrasts.epsilon == .1)&
        (contrasts.ratio == 10)&(contrasts.left == "reuse_direct")&(contrasts.right == "split_direct")].iloc[0]
    uci1 = summary.loc[(summary.dataset == "uci")&(summary.epsilon == 1)&(summary.ratio == 10)].set_index("arm")
    cal_2d = contrasts.loc[(contrasts.ratio == 10)&contrasts.left.str.endswith("affine")&contrasts.right.str.endswith("shift")]
    worse_2d = int(cal_2d.mean_diff.gt(0).sum())
    sensitivity = pd.read_csv(OUT/"contrasts_excluding_original.csv")
    sensitivity = contrasts.merge(sensitivity,on=GROUP+["left","right"],suffixes=("_all","_new"),validate="one_to_one")
    sensitivity["same_direction"] = np.sign(sensitivity.mean_diff_all) == np.sign(sensitivity.mean_diff_new)
    sensitivity.to_csv(OUT/"contrast_sensitivity.csv",index=False)
    switched = sensitivity.loc[~sensitivity.same_direction]
    switched.to_csv(OUT/"contrast_direction_changes.csv",index=False)
    old = pd.read_csv(ROOT/"results/author2_mlp/strategies.csv")
    comparison = summary.merge(old,on=GROUP+["arm"],suffixes=("_900","_original"),validate="one_to_one")
    comparison.to_csv(OUT/"original_vs_repeated.csv",index=False)
    prose = f'''# Экономическая проверка повторных обучений MLP

## Объём и протокол

Проверены все 900 сохранённых моделей основной серии: два датасета, пять фиксированных сплитов, три бюджета ε, три стратегии и десять реализаций шума обучения. Нейросети и LR не переобучались. Для 600 моделей separate_split/reuse выполнены по десять повторов калибровки с одним параметром b и десять с двумя параметрами (a,b): всего 12 000 обучений калибраторов. Ещё 300 моделей no_calib служат базой с полным бюджетом.

Повторён протокол автора 2: Adam(lr=0.05), пообъектный клиппинг C=1, Poisson q=0.05, 50 шагов; σ_cal берётся из метаданных исходной модели. Все 12 000 фактических историй соответствуют (σ_cal,0.05,50). В reuse проверена совместная PRV-история обучения и калибровки; в separate_split — максимум бюджетов непересекающихся выборок. Отдельно проверены прямой экспоненциальный подбор порога и совместная выдача трёх порогов с делением доступного бюджета на три. Для reuse прямой механизм получает ε−ε_model по базовой последовательной композиции: резерв PRV для Gaussian-калибратора ему не приписывается.

Использованы стоимости FN:FP 5:1, 10:1 и 20:1. Варианты методов рассматриваются как отдельные альтернативные механизмы, а не как одна публикация с бюджетом ε на все методы и повторы. Получено 74 700 строк экономических оценок. Все seeds сохранены без потери точности целых чисел; 48 000 seeds выбора/калибровки и 12 000 отдельных Gaussian streams не пересекаются.

Калибровка использует исключительно train_cal либо train_full. Test используется после фиксации порогов, для подсчёта FN, FP, стоимости и доли одобрений. Для точного методического сравнения сохранено поведение прежнего кода: логиты калибровки ограничены [-6,6], найденный порог применяется к исходным тестовым логитам. Положительность a ограничивается на выходе калибратора, как в исходной реализации. Прямой подбор меняет решение, но не объявляется калибровкой вероятностей: его Brier_post равен исходному Brier.

Это **NONPRIVATE исследовательские артефакты** на открытых данных: фиксированные seeds, прогнозы и тестовая диагностика публикуются для воспроизводимости. PRV характеризует базовый рандомизированный механизм со скрытой случайностью и не является гарантией для этого публикуемого набора. common.py и исходные логиты сохранены.

## Основной сценарий 10:1

Средние сначала вычисляются по десяти калибровкам каждой модели, затем по десяти обученным моделям внутри сплита и по пяти сплитам. Экономия считается относительно no_calib той же семьи модели и того же общего бюджета. Отдельная колонка показывает преимущество над обеими постоянными стратегиями: «одобрить всем» и «отказать всем».

{md_table(table10, digits=3)}

![Стоимость MLP](figures/cost_10.png)

На GMSC при ε=1 средняя стоимость без поправки составляет {g.loc['baseline','mean_cost']:.1f}. Однопараметрическая поправка на отдельной выборке даёт {g.loc['split_shift','mean_cost']:.1f} (экономия {g.loc['split_shift','saving_pct']:.2f}%), при повторном использовании — {g.loc['reuse_shift','mean_cost']:.1f} (экономия {g.loc['reuse_shift','saving_pct']:.2f}%). Таким образом, эффект исправления шкалы MLP проверен на повторных обучениях, а не только на калибровках одних фиксированных весов.

## Отдельная выборка против повторного использования

Ниже разность Cost(reuse_shift)−Cost(split_shift): отрицательная величина означает преимущество reuse. Числа выигрышей по моделям считаются после усреднения калибровок, отдельно показаны выигрыши по пяти средним сплитов.

{md_table(paired_table)}

Для GMSC, ε=0.1, 10:1 разность составляет {strict.mean_diff:.1f}, относительная экономия к separate_split — {strict.saving_pct:.2f}%; reuse выигрывает на {int(strict.wins_of_models)} из 50 пар моделей и на {int(strict.wins_of_5_splits)} из пяти сплитов. Для остальных бюджетов и стоимостей вывод строится по соответствующим строкам, а не переносится автоматически с этого режима. Частота выигрышей — описательная характеристика данных эксперимента.

Преимущество зависит и от способа поправки. В том же режиме при прямом экспоненциальном подборе порога reuse, напротив, дороже separate_split на {-direct_strict.saving_pct:.2f}% (разность {direct_strict.mean_diff:.1f}). Следовательно, результат 11.48% относится к однопараметрическому Gaussian-калибратору, а не ко всем способам подбора порога. Различаются также способы выделения бюджета калибровке в reuse.

## Стоимость и доля одобрений

![Стоимость и доля выдач](figures/approval_cost_10.png)

При 10:1 в {len(zero)} из 30 основных сочетаний метода, датасета и бюджета средняя доля одобрений равна нулю. Такие режимы явно отмечены; снижение стоимости до результата «отказать всем» не интерпретируется как сохранение кредитования. `reject_all_fraction` показывает долю реализаций с полным отказом, поскольку средняя доля одобрений может скрывать вырожденные отдельные повторы.

На UCI при ε=0.1 и 10:1 ни один основной вариант поправки не улучшает среднюю стоимость по сравнению с отказом всем. При ε=1 reuse_shift даёт долю одобрений лишь {uci1.loc['reuse_shift','approval_pct']:.4f}%: формальное преимущество над отказом всем равно всего {uci1.loc['reuse_shift','reject_all']-uci1.loc['reuse_shift','mean_cost']:.3f} единицы стоимости. Практически это тот же вырожденный режим. Прямой подбор при ε=1 сохраняет {uci1.loc['split_direct','approval_pct']:.2f}% одобрений для separate_split и {uci1.loc['reuse_direct','approval_pct']:.2f}% для reuse. При интерпретации основная экономия относительно плохой исходной модели отделяется от гораздо меньшего выигрыша относительно постоянной стратегии.

## Два параметра и прямой подбор

В контроле affine против shift при 10:1 двухпараметрическая поправка дороже в {worse_2d} из {len(cal_2d)} сочетаний датасета, ε и стратегии. Это результат фиксированных алгоритмов и настроек, а не доказательство универсальной непригодности коррекции наклона. Контроль оставлен во всех исходных режимах для сопоставимости, включая пограничный флаг GMSC при ε=10. Прямой подбор, совместный подбор трёх порогов и все стоимости приведены в полных таблицах; новый метод либо C по test не выбирались.

## Разделение источников случайности и ограничения

Расчёт содержит две вложенные случайности: десять обучений MLP и десять калибровок каждой модели. Калибровочная дисперсия оценивается внутри модели. Дисперсия средних по калибровке измеряется внутри сплита по десяти обученным моделям; она включает остаточную калибровочную вариацию. Описательный компонент обучения оценивается как max(0, Var(model_mean)−mean Var(calibration)/10). Это оценка моментов, а не доказательство нулевой дисперсии при усечении к нулю.

`mc_se_fixed_splits` характеризует только точность Монте-Карло среднего по случайностям алгоритма при этих пяти фиксированных сплитах. Сплиты перекрываются; 500 комбинаций обучения/калибровки не являются 500 независимыми выборками клиентов. Усы на графике стоимости — SD пяти средних по сплитам, не доверительные интервалы для популяции. Внутри сплита у MLP зафиксированы начальные веса и выборка батчей, поэтому разброс обучения условен на них.

Исходный повтор с неоднородной CPU/CUDA-историей отдельно исключён в таблицах *_excluding_original.csv. Направление средней разности изменилось в {len(switched)} из {len(contrasts)} полных парных сопоставлений; конкретные строки находятся в contrast_direction_changes.csv. Пограничные малые различия следует описывать по величине и разбросу, без заявления всеобщего преимущества одной стратегии.

## Совместные результаты LR и MLP

![Экономия внутри LR и MLP](figures/savings_lr_mlp.png)

Общая таблица `../tables/economics_repeated_models.csv` содержит повторные результаты обеих моделей. Для LR сохранена прежняя серия из 900 обучений и одной калибровки на модель; для MLP — 900 обучений и десяти калибровок. Поэтому дисперсии LR нельзя интерпретировать как отдельно измеренную калибровочную вариацию. Численное ε не делает гарантии моделей одинаковыми: LR использует чистую ε-DP, MLP — (ε,δ)-DP. Основной вывод — изменение стоимости относительно собственной базы и зависимость эффекта поправки от механизма обучения.

Сжатая общая таблица для 10:1 находится в `../tables/research_summary.csv`, полная MLP-таблица — в `../tables/strategies_mlp_repeated.csv`, все парные различия — в `../tables/economic_contrasts_mlp_repeated.csv`. Исходные таблицы прежней серии сохранены с прежними именами; новые имеют явную пометку repeated.

## Проверки и воспроизводимость

Проверены 900 источников, совпадение всех строк, меток и общих сплитов; test исключён из калибровки. FN и FP для всех 74 700 новых оценок независимо пересчитаны прямым сравнением тестовых логитов с сохранённым порогом. Все границы бюджета прошли проверку. Новая функция калибровки точно совпала с исходной функцией автора 2 в текущем окружении, включая пустые батчи.

Контроль исходного повтора: {check['equal_costs']} из 7 470 стоимостей совпали с ранее опубликованными; различаются {check['different_costs']}. Максимальное различие порогов {check['max_threshold_difference']:.3g}. Малые FP32-различия между окружениями оцениваются отдельно; старые и новые решения проверены на одних сохранённых логитах. Подробности — original_replay.json и original_replay_differences.csv.

Запуск: `python author2_mlp_repeats.py all --workers 4`. Готовые пары пропускаются через common.run_exists; fingerprint учитывает код вычислений, версии библиотек и хеши входных файлов. Каждый результат завершается атомарным JSON-маркером. Модели не переобучаются. Фактическое окружение записано в protocol.json.
'''
    (OUT/"conclusions.md").write_text(prose,encoding="utf-8")
    root_text = f'''# Результаты исследования: текущее состояние

Экономическая проверка расширенной серии MLP завершена: 900 моделей, 12 000 обучений калибраторов, 74 700 оценок при стоимости ошибок 5:1, 10:1 и 20:1. Проверены FN, FP, доли одобрений, разбиения и бюджеты. common.py и исходные модели не изменены.

На GMSC при ε=1 и 10:1 стоимость MLP снижается с {g.loc['baseline','mean_cost']:.1f} до {g.loc['split_shift','mean_cost']:.1f} при поправке на отдельной выборке и до {g.loc['reuse_shift','mean_cost']:.1f} при reuse. Для строгого бюджета ε=0.1 в этом сценарии reuse дешевле отдельной выборки на {strict.saving_pct:.2f}%, с выигрышем на {int(strict.wins_of_5_splits)} из пяти фиксированных сплитов. Общего преимущества reuse во всех режимах не утверждается.

Этот выигрыш относится к однопараметрической поправке. При прямом подборе порога в том же строгом режиме reuse дороже на {-direct_strict.saving_pct:.2f}%. На UCI при ε=0.1 и 10:1 улучшения относительно отказа всем не обнаружено; при ε=1 поправка b почти прекращает выдачи. Прямой подбор сохраняет около {uci1.loc['split_direct','approval_pct']:.2f}% / {uci1.loc['reuse_direct','approval_pct']:.2f}% одобрений для отдельной выборки / reuse.

Снижение стоимости оценивается вместе с долей выдач и обеими постоянными стратегиями. LR и MLP сравниваются по эффекту поправки внутри каждой модели: механизмы и гарантии приватности различаются. Открытые seeds и исследовательские диагностические артефакты помечены NONPRIVATE; бюджеты PRV не являются гарантией для публикации всех этих файлов.

- [Полный экономический разбор](results/author2_mlp_repeats/conclusions.md)
- [Исполненный ноутбук новой проверки](author2_mlp_repeats.ipynb)
- [Раздел автора 1: причины сдвига, Brier и клиппинг](results/author1_robustness/article_author1.md)
- [Общая таблица LR/MLP](results/tables/economics_repeated_models.csv)
- [Краткая таблица 10:1](results/tables/research_summary.csv)
- [Парные сравнения MLP](results/tables/economic_contrasts_mlp_repeated.csv)
- [Валидация новой серии](results/author2_mlp_repeats/validation.json)

Исходный экспериментальный протокол и дополнительная экономическая проверка повторных MLP выполнены. Дальнейший этап — объединение разделов в единый текст статьи, редактура и подготовка материалов защиты. Эта запись не объявляет общую статью и презентацию уже готовыми.
'''
    (ROOT/"RESULTS.md").write_text(root_text,encoding="utf-8")
    print("SHARED TABLES, FIGURES AND UPDATED CONCLUSIONS SAVED",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["test", "pilot", "run", "analyze", "report", "all"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage in ("test", "all"):
        self_test()
    if args.stage in ("pilot", "run", "all"):
        run(pilot=args.stage == "pilot", workers=args.workers)
    if args.stage in ("analyze", "all"):
        analyze()
    if args.stage == "report":
        report(pd.read_parquet(OUT/"trials.parquet"), pd.read_csv(OUT/"strategies.csv"),
               pd.read_csv(OUT/"contrasts.csv"), pd.read_csv(ROOT/"results/tables/economics_repeated_models.csv"))
