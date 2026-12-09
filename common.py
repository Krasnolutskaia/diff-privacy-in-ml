"""Shared experiment contract from spec_md.md, section 3 (Python 3.10/3.11).

Run ``python common.py`` once to prepare data/raw/*.csv and check invariants.
Notebooks use ONLY ``X, y, splits_df = load_dataset(name)``. row_id is the
zero-based CSV row position; source IDs never enter the feature matrix.

The explicitly listed grid contains 100 runs/model, not the stated 70:
2 datasets * 5 splits * (1 NP + 3 epsilons * 3 strategies). NP uses no_calib.
validate_runs checks that complete grid; extra ablations are not required.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd
from opacus.accountants import PRVAccountant
from sklearn.model_selection import StratifiedShuffleSplit

DATASETS = ["gmsc", "uci"]
SPLIT_SEEDS = {0: 42, 1: 43, 2: 44, 3: 45, 4: 46}
EPSILONS = [None, 0.1, 1.0, 10.0]
DELTA = {"gmsc": 1e-6, "uci": 1e-5}
COST_FN = 10.0
COST_FP = 1.0
T0_PROB = 1.0 / 11.0
T0_LOGIT = -math.log(10.0)
LOGIT_CLIP_B = 6.0
CAL_Q = 0.05
CAL_STEPS = 50

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RUNS_DIR = ROOT / "results" / "runs"
STRATEGIES = ("no_calib", "separate_split", "reuse")
_FILES = {"gmsc": "cs-training.csv", "uci": "UCI_Credit_Card.csv"}
_DIMS = {"gmsc": 12, "uci": 28}
_PRED_COLUMNS = ["row_id", "role", "y_true", "logit"]
_META_FIELDS = {
    "dataset", "model", "strategy", "split_id", "target_epsilon", "delta",
    "sigma_model", "q_model", "steps_model", "sigma_cal", "eps_model",
    "eps_cal", "verified_total_eps",
}
_MARGIN = 1e-4


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _check_dataset(name):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name!r}")


def _check_strategy(strategy):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}")


def _binary_y(values):
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or not np.isin(values, [0, 1]).all():
        raise ValueError("Labels must be a nonempty one-dimensional binary array")
    return values.astype(np.int8)


def _preprocess(name, frame):
    """Fixed, row-wise transforms: no fitting, quantiles or dataset statistics."""
    frame = frame.drop(columns=["Unnamed: 0", "ID"], errors="ignore")

    def numeric(column, *, fill_missing=False):
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if fill_missing:
            values = np.where(np.isnan(values), 0.0, values)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}.{column}: unexpected missing/nonfinite values")
        return values

    def scale(column, low, high, *, transform=None, fill_missing=False):
        values = np.clip(numeric(column, fill_missing=fill_missing), low, high)
        if transform is not None:
            values, low, high = transform(values), transform(low), transform(high)
        return 2.0 * (values - low) / (high - low) - 1.0

    if name == "gmsc":
        columns = [
            scale("RevolvingUtilizationOfUnsecuredLines", 0, 2),
            scale("age", 18, 100),
            scale("NumberOfTime30-59DaysPastDueNotWorse", 0, 15),
            scale("DebtRatio", 0, 10, transform=np.log1p),
            scale("MonthlyIncome", 0, 50000, transform=np.log1p, fill_missing=True),
            scale("NumberOfOpenCreditLinesAndLoans", 0, 40),
            scale("NumberOfTimes90DaysLate", 0, 15),
            scale("NumberRealEstateLoansOrLines", 0, 15),
            scale("NumberOfTime60-89DaysPastDueNotWorse", 0, 15),
            scale("NumberOfDependents", 0, 10, fill_missing=True),
            np.where(frame["MonthlyIncome"].isna(), 1.0, -1.0),
            np.where(frame["NumberOfDependents"].isna(), 1.0, -1.0),
        ]
        target = "SeriousDlqin2yrs"
    else:
        education = numeric("EDUCATION")
        education = np.where(np.isin(education, [1, 2, 3]), education, 4)
        marriage = numeric("MARRIAGE")
        marriage = np.where(np.isin(marriage, [1, 2]), marriage, 3)
        columns = [
            np.where(numeric("SEX") == 1, 1.0, -1.0),
            *(np.where(education == k, 1.0, -1.0) for k in range(1, 5)),
            *(np.where(marriage == k, 1.0, -1.0) for k in range(1, 4)),
            scale("LIMIT_BAL", 0, 1e6, transform=np.log1p),
            scale("AGE", 18, 90),
            # UCI has SIX repayment fields: PAY_0, PAY_2, ..., PAY_6 (no PAY_1).
            *(scale(f"PAY_{k}", -2, 8) for k in (0, 2, 3, 4, 5, 6)),
        ]

        def signed_log(values):
            return np.sign(values) * np.log1p(np.abs(values))

        columns.extend(scale(f"BILL_AMT{k}", -1e5, 1e6, transform=signed_log)
                       for k in range(1, 7))
        columns.extend(scale(f"PAY_AMT{k}", 0, 5e5, transform=np.log1p)
                       for k in range(1, 7))
        target = "default.payment.next.month"
    X = np.column_stack(columns).astype(np.float32) / np.float32(math.sqrt(_DIMS[name]))
    y = _binary_y(numeric(target))
    _check_features(name, X, y)
    return X, y


def _check_features(name, X, y):
    if X.shape != (len(y), _DIMS[name]) or X.dtype != np.float32:
        raise ValueError(f"{name}: incorrect feature shape/dtype")
    if not np.isfinite(X).all() or np.max(np.linalg.norm(X, axis=1)) > 1.0 + 1e-6:
        raise ValueError(f"{name}: nonfinite features or row norm exceeds 1 + 1e-6")


def _make_splits(y):
    """Only data preparation generates splits. Saved row IDs are original positions."""
    dummy = np.zeros(len(y), dtype=np.int8)
    frames = []
    for split_id, seed in SPLIT_SEEDS.items():
        full, test = next(StratifiedShuffleSplit(
            n_splits=1, test_size=0.20, random_state=seed).split(dummy, y))
        model, cal = next(StratifiedShuffleSplit(
            n_splits=1, test_size=0.10, random_state=seed + 1000
        ).split(dummy[full], y[full]))
        role_full = np.full(len(y), "train_full", dtype="<U11")
        role_full[test] = "test"
        role_sep = np.full(len(y), "test", dtype="<U11")
        role_sep[full[model]] = "train_model"
        role_sep[full[cal]] = "train_cal"
        frames.append(pd.DataFrame(dict(
            row_id=np.arange(len(y), dtype=np.int64),
            split_id=np.full(len(y), split_id, dtype=np.int8),
            role_full=role_full, role_sep=role_sep)))
    return pd.concat(frames, ignore_index=True)


def _atomic_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet.tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        frame.to_parquet(temporary, index=False, engine="pyarrow")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_all_data(raw_dir=None, processed_dir=None):
    """Create the four specified parquet files, deterministically, from data/raw.

    Optional directories support isolated tests. Re-running rebuilds the same
    rows/features/splits; it never fits a transform to train or test statistics.
    """
    raw_dir = RAW_DIR if raw_dir is None else Path(raw_dir)
    processed_dir = PROCESSED_DIR if processed_dir is None else Path(processed_dir)
    missing = [str(raw_dir / filename) for filename in _FILES.values()
               if not (raw_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError("Put both original CSV files in data/raw/: " + ", ".join(missing))
    for name in DATASETS:
        X, y = _preprocess(name, pd.read_csv(raw_dir / _FILES[name]))
        features = pd.DataFrame(X, columns=[f"f{k}" for k in range(X.shape[1])])
        features.insert(0, "y_true", y)
        features.insert(0, "row_id", np.arange(len(y), dtype=np.int64))
        _atomic_parquet(features, processed_dir / f"{name}_features.parquet")
        _atomic_parquet(_make_splits(y), processed_dir / f"{name}_splits.parquet")


def load_dataset(name, processed_dir=None):
    """Read ONLY prepared files; return (X float32, y int8, splits_df).

    X and y are in row_id order. For a chosen split_id use role_full for
    no_calib/reuse, or role_sep for separate_split; do not generate new splits.
    """
    _check_dataset(name)
    directory = PROCESSED_DIR if processed_dir is None else Path(processed_dir)
    paths = [directory / f"{name}_{kind}.parquet" for kind in ("features", "splits")]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(
            f"Prepared files for {name} are missing in {directory}. "
            "Place the CSV files in data/raw/ and run `python common.py` first.")
    features, splits = (pd.read_parquet(path) for path in paths)
    columns = [f"f{k}" for k in range(_DIMS[name])]
    if list(features.columns) != ["row_id", "y_true", *columns]:
        raise ValueError(f"{name}: invalid prepared feature columns")
    features = features.sort_values("row_id").reset_index(drop=True)
    if features["row_id"].dtype != np.int64 or not np.array_equal(
        features["row_id"], np.arange(len(features))
    ) or features["y_true"].dtype != np.int8:
        raise ValueError(f"{name}: invalid prepared row IDs or target dtype")
    X, y = features[columns].to_numpy(), _binary_y(features["y_true"])
    _check_features(name, X, y)
    if list(splits.columns) != ["row_id", "split_id", "role_full", "role_sep"]:
        raise ValueError(f"{name}: invalid prepared split columns")
    if splits["row_id"].dtype != np.int64 or splits["split_id"].dtype != np.int8:
        raise ValueError(f"{name}: invalid split ID dtypes")
    if len(splits) != len(y) * len(SPLIT_SEEDS) or set(splits["split_id"]) != set(SPLIT_SEEDS):
        raise ValueError(f"{name}: expected exactly five complete splits")
    splits = splits.sort_values(["split_id", "row_id"]).reset_index(drop=True)
    for split_id in SPLIT_SEEDS:
        part = splits.loc[splits["split_id"] == split_id]
        if not np.array_equal(part["row_id"], np.arange(len(y))):
            raise ValueError(f"{name}/{split_id}: duplicate or missing split rows")
        if set(part["role_full"]) != {"train_full", "test"} or set(part["role_sep"]) != {
            "train_model", "train_cal", "test"
        }:
            raise ValueError(f"{name}/{split_id}: invalid roles")
        if not np.array_equal(part["role_full"] == "test", part["role_sep"] == "test"):
            raise ValueError(f"{name}/{split_id}: test membership disagrees across strategies")
    return X, y, splits


def plan_lr_eps(strategy, target_eps):
    """Return (eps_model, eps_cal), using parallel or sequential pure-DP composition."""
    _check_strategy(strategy)
    if target_eps is None:
        return None, 0.0
    eps = _positive(target_eps, "target_eps")
    return {"no_calib": (eps, 0.0), "separate_split": (eps, eps),
            "reuse": (0.9 * eps, 0.1 * eps)}[strategy]


def _prv_epsilon(history, delta):
    accountant = PRVAccountant()
    accountant.history = list(history)
    eps = float(accountant.get_epsilon(delta=delta))
    if not math.isfinite(eps):
        raise RuntimeError("PRVAccountant returned a nonfinite epsilon")
    return max(0.0, eps)


def _find_sigma(target, q, steps, delta, extra=()):
    """Binary search with PRV, returning the feasible upper endpoint."""
    def evaluate(sigma):
        return _prv_epsilon([(sigma, q, steps), *extra], delta)

    low, high = 0.0, 10.0
    eps_high = evaluate(high)
    while eps_high > target:
        low, high = high, high * 2.0
        if high > 1e6:
            raise ValueError("PRV noise search exceeded sigma=1e6")
        eps_high = evaluate(high)
    for _ in range(60):
        if high - low <= 1e-4 * max(1.0, high):
            break
        middle = (low + high) / 2.0
        eps_middle = evaluate(middle)
        if eps_middle <= target:
            high, eps_high = middle, eps_middle
        else:
            low = middle
    return high, eps_high


@lru_cache(maxsize=256)
def _mlp_plan(dataset, strategy, eps, n_train, batch_size, epochs):
    q, steps = batch_size / n_train, epochs * (n_train // batch_size)
    delta, limit = DELTA[dataset], eps - _MARGIN
    sigma_cal, eps_cal, extra = None, 0.0, ()
    if strategy != "no_calib":
        cal_limit = 0.3 * eps if strategy == "reuse" else limit
        sigma_cal, eps_cal = _find_sigma(cal_limit, CAL_Q, CAL_STEPS, delta)
        if strategy == "reuse":
            extra = ((sigma_cal, CAL_Q, CAL_STEPS),)
    sigma_model, eps_composed = _find_sigma(limit, q, steps, delta, extra)
    total = eps_composed if extra else max(eps_composed, eps_cal)
    if total > limit:
        raise RuntimeError("PRV budget verification failed")
    return dict(sigma_model=sigma_model, sigma_cal=sigma_cal,
                q_model=q, steps_model=steps, verified_total_eps=total)


def plan_mlp_sigmas(dataset, strategy, target_eps, n_train, batch_size, epochs):
    """Plan the exact sampling rate/step count specified in section 3.3.

    n_train is the actual model-training subset size (90% for separate_split).
    q_model=batch_size/n_train; steps_model=epochs*(n_train//batch_size).
    Training must use these same sampling/step parameters. Calibration uses
    CAL_Q/CAL_STEPS; reuse is verified on the JOINT history at DELTA[dataset].
    Returns the five specified fields; target_eps=None denotes the NP baseline.
    """
    _check_dataset(dataset)
    _check_strategy(strategy)
    n_train = _positive_int(n_train, "n_train")
    batch_size = _positive_int(batch_size, "batch_size")
    epochs = _positive_int(epochs, "epochs")
    if batch_size > n_train:
        raise ValueError("batch_size must not exceed n_train")
    if target_eps is None:
        return dict(sigma_model=None, sigma_cal=None, q_model=batch_size / n_train,
                    steps_model=epochs * (n_train // batch_size), verified_total_eps=None)
    eps = _positive(target_eps, "target_eps")
    if eps <= _MARGIN:
        raise ValueError("target_eps must exceed the verification margin 1e-4")
    return dict(_mlp_plan(dataset, strategy, eps, n_train, batch_size, epochs))


def make_run_id(dataset, model, strategy, target_eps, split_id):
    """Canonical filename stem; NP has the single strategy no_calib."""
    _check_dataset(dataset)
    if model not in ("lr", "mlp"):
        raise ValueError("model must be 'lr' or 'mlp'")
    if isinstance(split_id, bool) or not isinstance(split_id, Integral) or split_id not in SPLIT_SEEDS:
        raise ValueError("split_id must be an integer from 0 to 4")
    if strategy == "ablation_clip_only":
        if model != "mlp" or target_eps is not None:
            raise ValueError("Clipping-only ablation is an MLP without a DP guarantee")
    else:
        _check_strategy(strategy)
        if target_eps is None and strategy != "no_calib":
            raise ValueError("The single NP baseline uses no_calib")
    tag = "NP" if target_eps is None else str(_positive(target_eps, "target_eps")).replace(".", "p")
    return f"{dataset}__{model}__{strategy}__eps{tag}__split{split_id}"


def expected_run_ids(model):
    """The explicitly specified grid is 100 pairs/model; 70 is an arithmetic typo."""
    if model not in ("lr", "mlp"):
        raise ValueError("model must be 'lr' or 'mlp'")
    return [make_run_id(name, model, strategy, eps, split_id)
            for name in DATASETS for split_id in SPLIT_SEEDS for eps in EPSILONS
            for strategy in (("no_calib",) if eps is None else STRATEGIES)]


def _run_paths(run_id, runs_dir=None):
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or any(
        c in run_id for c in ("/", "\\", ":")
    ):
        raise ValueError("run_id must be a filename stem without a path")
    directory = RUNS_DIR if runs_dir is None else Path(runs_dir)
    return directory / f"{run_id}.parquet", directory / f"{run_id}.json"


def run_exists(run_id, runs_dir=None):
    """True only if both final files exist (temporary files do not count)."""
    return all(path.is_file() for path in _run_paths(run_id, runs_dir))


def _check_meta(run_id, meta):
    if not isinstance(meta, dict) or not _META_FIELDS.issubset(meta):
        raise ValueError(f"Metadata must contain all fields: {sorted(_META_FIELDS)}")
    json.dumps(meta, allow_nan=False)
    expected = make_run_id(*(meta[k] for k in (
        "dataset", "model", "strategy", "target_epsilon", "split_id")))
    if run_id != expected:
        raise ValueError("Run ID disagrees with metadata")
    eps = meta["target_epsilon"]
    if eps is None:
        if meta["verified_total_eps"] is not None:
            raise ValueError("NP/ablation must have verified_total_eps=null")
        return
    eps = _positive(eps, "target_epsilon")
    total = meta["verified_total_eps"]
    if isinstance(total, bool) or not isinstance(total, Real) or not math.isfinite(total):
        raise ValueError("verified_total_eps must be finite")
    if total < 0 or total > eps + 1e-3:
        raise ValueError("verified_total_eps exceeds target_epsilon + 1e-3")
    if meta["model"] == "lr":
        if meta["delta"] != 0.0:
            raise ValueError("LR must use delta=0.0")
        for key, planned in zip(("eps_model", "eps_cal"), plan_lr_eps(meta["strategy"], eps)):
            if not isinstance(meta[key], Real) or not math.isclose(meta[key], planned, abs_tol=1e-12):
                raise ValueError(f"LR {key} disagrees with plan_lr_eps")
    else:
        if meta["delta"] != DELTA[meta["dataset"]]:
            raise ValueError("MLP delta disagrees with DELTA[dataset]")
        _positive(meta["sigma_model"], "sigma_model")
        if _positive(meta["q_model"], "q_model") > 1:
            raise ValueError("q_model exceeds 1")
        _positive_int(meta["steps_model"], "steps_model")
        if meta["strategy"] == "no_calib":
            if meta["sigma_cal"] is not None:
                raise ValueError("no_calib must have sigma_cal=null")
        else:
            _positive(meta["sigma_cal"], "sigma_cal")


def _check_predictions(frame, meta, dataset):
    _, y, splits = dataset
    if len(frame.columns) != 4 or set(frame.columns) != set(_PRED_COLUMNS):
        raise ValueError(f"Prediction columns must be {_PRED_COLUMNS}")
    if len(frame) != len(y):
        raise ValueError(f"Expected all {len(y)} dataset rows, got {len(frame)}")
    if not pd.api.types.is_integer_dtype(frame["row_id"]) or frame["row_id"].isna().any():
        raise ValueError("row_id must contain integer positions")
    ordered = frame.sort_values("row_id")
    if not np.array_equal(ordered["row_id"], np.arange(len(y))):
        raise ValueError("row_id must cover every dataset row exactly once")
    if not np.array_equal(ordered["y_true"], y):
        raise ValueError("y_true disagrees with the source dataset")
    if not pd.api.types.is_numeric_dtype(frame["logit"]) or not np.isfinite(
        frame["logit"].to_numpy(dtype=float)
    ).all():
        raise ValueError("logit contains NaN/inf or nonnumeric values")
    part = splits.loc[splits["split_id"] == meta["split_id"]]
    role_column = "role_sep" if meta["strategy"] == "separate_split" else "role_full"
    if not np.array_equal(ordered["role"], part[role_column]):
        raise ValueError("Prediction roles disagree with the saved common split")


def save_run(run_id, df_pred, meta_dict, *, runs_dir=None, processed_dir=None):
    """Validate complete predictions and save parquet + JSON completion marker.

    Each file is atomically replaced. Remove the old JSON marker before
    publishing parquet, so an interrupted overwrite is not a completed run.
    """
    meta = {k: v.item() if isinstance(v, np.generic) else v for k, v in meta_dict.items()}
    _check_meta(run_id, meta)
    _check_predictions(df_pred, meta, load_dataset(meta["dataset"], processed_dir))
    parquet, sidecar = _run_paths(run_id, runs_dir)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=parquet.parent, suffix=".json.tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        temporary.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        sidecar.unlink(missing_ok=True)
        _atomic_parquet(df_pred.loc[:, _PRED_COLUMNS], parquet)
        os.replace(temporary, sidecar)
    finally:
        temporary.unlink(missing_ok=True)
    return parquet, sidecar


def _read_run(run_id, runs_dir):
    if not run_exists(run_id, runs_dir):
        raise FileNotFoundError(f"Incomplete or missing parquet/JSON pair: {run_id}")
    parquet, sidecar = _run_paths(run_id, runs_dir)
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    _check_meta(run_id, meta)
    return pd.read_parquet(parquet), meta


def load_run(run_id, *, runs_dir=None, processed_dir=None):
    """Return (df_pred, meta_dict), validating the pair against prepared data."""
    frame, meta = _read_run(run_id, runs_dir)
    _check_predictions(frame, meta, load_dataset(meta["dataset"], processed_dir))
    return frame, meta


def validate_runs(model, *, runs_dir=None, processed_dir=None):
    """Check every expected pair; raise AssertionError listing all problems.

    Checks complete row coverage, saved split roles, finite logits and verified
    budgets. The explicit experiment grid requires 100 pairs (see module doc).
    Extra ablation files are ignored. Return True when all checks pass.
    """
    run_ids = expected_run_ids(model)
    problems, datasets = [], {}
    for name in DATASETS:
        try:
            datasets[name] = load_dataset(name, processed_dir)
        except (ValueError, TypeError, OSError) as exc:
            problems.append(f"{name}: {exc}")
    for run_id in run_ids:
        try:
            frame, meta = _read_run(run_id, runs_dir)
            if meta["dataset"] in datasets:
                _check_predictions(frame, meta, datasets[meta["dataset"]])
        except (ValueError, TypeError, KeyError, OSError) as exc:
            problems.append(f"{run_id}: {exc}")
    if problems:
        raise AssertionError(f"{model}: {len(problems)} validation problems:\n" + "\n".join(problems))
    return True


def _self_tests():
    for name in DATASETS:
        X, y, splits = load_dataset(name)
        assert np.isfinite(X).all() and np.max(np.linalg.norm(X, axis=1)) <= 1.0 + 1e-6
        test_sets = []
        for split_id in SPLIT_SEEDS:
            part = splits.loc[splits["split_id"] == split_id]
            groups = [part.loc[part["role_sep"] == role, "row_id"].to_numpy()
                      for role in ("train_model", "train_cal", "test")]
            assert all(not np.intersect1d(groups[i], groups[j]).size
                       for i, j in ((0, 1), (0, 2), (1, 2)))
            assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(y)))
            assert len(groups[2]) == math.ceil(0.2 * len(y))
            assert len(groups[1]) == math.ceil(0.1 * (len(y) - len(groups[2])))
            test_sets.append(tuple(groups[2]))
        assert len(set(test_sets)) == 5
        # A row's features must not change when all other rows are absent.
        raw = pd.read_csv(RAW_DIR / _FILES[name])
        single, _ = _preprocess(name, raw.iloc[:1])
        assert np.array_equal(single[0], X[0])
        batch = 512 if name == "gmsc" else 256
        for eps in (1.0, 0.1):
            for strategy in STRATEGIES:
                role = "role_sep" if strategy == "separate_split" else "role_full"
                train_role = "train_model" if strategy == "separate_split" else "train_full"
                n_train = int(((splits["split_id"] == 0) & (splits[role] == train_role)).sum())
                plan = plan_mlp_sigmas(name, strategy, eps, n_train, batch, 10)
                assert plan["q_model"] == batch / n_train
                assert plan["steps_model"] == 10 * (n_train // batch)
                history = [(plan["sigma_model"], plan["q_model"], plan["steps_model"])]
                if strategy == "reuse":
                    cal = (plan["sigma_cal"], CAL_Q, CAL_STEPS)
                    assert _prv_epsilon([cal], DELTA[name]) <= 0.3 * eps
                    history.append(cal)
                elif strategy == "separate_split":
                    assert _prv_epsilon([(plan["sigma_cal"], CAL_Q, CAL_STEPS)], DELTA[name]) <= eps
                assert _prv_epsilon(history, DELTA[name]) <= eps - _MARGIN
                assert plan["verified_total_eps"] <= eps - _MARGIN
    assert plan_lr_eps("no_calib", 1.0) == (1.0, 0.0)
    assert plan_lr_eps("separate_split", 1.0) == (1.0, 1.0)
    assert plan_lr_eps("reuse", 1.0) == (0.9, 0.1)


if __name__ == "__main__":
    prepare_all_data()
    _self_tests()
    print("common.py: data/processed/ created and all self-tests passed!")
