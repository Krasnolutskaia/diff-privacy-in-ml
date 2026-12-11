"""Author 1 extension: independent DP noise repeats and NONPRIVATE clipping diagnostics.

Original common.py, predictions, and notebooks remain unchanged. Each repeat has
its own standard common.py run directory. The PRV budget describes ONE model;
it is not a joint guarantee for publishing all experimental models/diagnostics.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import time
import warnings
from importlib.metadata import version
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset
from opacus import GradSampleModule, PrivacyEngine
from opacus.accountants import PRVAccountant
from opacus.data_loader import DPDataLoader
from opacus.grad_sample import register_grad_sampler
from opacus.optimizers import DPOptimizer
from opacus.optimizers.optimizer import (_check_processed_flag, _generate_noise,
                                         _mark_as_processed)
from scipy.special import expit
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             roc_auc_score)

import common

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "author1_robustness"
REPEATS = OUT / "repeats"
CLIPPING = OUT / "clipping_NONPRIVATE"
STRATEGIES = ("no_calib", "separate_split", "reuse")
EPOCHS, LR = 10, 1e-3
BATCH = {"gmsc": 512, "uci": 256}
FROZEN_COMMON = "c0ba0f37398345546ba68e673a0f5208e05cce610ed6c6e3d521e6e2e521c657"
PRIVACY_NOTE = ("Research-only NONPRIVATE release: reproducible public seeds, full-data predictions, "
                "test diagnostics and individual gradient statistics are published. PRV budgets "
                "describe each underlying randomized training/calibration mechanism with hidden "
                "randomness, not the published artifacts or their joint release. secure_mode=False.")
torch.set_num_threads(2)
# Match the original FP32 arithmetic; batched models never share parameters.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
warnings.filterwarnings("ignore", message="Secure RNG turned off.*")
warnings.filterwarnings("ignore", message="Full backward hook is firing.*")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@lru_cache(maxsize=2)
def dataset(name):
    return common.load_dataset(name)


def roles_and_train(name, split, strategy):
    X, y, splits = dataset(name)
    part = splits.loc[splits.split_id == split].sort_values("row_id")
    roles = part["role_sep" if strategy == "separate_split" else "role_full"].to_numpy()
    train = np.flatnonzero(roles == ("train_model" if strategy == "separate_split" else "train_full"))
    assert not np.any(roles[train] == "test")
    return X, y, roles, train


@lru_cache(maxsize=None)
def budget(name, strategy, eps, n):
    # Reuse the frozen original planner's exact sigmas; independently recheck
    # their PRV composition below. Avoid repeating its expensive binary search.
    rid = common.make_run_id(name, "mlp", strategy, eps, 0)
    source = ROOT / "results" / "runs" / f"{rid}.json"
    if source.exists():
        meta = json.loads(source.read_text(encoding="utf-8"))
        assert meta["n_train"] == n and meta["batch_size"] == BATCH[name] and meta["epochs"] == EPOCHS
        assert meta["q_model"] == BATCH[name]/n and meta["steps_model"] == EPOCHS*(n//BATCH[name])
        fields = ("sigma_model", "sigma_cal", "q_model", "steps_model", "verified_total_eps")
        plan = {key: meta[key] for key in fields}
        plan["budget_source_run_id"], plan["budget_source_sha256"] = rid, sha(source)
    else:
        plan = common.plan_mlp_sigmas(name, strategy, eps, n, BATCH[name], EPOCHS)
    acc = PRVAccountant()
    acc.history = [(plan["sigma_model"], plan["q_model"], plan["steps_model"])]
    eps_model = float(acc.get_epsilon(delta=common.DELTA[name]))
    eps_cal = 0.0
    if plan["sigma_cal"] is not None:
        acc.history = [(plan["sigma_cal"], common.CAL_Q, common.CAL_STEPS)]
        eps_cal = float(acc.get_epsilon(delta=common.DELTA[name]))
    if strategy == "reuse":
        acc.history.insert(0, (plan["sigma_model"], plan["q_model"], plan["steps_model"]))
        total = float(acc.get_epsilon(delta=common.DELTA[name]))
    else:
        total = max(eps_model, eps_cal)
    assert total <= eps - 1e-4 and math.isclose(total, plan["verified_total_eps"], abs_tol=1e-10)
    return dict(plan, eps_model=eps_model, eps_cal=eps_cal)


class MLP(nn.Sequential):
    def __init__(self, d):
        super().__init__(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32),
                         nn.ReLU(), nn.Linear(32, 1))


class ModelLinear(nn.Module):
    """Independent linear layers, model axis separate from the sample axis."""
    def __init__(self, layers):
        super().__init__()
        self.weight = nn.Parameter(torch.stack([x.weight.detach().clone() for x in layers]))
        self.bias = nn.Parameter(torch.stack([x.bias.detach().clone() for x in layers]))

    def forward(self, x):
        return torch.bmm(x.transpose(0, 1), self.weight.transpose(1, 2)).transpose(0, 1) + self.bias


@register_grad_sampler(ModelLinear)
def model_linear_grad_sample(layer, activations, backprops):
    return {layer.weight: torch.einsum("bmo,bmi->bmoi", backprops, activations[0]),
            layer.bias: backprops}


class ModelMLP(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.count = len(models)
        self.layers = nn.Sequential(ModelLinear([m[0] for m in models]), nn.ReLU(),
                                    ModelLinear([m[2] for m in models]), nn.ReLU(),
                                    ModelLinear([m[4] for m in models]))

    def forward(self, x):
        return self.layers(x[:, None, :].expand(-1, self.count, -1)).squeeze(-1)


class GradientStats:
    """NONPRIVATE sufficient statistics over gradient OBSERVATIONS, not people."""
    def __init__(self):
        self.epochs = {}

    def record(self, norms, factors, labels, epoch, bound):
        # Reduce both classes together; no per-step device synchronization or
        # dynamically sized GPU indexing. Accumulate batch sums in float64.
        assert norms.shape[1] == 1
        norm, factor = norms[:, 0], factors[:, 0]
        features = torch.stack((torch.ones_like(norm), norm, norm**2,
                                (factor < 1).float(), factor, norm*factor), dim=1)
        sums = (torch.stack((1-labels, labels)) @ features).detach().double()
        if epoch not in self.epochs:
            self.epochs[epoch] = torch.zeros_like(sums)
        self.epochs[epoch].add_(sums)

    def frame(self):
        rows = []
        for epoch, sums in self.epochs.items():
            for label, v in enumerate(sums.cpu().tolist()):
                rows.append(dict(epoch=epoch, y_true=label, observations=int(v[0]),
                    norm_sum=v[1], norm_sq_sum=v[2], clipped_count=int(v[3]),
                    retained_sum=v[4], postclip_norm_sum=v[5]))
        raw = pd.DataFrame(rows)
        sums = ["observations", "norm_sum", "norm_sq_sum", "clipped_count", "retained_sum", "postclip_norm_sum"]
        epoch = raw.groupby(["epoch", "y_true"], as_index=False)[sums].sum()
        total = raw.groupby("y_true", as_index=False)[sums].sum().assign(epoch=0)
        df = pd.concat([epoch, total], ignore_index=True)
        df["mean_preclip_norm"] = df.norm_sum / df.observations
        df["clipped_fraction"] = df.clipped_count / df.observations
        df["mean_retained_fraction"] = df.retained_sum / df.observations
        df["mean_removed_fraction"] = 1 - df.mean_retained_fraction
        df["mean_postclip_norm"] = df.postclip_norm_sum / df.observations
        df["privacy_status"] = "NONPRIVATE public-data gradient diagnostics"
        return df


class IndependentDPOptimizer(DPOptimizer):
    """Stock Opacus semantics with an INDEPENDENT clip/noise operation per model.

    The model axis must never enter a norm or an averaging denominator. Tests
    below compare per-sample gradients, Adam updates and noise with stock Opacus.
    """
    def __init__(self, optimizer, generators, stats=None, **kwargs):
        super().__init__(optimizer, **kwargs)
        self.generators, self.stats = generators, stats
        self.labels, self.epoch = None, 0

    def clip_and_accumulate(self):
        samples = self.grad_samples
        b, m = samples[0].shape[:2]
        norms = torch.stack([g.reshape(b, m, math.prod(g.shape[2:])).norm(2, dim=-1)
                             for g in samples], dim=-1).norm(2, dim=-1)
        factors = (self.max_grad_norm / (norms + 1e-6)).clamp(max=1.)
        if self.stats is not None:
            self.stats.record(norms, factors, self.labels, self.epoch, self.max_grad_norm)
        for p in self.params:
            _check_processed_flag(p.grad_sample)
            g = self._get_flat_grad_sample(p)
            clipped = torch.einsum("bm,bm...->m...", factors, g)
            p.summed_grad = clipped if p.summed_grad is None else p.summed_grad + clipped
            _mark_as_processed(p.grad_sample)

    def add_noise(self):
        for p in self.params:
            _check_processed_flag(p.summed_grad)
            noise = torch.stack([_generate_noise(
                std=self.noise_multiplier * self.max_grad_norm, reference=p.summed_grad[m],
                generator=g, secure_mode=False) for m, g in enumerate(self.generators)])
            p.grad = p.summed_grad + noise
            _mark_as_processed(p.summed_grad)


class BatchDataset(TensorDataset):
    def __getitems__(self, indices):
        return tuple(t[indices] for t in self.tensors)


def identity(batch):
    return batch


def seed_for(*items):
    return int.from_bytes(hashlib.sha256("|".join(map(str, items)).encode()).digest()[:8], "little") % (2**63 - 1)


def make_model(d, split_seed, count, device):
    torch.manual_seed(split_seed)
    base = MLP(d)  # CPU initialization identical to the original notebook.
    return ModelMLP([copy.deepcopy(base) for _ in range(count)]).to(device)


def fit(X, y, train, split, noise_seeds, sigma, *, C=1., stats=None, epochs=EPOCHS, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed, size = common.SPLIT_SEEDS[split], 512 if len(X) == 150000 else 256
    n, m = len(train), len(noise_seeds)
    q, per_epoch = size / n, n // size
    data = BatchDataset(torch.as_tensor(X[train], device=device),
                        torch.as_tensor(y[train], dtype=torch.float32, device=device))
    loader = DPDataLoader(data, sample_rate=q, generator=torch.Generator().manual_seed(seed + 10000),
                          collate_fn=identity, num_workers=0)
    loader.batch_sampler.steps = per_epoch
    raw = make_model(X.shape[1], seed, m, device)
    base = torch.optim.Adam(raw.parameters(), lr=LR)
    engine = PrivacyEngine(accountant="prv", secure_mode=False)
    model, _, loader = engine.make_private(module=raw, optimizer=base, data_loader=loader,
        noise_multiplier=sigma, max_grad_norm=C, poisson_sampling=False)
    generators = [torch.Generator(device=device).manual_seed(s) for s in noise_seeds]
    optimizer = IndependentDPOptimizer(base, generators=generators, stats=stats,
        noise_multiplier=sigma, max_grad_norm=C, expected_batch_size=size)
    optimizer.attach_step_hook(engine.accountant.get_optimizer_hook_fn(sample_rate=q))
    model.forbid_grad_accumulation()
    started, steps = time.perf_counter(), 0
    for epoch in range(1, epochs + 1):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            z = model(xb)
            loss = F.binary_cross_entropy_with_logits(z, yb[:, None].expand(-1, m), reduction="none").sum(dim=1).mean() if len(yb) else z.sum()
            loss.backward()
            optimizer.labels, optimizer.epoch = yb, epoch
            optimizer.step()
            steps += 1
        if epoch in (1, 5, epochs):
            print(f"  epoch={epoch}/{epochs}, models={m}, steps={steps}, seconds={time.perf_counter()-started:.1f}", flush=True)
    assert steps == epochs * per_epoch
    assert engine.accountant.history == [(float(sigma), q, steps)]
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(torch.as_tensor(X[i:i+4096], device=device)).cpu()
                            for i in range(0, len(X), 4096)]).numpy()
    assert logits.shape == (len(y), m) and np.isfinite(logits).all()
    return logits, dict(actual_history=engine.accountant.history, device=str(device),
                        elapsed_seconds=time.perf_counter()-started, batched_models=m)


def self_test(device=None):
    """Compare against independent stock Opacus models, including empty batches."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checks = []
    for sigma, C, count in ((0., .5, 2), (1.7, 1., 2), (1.7, 5., 2), (1.7, 1., 9)):
        torch.manual_seed(123)
        models = [MLP(4).to(device) for _ in range(count)]
        stacked = GradSampleModule(ModelMLP(copy.deepcopy(models)).to(device))
        individual = [GradSampleModule(x) for x in models]
        seeds = [701+101*m for m in range(count)]
        ordinary = [DPOptimizer(torch.optim.Adam(x.parameters(), lr=LR), noise_multiplier=sigma,
            max_grad_norm=C, expected_batch_size=7,
            generator=torch.Generator(device=device).manual_seed(s)) for x, s in zip(individual, seeds)]
        opt = IndependentDPOptimizer(torch.optim.Adam(stacked.parameters(), lr=LR),
            noise_multiplier=sigma, max_grad_norm=C, expected_batch_size=7,
            generators=[torch.Generator(device=device).manual_seed(s) for s in seeds])
        for b in (7, 5, 0, 9):
            x, y = torch.randn(b, 4, device=device), torch.randint(0, 2, (b,), device=device).float()
            opt.zero_grad(set_to_none=True)
            z = stacked(x)
            (F.binary_cross_entropy_with_logits(z, y[:, None].expand(-1, count), reduction="none").sum(1).mean() if b else z.sum()).backward()
            for m, (model, optimizer) in enumerate(zip(individual, ordinary)):
                optimizer.zero_grad(set_to_none=True)
                zi = model(x).flatten()
                torch.testing.assert_close(z[:, m], zi, atol=2e-6, rtol=2e-5)
                (F.binary_cross_entropy_with_logits(zi, y) if b else zi.sum()).backward()
                for p, pi in zip(stacked.parameters(), model.parameters()):
                    torch.testing.assert_close(p.grad_sample[:, m], pi.grad_sample, atol=2e-6, rtol=2e-5)
                optimizer.step()
            opt.step()
            for m, model in enumerate(individual):
                for p, pi in zip(stacked.parameters(), model.parameters()):
                    torch.testing.assert_close(p[m], pi, atol=3e-6, rtol=3e-5)
            checks.append(dict(sigma=sigma, C=C, models=count, batch=b, equivalent=True))
    # A direct per-person autograd check, independent of Opacus's own sampler.
    torch.manual_seed(5)
    raw = MLP(4).to(device)
    wrapped = GradSampleModule(ModelMLP([copy.deepcopy(raw)]).to(device))
    x, y = torch.randn(3, 4, device=device), torch.tensor([0., 1., 0.], device=device)
    F.binary_cross_entropy_with_logits(wrapped(x).flatten(), y).backward()
    for i in range(3):
        raw.zero_grad()
        F.binary_cross_entropy_with_logits(raw(x[i:i+1]).flatten(), y[i:i+1]).backward()
        for p, pi in zip(wrapped.parameters(), raw.parameters()):
            torch.testing.assert_close(p.grad_sample[i, 0], pi.grad, atol=2e-6, rtol=2e-5)
    stats = GradientStats()
    norms = torch.tensor([[.2], [2.], [3.], [.5]], device=device)
    factors = (1/(norms+1e-6)).clamp(max=1.)
    labels = torch.tensor([0., 1., 1., 0.], device=device)
    for _ in range(3):
        stats.record(norms, factors, labels, 1, 1.)
    tab = stats.frame().query("epoch == 0").set_index("y_true")
    assert tab.observations.tolist() == [6, 6]
    np.testing.assert_allclose(tab.mean_preclip_norm, [.35, 2.5], atol=1e-6)
    np.testing.assert_allclose(tab.clipped_fraction, [0., 1.], atol=1e-6)
    np.testing.assert_allclose(tab.mean_retained_fraction, [1., float(factors[1:3].mean())], atol=1e-6)
    assert sha(ROOT / "common.py") == FROZEN_COMMON
    result = dict(device=str(device), torch=torch.__version__, checks=checks,
                  autograd_check=True, gradient_aggregation_check=True, common_unchanged=True)
    atomic_json(OUT / f"self_test_{device.type}.json", result)
    print(f"SELF TEST PASSED ({device}): individual gradients, noise, clipping, Adam, empty batches", flush=True)
    return result


def repeat_dir(r):
    return REPEATS / f"repeat_{r:02d}" / "runs"


def bootstrap():
    """Reuse original 90 DP models and share NP references without retraining."""
    assert sha(ROOT / "common.py") == FROZEN_COMMON
    common.validate_runs("mlp")
    integrity = OUT / "original_integrity.json"
    if not integrity.exists():
        protected = [ROOT / "common.py", ROOT / "author1_mlp.ipynb"] + list((ROOT / "results" / "runs").glob("*")) + list((ROOT / "data" / "processed").glob("*.parquet"))
        atomic_json(integrity, {str(p.relative_to(ROOT)): sha(p) for p in protected if p.is_file()})
    for r in range(10):
        dest = repeat_dir(r)
        dest.mkdir(parents=True, exist_ok=True)
        for rid in common.expected_run_ids("mlp"):
            src = ROOT / "results" / "runs" / rid
            meta = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
            if r and meta["target_epsilon"] is not None:
                continue
            if common.run_exists(rid, runs_dir=dest):
                continue
            shutil.copyfile(src.with_suffix(".parquet"), dest / f"{rid}.parquet")
            meta.update(repeat_id=r, source_run=str(src.relative_to(ROOT)),
                        source_parquet_sha256=sha(src.with_suffix(".parquet")),
                        noise_seed=None, noise_rng_provenance="original default generator" if meta["target_epsilon"] else "NP reference; no retraining")
            atomic_json(dest / f"{rid}.json", meta)
    atomic_json(OUT / "protocol.json", dict(
        private_models=900, new_fits=810, repeat_ids=list(range(10)),
        fixed_initialization="CPU MLP initialized with SPLIT_SEEDS[split]",
        fixed_sampler="Poisson q=B/n; CPU generator SPLIT_SEEDS[split]+10000",
        noise_seeds="SHA256(dataset|strategy|epsilon|split|repeat), first 8 bytes little endian mod (2**63-1)",
        repeat_0="Original models reused, mixed CPU/CUDA default RNG; explicit noise generator in repeats 1..9",
        privacy=PRIVACY_NOTE,
        common_sha256=FROZEN_COMMON, python=platform.python_version(), torch=torch.__version__,
        packages={name: version(name) for name in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "torch", "opacus", "matplotlib")},
        device="cuda" if torch.cuda.is_available() else "cpu",
        processed_sha256={p.name: sha(p) for p in (ROOT / "data" / "processed").glob("*.parquet")}))


def run_repeats(pilot=False, datasets=None):
    bootstrap()
    jobs = itertools.product(datasets or common.DATASETS, common.SPLIT_SEEDS, common.EPSILONS[1:], STRATEGIES)
    for name, split, eps, strategy in jobs:
        if pilot and (name, split, eps, strategy) != ("uci", 0, 1., "no_calib"):
            continue
        rid = common.make_run_id(name, "mlp", strategy, eps, split)
        pending = [r for r in range(1, 10) if not common.run_exists(rid, runs_dir=repeat_dir(r))]
        if not pending:
            continue
        X, y, roles, train = roles_and_train(name, split, strategy)
        plan = budget(name, strategy, eps, len(train))
        seeds = [seed_for(name, strategy, eps, split, r) for r in pending]
        print(f"TRAIN {rid}, repeats={pending}, sigma={plan['sigma_model']:.6g}", flush=True)
        logits, actual = fit(X, y, train, split, seeds, plan["sigma_model"])
        for j, r in enumerate(pending):
            meta = dict(dataset=name, model="mlp", strategy=strategy, split_id=split,
                target_epsilon=eps, delta=common.DELTA[name], **plan,
                repeat_id=r, noise_seed=seeds[j], initialization_seed=common.SPLIT_SEEDS[split],
                sampler_seed=common.SPLIT_SEEDS[split] + 10000, max_grad_norm=1.,
                epochs=EPOCHS, batch_size=BATCH[name], n_train=len(train),
                optimizer="Adam", learning_rate=LR, torch_version=torch.__version__,
                cuda_version=torch.version.cuda, common_sha256=FROZEN_COMMON,
                calibration_budget_reserved=plan["sigma_cal"] is not None,
                training_implementation="independent model axis; verified against stock Opacus", **actual)
            pred = pd.DataFrame(dict(row_id=np.arange(len(y), dtype=np.int64), role=roles,
                                     y_true=y, logit=logits[:, j]))
            common.save_run(rid, pred, meta, runs_dir=repeat_dir(r))
        print(f"SAVED {len(pending)} models / {rid}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_clipping():
    CLIPPING.mkdir(parents=True, exist_ok=True)
    for split in common.SPLIT_SEEDS:
        X, y, roles, train = roles_and_train("gmsc", split, "no_calib")
        plan = budget("gmsc", "no_calib", 1., len(train))
        # An effectively infinite bound gives the same expected-batch scaling as
        # DP, isolating clipping. Original ordinary NP uses actual-batch scaling;
        # retain both as explicit controls instead of conflating them.
        conditions = [("unclipped_expected_batch", 1e20, 0.)] + [
            (mode, C, 0. if mode == "clip_only" else plan["sigma_model"])
            for C in (.5, 1., 2., 5.) for mode in ("clip_only", "dp")]
        for mode, C, sigma in conditions:
            key = f"gmsc__{mode}__C{C:g}__split{split}"
            done = CLIPPING / f"{key}.json"
            if done.exists() and (CLIPPING / f"{key}.parquet").exists() and (CLIPPING / f"{key}_gradients.csv").exists():
                continue
            stats = GradientStats()
            noise_seed = seed_for("clipping", split)  # paired random numbers across C
            print(f"CLIPPING {key}, sigma={sigma:.6g}", flush=True)
            z, actual = fit(X, y, train, split, [noise_seed], sigma, C=C, stats=stats)
            pred = pd.DataFrame(dict(row_id=np.arange(len(y), dtype=np.int64), role=roles, y_true=y, logit=z[:, 0]))
            pred.to_parquet(CLIPPING / f"{key}.parquet", index=False)
            stats.frame().assign(split_id=split, mode=mode, C=C).to_csv(CLIPPING / f"{key}_gradients.csv", index=False)
            atomic_json(done, dict(dataset="gmsc", split_id=split, mode=mode, C=C,
                sigma=sigma, noise_std_on_sum=sigma*C, noise_seed=noise_seed,
                target_epsilon=1. if mode == "dp" else None,
                verified_total_eps=plan["verified_total_eps"] if mode == "dp" else None,
                privacy_status="NONPRIVATE public-data diagnostic; gradient statistics are NOT DP",
                q_model=plan["q_model"], steps_model=plan["steps_model"],
                initialization_seed=common.SPLIT_SEEDS[split], sampler_seed=common.SPLIT_SEEDS[split]+10000,
                normalization="expected Poisson batch size", common_sha256=FROZEN_COMMON, **actual))


def metrics(y, z, z_np):
    p = expit(z)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bins = np.searchsorted(edges[1:-1], p, side="right")
    tab = pd.DataFrame(dict(y=y, p=p, bin=bins)).groupby("bin").agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean"))
    weights, base = tab.n / len(y), float(np.mean(y))
    rel = float(np.sum(weights * (tab.p-tab.y)**2))
    res = float(np.sum(weights * (tab.y-base)**2))
    a, b = np.polyfit(z_np, z, 1)
    return dict(slope_a=float(a), intercept_b=float(b), ROC_AUC=roc_auc_score(y, z),
        PR_AUC=average_precision_score(y, p), Brier=brier_score_loss(y, p), REL=rel, RES=res,
        UNC=base*(1-base), Brier_binning_residual=brier_score_loss(y, p)-(rel-res+base*(1-base)),
        F1_at_0p5=f1_score(y, z >= 0, zero_division=0), mean_z0=float(np.mean(z[y == 0])),
        mean_z1=float(np.mean(z[y == 1])), std_z0=float(np.std(z[y == 0], ddof=1)),
        std_z1=float(np.std(z[y == 1], ddof=1)),
        trend_residual_sd=float(np.std(z-(a*z_np+b), ddof=1)))


def summarize_stability(df):
    keys = ["dataset", "target_epsilon", "strategy"]
    values = ["slope_a", "intercept_b", "ROC_AUC", "PR_AUC", "REL", "RES", "Brier"]
    rows = []
    for key, group in df.groupby(keys):
        repeats = group.repeat_id.nunique()
        assert group.groupby("split_id").size().eq(repeats).all()
        for col in values:
            per_split = group.groupby("split_id")[col]
            within = float(per_split.var(ddof=1).mean())
            between_means = float(per_split.mean().var(ddof=1))
            rows.append(dict(zip(keys, key), metric=col, mean=group[col].mean(),
                empirical_q025=group[col].quantile(.025), empirical_q975=group[col].quantile(.975),
                conditional_noise_sd=math.sqrt(within), split_means_sd=math.sqrt(between_means),
                descriptive_between_component=max(0., between_means-within/repeats),
                negative_fraction=float((group[col] < 0).mean()), n=len(group), repeats_per_split=repeats,
                interval_kind="empirical distribution; NOT a confidence interval"))
    return pd.DataFrame(rows)


def analyze():
    rows = []
    noise_seeds, histories = set(), {}
    for r in range(10):
        common.validate_runs("mlp", runs_dir=repeat_dir(r))
        print(f"VALIDATED repeat {r}: 100 pairs (90 DP + 10 NP references)", flush=True)
        for name, split in itertools.product(common.DATASETS, common.SPLIT_SEEDS):
            base, _ = common.load_run(common.make_run_id(name, "mlp", "no_calib", None, split))
            base = base.loc[base.role == "test"].sort_values("row_id")
            for eps, strategy in itertools.product(common.EPSILONS[1:], STRATEGIES):
                rid = common.make_run_id(name, "mlp", strategy, eps, split)
                df, meta = common.load_run(rid, runs_dir=repeat_dir(r))
                assert meta["repeat_id"] == r
                if r:
                    seed = seed_for(name, strategy, eps, split, r)
                    assert meta["noise_seed"] == seed and seed not in noise_seeds
                    noise_seeds.add(seed)
                    history = [(meta["sigma_model"], meta["q_model"], meta["steps_model"])]
                    assert [list(h) for h in history] == meta["actual_history"]
                    if strategy == "reuse":
                        history.append((meta["sigma_cal"], common.CAL_Q, common.CAL_STEPS))
                    key = (tuple(history), common.DELTA[name])
                    if key not in histories:
                        acc = PRVAccountant()
                        acc.history = history
                        histories[key] = float(acc.get_epsilon(delta=common.DELTA[name]))
                    total = max(histories[key], meta["eps_cal"]) if strategy == "separate_split" else histories[key]
                    assert total <= eps - 1e-4 and math.isclose(total, meta["verified_total_eps"], abs_tol=1e-9)
                df = df.loc[df.role == "test"].sort_values("row_id")
                assert np.array_equal(df.row_id, base.row_id)
                result = metrics(df.y_true.to_numpy(), df.logit.to_numpy(), base.logit.to_numpy())
                reference = metrics(base.y_true.to_numpy(), base.logit.to_numpy(), base.logit.to_numpy())
                rows.append(dict(dataset=name, split_id=split, target_epsilon=eps, strategy=strategy,
                    repeat_id=r, device=meta["device"], **result,
                    **{f"delta_{key}": result[key]-reference[key] for key in ("ROC_AUC", "PR_AUC", "Brier", "REL", "RES")}))
    df = pd.DataFrame(rows)
    assert len(df) == 900 and not df.isna().any().any()
    assert len(noise_seeds) == 810
    df.to_csv(OUT / "training_repeats.csv", index=False)
    summarize_stability(df).to_csv(OUT / "stability_summary.csv", index=False)
    summarize_stability(df.loc[df.repeat_id > 0]).to_csv(OUT / "sensitivity_excluding_original.csv", index=False)
    clip_rows, grads = [], []
    for path in sorted(CLIPPING.glob("*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["actual_history"] == [[meta["sigma"], meta["q_model"], meta["steps_model"]]]
        pred = pd.read_parquet(path.with_suffix(".parquet"))
        X, y_all, roles, _ = roles_and_train("gmsc", meta["split_id"], "no_calib")
        pred = pred.sort_values("row_id")
        assert np.array_equal(pred.row_id, np.arange(len(y_all)))
        assert np.array_equal(pred.y_true, y_all) and np.array_equal(pred.role, roles)
        assert np.isfinite(pred.logit).all()
        pred = pred.loc[pred.role == "test"].sort_values("row_id")
        split = meta["split_id"]
        base, _ = common.load_run(common.make_run_id("gmsc", "mlp", "no_calib", None, split))
        base = base.loc[base.role == "test"].sort_values("row_id")
        result = metrics(pred.y_true.to_numpy(), pred.logit.to_numpy(), base.logit.to_numpy())
        result.update(shift_z0=result["mean_z0"]-float(base.loc[base.y_true == 0, "logit"].mean()),
                      shift_z1=result["mean_z1"]-float(base.loc[base.y_true == 1, "logit"].mean()))
        clip_rows.append(dict(split_id=split, mode=meta["mode"], C=meta["C"], **result))
        g = pd.read_csv(path.with_name(path.stem + "_gradients.csv"))
        assert g.observations.gt(0).all() and g.clipped_fraction.between(0, 1).all()
        assert g.mean_retained_fraction.between(0, 1+1e-6).all()
        assert g.mean_postclip_norm.le(meta["C"]+1e-5).all()
        if meta["mode"] == "unclipped_expected_batch":
            assert g.clipped_count.eq(0).all()
            np.testing.assert_allclose(g.mean_preclip_norm, g.mean_postclip_norm, atol=1e-6)
        grads.append(g)
    assert len(clip_rows) == 45
    pd.DataFrame(clip_rows).to_csv(OUT / "clipping_quality.csv", index=False)
    all_gradients = pd.concat(grads, ignore_index=True)
    assert all_gradients.groupby(["split_id", "epoch", "y_true"]).observations.nunique().eq(1).all()
    all_gradients.to_csv(OUT / "gradient_statistics_NONPRIVATE.csv", index=False)
    assert sha(ROOT / "common.py") == FROZEN_COMMON
    protected = json.loads((OUT / "original_integrity.json").read_text(encoding="utf-8"))
    for path, digest in protected.items():
        assert sha(ROOT / path) == digest, f"Original changed: {path}"
    atomic_json(OUT / "validation.json", dict(private_models=900, new_private_fits=810,
        repeat_directories_validated=10, pairs_per_repeat=100, clipping_fits=45,
        distinct_noise_seeds=810, unique_prv_histories_checked=len(histories),
        common_unchanged=True, original_files_hash_verified=len(protected),
        note="10 NP files in each repeat directory are shared references, not extra independent NP fits"))
    print("ALL CHECKS PASSED: 900 private models, 45 clipping controls", flush=True)


def markdown_table(df, digits=4):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.2g}" if abs(x) >= 1e5 else f"{x:.{digits}f}"
        return str(x)
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |",
                       "| " + " | ".join(["---"] * len(df.columns)) + " |"] +
                      ["| " + " | ".join(fmt(x) for x in row) + " |" for row in df.itertuples(index=False, name=None)])


def joint_original_table():
    """Week-4 synthesis and a saved-logit replay of Author 2's LR calibrator."""
    from scipy.special import softmax
    from author2_mlp import calibration_seed
    notebook = json.loads((ROOT / "author2_lr_cal.ipynb").read_text(encoding="utf-8"))
    functions = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in ("calibrate_lr", "decisions", "evaluate_run"):
                functions[node.name] = node
    namespace = dict(np=np, c=common, softmax=softmax, expit=expit, calibration_seed=calibration_seed,
                     roc_auc_score=roc_auc_score, average_precision_score=average_precision_score, f1_score=f1_score)
    exec(compile(ast.Module(body=list(functions.values()), type_ignores=[]), "author2_calibrator_replay", "exec"), namespace)
    rid = common.make_run_id("gmsc", "lr", "separate_split", 1., 0)
    pred, meta = common.load_run(rid)
    assert set(pred.loc[pred.role == "train_cal", "row_id"]).isdisjoint(
        pred.loc[pred.role == "test", "row_id"])
    replay, _ = namespace["evaluate_run"](pred, meta, rid)
    published = pd.read_csv(ROOT / "results" / "tables" / "per_run_lr.csv")
    target = published.loc[(published.dataset == "gmsc") & (published.split_id == 0) &
                           (published.epsilon == 1) & (published.strategy == "separate_split")].iloc[0]
    for name in ("a_hat", "b_hat", "FN", "FP", "Cost", "z_threshold"):
        assert math.isclose(replay[name], target[name], rel_tol=1e-9, abs_tol=1e-8), name
    atomic_json(OUT / "partner_replay.json", dict(run_id=rid,
        check="Saved LR logits -> original Author 2 calibrator -> threshold -> test cost; no LR retraining",
        passed=True, calibration_role="train_cal", calibration_rows=int((pred.role == "train_cal").sum()),
        test_rows=int((pred.role == "test").sum()),
        calibration_and_test_disjoint=True, **{k: replay[k] for k in ("a_hat", "b_hat", "FN", "FP", "Cost", "z_threshold")}))
    data = []
    for model in ("lr", "mlp"):
        diag = pd.read_csv(ROOT / "results" / "tables" / f"diagnosis_{model}.csv").rename(columns={"target_epsilon": "epsilon"})
        perf = pd.read_csv(ROOT / "results" / "tables" / f"per_run_{model}.csv")
        perf = perf.loc[np.isfinite(perf.epsilon)]
        detail = perf.merge(diag[["dataset", "model", "split_id", "epsilon", "strategy", "slope_a", "intercept_b", "REL", "RES"]],
            on=["dataset", "model", "split_id", "epsilon", "strategy"], validate="one_to_one")
        assert len(detail) == 90
        positives = {}
        for name, split in itertools.product(common.DATASETS, common.SPLIT_SEEDS):
            _, y, roles, _ = roles_and_train(name, split, "no_calib")
            positives[name, split] = int(y[roles == "test"].sum())
        detail["approval_pct"] = [100*(r.n_test-positives[r.dataset, r.split_id]+r.FN-r.FP)/r.n_test for r in detail.itertuples()]
        data.append(detail)
    detail = pd.concat(data, ignore_index=True)
    summary = detail.groupby(["dataset", "model", "epsilon", "strategy"])[
        ["slope_a", "intercept_b", "ROC_AUC", "PR_AUC", "REL", "RES", "Cost_before", "Cost", "approval_pct"]].mean().reset_index()
    summary["saving_pct_vs_own_uncalibrated"] = 100*(summary.Cost_before-summary.Cost)/summary.Cost_before
    assert len(summary) == 36
    summary.to_csv(OUT / "joint_original_summary.csv", index=False)
    return summary


def make_report():
    """Figures and a data-derived manuscript section; no training/test tuning."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    df = pd.read_csv(OUT / "training_repeats.csv")
    summary = pd.read_csv(OUT / "stability_summary.csv")
    grad = pd.read_csv(OUT / "gradient_statistics_NONPRIVATE.csv")
    clip = pd.read_csv(OUT / "clipping_quality.csv")
    original = pd.read_csv(ROOT / "results" / "tables" / "diagnosis_mlp.csv")
    lr = pd.read_csv(ROOT / "results" / "tables" / "diagnosis_lr.csv")
    no = df.loc[df.strategy == "no_calib"]
    epsilons = common.EPSILONS[1:]
    colors = plt.get_cmap("tab10").colors
    # Show each split rather than treating overlapping test sets as 50 independent samples.
    for columns, filename in ((["slope_a", "intercept_b", "ROC_AUC"], "logit_shift_distributions.png"),
                              (["PR_AUC", "REL", "RES"], "quality_distributions.png")):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
        for i, name in enumerate(common.DATASETS):
            for j, metric in enumerate(columns):
                ax = axes[i, j]
                for k, eps in enumerate(epsilons):
                    sub = no.loc[(no.dataset == name) & (no.target_epsilon == eps)]
                    ax.boxplot([sub[metric]], positions=[k], widths=.65, showfliers=False,
                               medianprops=dict(color="black"))
                    for split in common.SPLIT_SEEDS:
                        vals = sub.loc[sub.split_id == split].sort_values("repeat_id")[metric].to_numpy()
                        ax.scatter(k+(split-2)*.11+np.linspace(-.025, .025, len(vals)), vals,
                                   s=13, alpha=.7, color=colors[split], label=f"split {split}" if k == 0 else None)
                reference = original.loc[(original.dataset == name) & original.target_epsilon.isna(), metric].mean()
                ax.axhline(reference, color="tab:red", ls="--", lw=1, label="NP mean")
                ax.set(xticks=range(3), xticklabels=[str(x) for x in epsilons], xlabel="epsilon",
                       ylabel=metric, title=f"{name.upper()} / no_calib")
                ax.grid(alpha=.15)
                if i == 0 and j == 0:
                    ax.legend(fontsize=7, ncol=2)
        fig.savefig(figures / filename, dpi=180)
        plt.close(fig)
    total = grad.loc[(grad.epoch == 0) & (grad["mode"] != "unclipped_expected_batch")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for i, mode in enumerate(("clip_only", "dp")):
        for j, metric in enumerate(("mean_preclip_norm", "clipped_fraction", "mean_retained_fraction")):
            ax = axes[i, j]
            for y, color in ((0, "tab:blue"), (1, "tab:orange")):
                sub = total.loc[(total["mode"] == mode) & (total.y_true == y)]
                agg = sub.groupby("C")[metric].agg(["mean", "std"])
                ax.errorbar(agg.index, agg["mean"], yerr=agg["std"], marker="o", capsize=3,
                            color=color, label=f"y={y}")
            ax.set(xlabel="C", ylabel=metric, title=f"{mode} / NONPRIVATE diagnostics", xticks=[.5, 1, 2, 5])
            ax.legend()
            ax.grid(alpha=.15)
    fig.savefig(figures / "clipping_gradients_NONPRIVATE.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, metric in zip(axes, ("shift_z1", "ROC_AUC", "Brier")):
        for mode, color in (("clip_only", "tab:blue"), ("dp", "tab:orange")):
            sub = clip.loc[clip["mode"] == mode].groupby("C")[metric].agg(["mean", "std"])
            ax.errorbar(sub.index, sub["mean"], yerr=sub["std"], marker="o", capsize=3, color=color, label=mode)
        control = clip.loc[clip["mode"] == "unclipped_expected_batch", metric].mean()
        ax.axhline(control, color="tab:green", ls=":", label="unclipped / expected B")
        ax.set(xlabel="C", ylabel=metric, xticks=[.5, 1, 2, 5])
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.savefig(figures / "clipping_quality.png", dpi=180)
    plt.close(fig)
    main_table = no.groupby(["dataset", "target_epsilon"])[
        ["slope_a", "intercept_b", "ROC_AUC", "PR_AUC", "Brier", "REL", "RES"]].mean().reset_index()
    main_table.to_csv(OUT / "main_means.csv", index=False)
    stability = summary.loc[(summary.strategy == "no_calib") & (summary.metric == "intercept_b"),
        ["dataset", "target_epsilon", "mean", "conditional_noise_sd", "empirical_q025", "empirical_q975", "negative_fraction"]]
    gradient_table = total.groupby(["mode", "C", "y_true"])[
        ["mean_preclip_norm", "clipped_fraction", "mean_retained_fraction", "mean_removed_fraction"]].mean().reset_index()
    clipping_table = clip.groupby(["mode", "C"])[["shift_z0", "shift_z1", "ROC_AUC", "PR_AUC", "Brier", "F1_at_0p5"]].mean().reset_index()
    unclipped = clipping_table.loc[clipping_table["mode"] == "unclipped_expected_batch"].iloc[0]
    clip_c1 = clipping_table.loc[(clipping_table["mode"] == "clip_only") & (clipping_table.C == 1)].iloc[0]
    comparison = pd.concat([original, lr], ignore_index=True)
    comparison = comparison.loc[comparison.strategy == "no_calib"].groupby(
        ["dataset", "model", "eps_tag"])[["ROC_AUC", "PR_AUC", "Brier", "slope_a", "intercept_b"]].mean().reset_index()
    comparison["eps_tag"] = pd.Categorical(comparison.eps_tag,
        categories=["NP", "0p1", "1p0", "10p0"], ordered=True)
    comparison = comparison.sort_values(["dataset", "model", "eps_tag"])
    comparison.to_csv(OUT / "original_lr_mlp_comparison.csv", index=False)
    # Both original and newly trained repeat means are available for a device/provenance sensitivity check.
    sensitivity = no.assign(series=np.where(no.repeat_id == 0, "original", "new GPU repeats 1..9")).groupby(
        ["dataset", "target_epsilon", "series"])[["slope_a", "intercept_b", "ROC_AUC", "PR_AUC"]].mean().reset_index()
    sensitivity.to_csv(OUT / "original_vs_new.csv", index=False)
    all_strategy = df.groupby(["dataset", "target_epsilon", "strategy"])[
        ["slope_a", "intercept_b", "ROC_AUC", "PR_AUC", "Brier", "REL", "RES"]].mean().reset_index()
    all_strategy.to_csv(OUT / "all_strategy_means.csv", index=False)
    joint = joint_original_table()
    flags, repeated_diagnosis = [], {}
    for (name, eps), group in no.groupby(["dataset", "target_epsilon"]):
        mean_a, mean_b = float(group.slope_a.mean()), float(group.intercept_b.mean())
        old_a = float(original.loc[(original.dataset == name) & (original.strategy == "no_calib") &
                                    (original.target_epsilon == eps), "slope_a"].mean())
        entry = dict(target_epsilon=eps, mean_slope_a=mean_a, mean_intercept_b=mean_b,
            trigger_2param=bool(abs(mean_a-1) > .15), original_trigger_2param=bool(abs(old_a-1) > .15),
            fraction_individual_triggers=float((abs(group.slope_a-1) > .15).mean()), n=50)
        repeated_diagnosis.setdefault(name, {"mlp": {}})["mlp"][str(float(eps)).replace(".", "p")] = entry
        flags.append(dict(dataset=name, **entry))
    atomic_json(OUT / "diagnosis_summary_repeats.json", repeated_diagnosis)
    flags_table = pd.DataFrame(flags)[["dataset", "target_epsilon", "mean_slope_a", "original_trigger_2param",
                                     "trigger_2param", "fraction_individual_triggers"]]
    flags_table.to_csv(OUT / "slope_trigger_stability.csv", index=False)
    negative = int((no.intercept_b < 0).sum())
    findings = []
    for row in main_table.itertuples():
        noise = summary.loc[(summary.dataset == row.dataset) &
            (summary.target_epsilon == row.target_epsilon) & (summary.strategy == "no_calib") &
            (summary.metric == "intercept_b"), "conditional_noise_sd"].iloc[0]
        findings.append(f"{row.dataset.upper()}, ε={row.target_epsilon:g}: a={row.slope_a:.3f}, b={row.intercept_b:.3f}, "
                        f"условное SD(b)={noise:.3f}; ROC-AUC={row.ROC_AUC:.3f}, average precision={row.PR_AUC:.3f}.")
    findings_text = "\n\n".join(findings)
    c1 = gradient_table.loc[(gradient_table["mode"] == "clip_only") & (gradient_table.C == 1)].set_index("y_true")
    c1dp = gradient_table.loc[(gradient_table["mode"] == "dp") & (gradient_table.C == 1)].set_index("y_true")
    higher = all(c1.loc[1, k] > c1.loc[0, k] for k in ("mean_preclip_norm", "clipped_fraction"))
    gradient_finding = ("При C=1 у редкого класса одновременно больше средняя норма и доля обрезанных градиентов; это поддерживает предполагаемый механизм неодинакового воздействия клиппинга."
                        if higher else "При C=1 средняя норма и доля обрезанных градиентов не дают однозначного подтверждения предполагаемого механизма; причинную гипотезу нельзя считать установленной.")
    env = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    prose = f'''# Часть автора 1: причины ухудшения скоринга MLP

## Архитектура и протокол приватного обучения

Использованы GMSC (150 000 наблюдений) и UCI Default Credit (30 000), пять заранее сохранённых стратифицированных разбиений 80/20 и вложенное разделение train 90/10. Признаки и разбиения загружаются исключительно через неизменяемый `common.py`. Обучение и калибровка не используют test. Архитектура MLP: d–64–32–1, ReLU между линейными слоями, без BatchNorm и Dropout. Функция потерь — бинарная кросс-энтропия по логитам; оптимизатор Adam, lr=0.001, 10 эпох, ожидаемый размер Poisson-батча 512 для GMSC и 256 для UCI. Базовый порог клиппинга C=1.

Для каждого клиента градиент ограничивается по общей евклидовой норме всех параметров; к сумме добавляется гауссовский шум со стандартным отклонением σC, затем результат делится на ожидаемый размер батча. Это механизм DP-SGD с адаптивным оптимизатором Adam; основа метода описана у [Abadi et al. (2016)](https://arxiv.org/abs/1607.00133). Используется `PrivacyEngine(accountant="prv", secure_mode=False)`. Число шагов T=10·floor(n/B), точная вероятность включения q=B/n; автоматически вычисляемое Opacus приближение 1/len(loader) заменено на q в hook бухгалтера. Композиция рассчитана `PRVAccountant` ([Gopi et al., 2021](https://arxiv.org/abs/2106.02848)). δ=10⁻⁶ для GMSC и 10⁻⁵ для UCI, ε∈{{0.1,1,10}}.

Для no_calib весь бюджет отводится модели. Для separate_split модель обучается на train_model и сохраняется резерв полного бюджета для калибратора на непересекающемся train_cal. Для reuse модель и калибратор используют train_full: σ_cal планируется под 0.3ε, а σ_model — под общую PRV-историю с 50 шагами калибровки при q_cal=0.05. В каждом метафайле сохранены σ, q, T, ε_model, ε_cal и проверенный суммарный резерв. Здесь калибраторы заново не обучались: задача автора 1 — устойчивость логитов базовых моделей.

Серия включает 900 приватных обучений: 2 датасета × 5 сплитов × 3 ε × 3 стратегии × 10 реализаций. Из них 90 исходных моделей включены как repeat_id=0, 810 обучены дополнительно. В повторах 1–9 внутри сплита зафиксированы начальные веса и генератор Poisson-выборки; меняется отдельный генератор гауссовского шума. Поэтому внутрисплитовый разброс характеризует шум при фиксированных инициализации и выборке, а не все источники случайности обучения. Девять моделей вычисляются совместно по независимой оси параметров. Клипы, шум и состояния Adam раздельные; индивидуальные градиенты и обновления сверены с обычным Opacus на CPU и CUDA, включая пустые батчи и C=0.5,1,5. Регистрация grad sampler следует [документации Opacus](https://opacus.ai/tutorials/guide_to_grad_sampler).

Новые вычисления выполнены в том же фактическом MLP-окружении, а не путём замены зависимостей по обновлённому requirements.txt: Python {env['python']}, torch {env['torch']}, Opacus {version('opacus')}, NumPy {version('numpy')}. Полный состав и хеши данных находятся в `protocol.json`. Исходные модели включают 94 CUDA- и 6 CPU-запусков; чувствительность к исключению repeat_id=0 вынесена в `sensitivity_excluding_original.csv` и `original_vs_new.csv`.

Указанные бюджеты (ε,δ) характеризуют каждый базовый рандомизированный конвейер обучения и калибровки при скрытой случайности. Для воспроизводимости здесь используются и публикуются фиксированные seeds, включая генераторы шума, и `secure_mode=False`; [Opacus относит такой режим к экспериментированию](https://opacus.ai/api/privacy_engine.html). Публикуемый исследовательский набор артефактов **NONPRIVATE**: бюджет не является гарантией для раскрытых seeds вместе с прогнозами, градиентными статистиками и тестовыми метриками либо для совместной публикации всех моделей. Это экспериментальная оценка поведения DP-механизма на открытых данных. Индивидуальные градиентные статистики отдельно маркированы **NONPRIVATE**.

## Сдвиг логитов и его устойчивость

На тестовых клиентах каждого сплита оценивается описательный тренд z_DP≈a·z_NP+b. Это сравнение двух моделей; a и b не являются коэффициентами калибровки по фактическим исходам. Главная диагностика приводится для no_calib: обучение NP и DP использует один train_full. Для separate_split дополнительно меняется объём обучающей выборки, поэтому разность с NP нельзя полностью приписать приватности.

Средние по 50 значениям (5 сплитов × 10 шумов), no_calib:

{markdown_table(main_table)}

![Распределения наклона, сдвига и ROC-AUC](figures/logit_shift_distributions.png)

Отрицательный b наблюдается в {negative} из {len(no)} режимов no_calib. Зависимость от ε и различие между изменением шкалы и потерей ранжирования следует оценивать совместно: изменение a или b само по себе не доказывает падения AUC. Величина a характеризует относительное сжатие логитов к NP, b — смещение линейного тренда. При очень малом a даже большая поправка порога не восстанавливает утраченную информацию о порядке клиентов.

{findings_text}

Сдвиг b по модулю намного больше условного SD(b) во всех шести режимах no_calib. Поэтому отрицательный сдвиг устойчив к независимым реализациям гауссовского шума при фиксированных инициализации и выборке, а не объясняется только одним случайным обучением. Это утверждение относится к исследованным настройкам и пяти сплитам, а не ко всем возможным архитектурам и популяциям.

Эвристика запуска контроля с двумя параметрами использует |mean(a)−1|>0.15. Её устойчивость:

{markdown_table(flags_table)}

На GMSC при ε=10 средний a≈0.854: отклонение от 1 примерно 0.146, поэтому флаг по расширенной серии выключен, хотя в исходной серии он был включён (a≈0.843). Близость к условной границе означает чувствительность бинарного флага к набору повторов; она не означает отсутствия сжатия шкалы или автоматической бесполезности калибровки. Флаг — правило назначения диагностического контроля, а не тест статистической значимости. Новая сводка сохранена отдельно в `diagnosis_summary_repeats.json`; исходный `../diagnosis_summary.json` не изменён.

Для b отдельно показаны условное стандартное отклонение от шума и эмпирический диапазон 2.5–97.5%:

{markdown_table(stability)}

`conditional_noise_sd` = sqrt(mean_s Var_r(b_sr)), где дисперсия внутри каждого сплита считается по 10 реализациям. `split_means_sd` в полной таблице — стандартное отклонение пяти средних по сплитам. Оно включает различия данных, инициализации и траекторий выборки. Дополнительная величина max(0, Var_s(mean_r b_sr)−mean_s Var_r(b_sr)/10) — только описательная оценка междусплитового компонента. Сплиты перекрываются, поэтому эти компоненты не дают независимого дисперсионного анализа популяции. Квантили отражают распределение реализованных экспериментов, а не доверительный интервал; 50 измерений нельзя трактовать как 50 независимых тестовых выборок. Полная таблица содержит те же показатели для a, ROC-AUC, PR-AUC, REL, RES и Brier по всем трём стратегиям.

## Brier Score: надёжность и разрешающая способность

Brier Score вычислен как среднее (p−y)² на test. В каждом запуске прогнозы разбиваются на 10 квантильных бинов; совпадающие границы объединяются. REL=Σw_k(p̄_k−ȳ_k)², RES=Σw_k(ȳ_k−ȳ)², UNC=ȳ(1−ȳ). Низкий REL означает меньшую ошибку средних вероятностей в бинах, высокий RES — лучшее разделение частот события между бинами. PR-AUC в таблицах означает average precision из sklearn, а не трапецеидальный интеграл PR-кривой.

![Распределения average precision, REL и RES](figures/quality_distributions.png)

При неизменной частоте дефолта ухудшение Brier связано как с ошибкой шкалы вероятностей, так и с потерей разрешающей способности. Для непрерывных исходных прогнозов REL−RES+UNC по укрупнённым бинам не обязано точно равняться исходному Brier. Поэтому сохраняется `Brier_binning_residual` и не заявляется точное тождество без остатка. Результаты всех 900 моделей и парные изменения относительно NP находятся в `training_repeats.csv`.

## Клиппинг и шум: вмешательство в механизм обучения

На пяти сплитах GMSC проведены 45 дополнительных контролей: 4 значения C∈{{0.5,1,2,5}} × 2 режима (клиппинг без шума, клиппинг с шумом при ε=1) × 5 сплитов, плюс 5 моделей без ограничения нормы с нормировкой на ожидаемый размер батча. В последнем контроле C=10²⁰ и σ=0: ни один наблюдавшийся градиент не обрезается. Он позволяет отделить влияние клиппинга от различия между нормировкой на фактический размер Poisson-батча у исходной NP и на ожидаемый размер у DP-оптимизатора. Сохранены обе точки сравнения.

Для каждого класса и каждой эпохи измеряются норма индивидуального градиента до клиппинга, доля обрезанных градиентов и средний сохранённый множитель min(1,C/(||g||+10⁻⁶)). Средняя степень уменьшения равна 1 минус этот множитель. Итоги сначала суммируются по всем градиентным наблюдениям; повторные посещения одного клиента считаются отдельными наблюдениями, а не новыми людьми. Ниже — средние итоговых статистик пяти сплитов; полная таблица содержит также эпохи и числа наблюдений.

**NONPRIVATE: эти статистики не покрываются DP-гарантией модели.**

{markdown_table(gradient_table)}

![Пообъектные нормы и клиппинг по классам](figures/clipping_gradients_NONPRIVATE.png)

На графиках зависимости от C точки показывают среднее, а усы — стандартное отклонение по пяти сплитам; это не доверительные интервалы. Каждая цветная точка на графиках распределений основной серии соответствует одному шумовому повтору, цвет обозначает сплит.

{gradient_finding} В режиме clip_only при C=1 доля обрезанных градиентов составляет {c1.loc[0, 'clipped_fraction']:.1%} для y=0 и {c1.loc[1, 'clipped_fraction']:.1%} для y=1; средний сохранённый множитель — {c1.loc[0, 'mean_retained_fraction']:.3f} и {c1.loc[1, 'mean_retained_fraction']:.3f}. С шумом соответствующие доли — {c1dp.loc[0, 'clipped_fraction']:.1%} и {c1dp.loc[1, 'clipped_fraction']:.1%}.

Метрики и сдвиги средних логитов относительно исходной NP:

{markdown_table(clipping_table)}

![Изменение логитов и качества при варьировании C](figures/clipping_quality.png)

Контроль без ограничения нормы даёт средний сдвиг дефолтного класса {unclipped.shift_z1:.4f} и Brier={unclipped.Brier:.5f}, то есть практически воспроизводит исходную NP. При той же нормировке, но C=1 и без шума, сдвиг равен {clip_c1.shift_z1:.3f}, Brier={clip_c1.Brier:.5f}. Следовательно, заметное искажение шкалы в этом опыте связано с ограничением градиента, а не с переходом между двумя способами нормировки Poisson-батча. Рост C в ветке clip_only уменьшает сдвиг и приближает ранжирование к NP; в DP уменьшение ошибки шкалы может сочетаться с ухудшением ранжирования из-за одновременно растущего абсолютного шума. Ни одно значение C не выбиралось по тесту как новое рабочее значение.

Начальные веса, выборка и случайные гауссовские числа согласованы между C для парного сравнения. При фиксированном ε множитель σ одинаков, но абсолютный шум равен σC: изменение C в DP одновременно меняет силу клиппинга и абсолютную амплитуду шума. Поэтому чистый эффект клиппинга оценивается прежде всего веткой clip_only и контролем без ограничения нормы. Наблюдаемые траектории после нескольких шагов уже различаются, и классовые статистики являются диагностикой механизма, а не доказательством единственной причины всех потерь. Контроли представлены одним шумом на C и сплит; 10 шумов выполнены для основной сетки с C=1.

## Сопоставление LR и MLP и связь с коррекцией порога

Для сопоставимости ниже оставлена исходная серия, по одному запуску на каждом из пяти сплитов. Диагностика LR использована из опубликованных таблиц без повторного обучения. Это сравнение наблюдаемых механизмов ухудшения, а не рейтинг моделей при равной гарантии: LR использует чистую ε-DP и objective perturbation, MLP — приближённую (ε,δ)-DP и пообъектное ограничение градиента с гауссовским шумом.

{markdown_table(comparison)}

Отличия a, b и ранжирующих метрик требуют разных интерпретаций. Если ранжирование сохранено, сдвиг порога может компенсировать ошибку шкалы. Если падает PR-AUC/ROC-AUC, монотонная поправка z+b не возвращает утраченное ранжирование. В исходной MLP клиппинг без шума уже сопровождался заметным отрицательным сдвигом логитов дефолтного класса; приведённые выше прямые измерения градиентов уточняют этот механизм и его зависимость от C. Для LR отсутствие пообъектного клиппинга и другой механизм рандомизации не позволяют переносить это объяснение автоматически.

Исходные экономические результаты автора 2 (`../author2_mlp/strategies.csv` и `contrasts.csv`) относятся к прежним моделям и десяти повторам калибровки при фиксированных логитах. Расширенная экономическая проверка всех 900 моделей теперь выполнена отдельно: 12 000 обучений калибраторов и 74 700 оценок при стоимости ошибок 5:1, 10:1 и 20:1. Новые выводы находятся в `../author2_mlp_repeats/conclusions.md`, общая таблица — `../tables/economics_repeated_models.csv`. Предыдущие и повторные серии сохраняют разные имена и обозначенную область выводов. При интерпретации стоимости 10·FN+FP необходимо также показывать долю одобрений: снижение стоимости до режима «отказать всем» не означает пригодность кредитного продукта. Тестовые метрики здесь диагностические; C, бюджеты и стратегии после просмотра теста не подбирались.

Общая таблица исходного протокола (одна модель и одна калибровка на сплит, среднее по пяти сплитам) сохранена в `joint_original_summary.csv`. В ней объединены a, b, ROC-AUC, PR-AUC, REL, RES, стоимость до/после собственной поправки и доля одобрений. Контрольный режим GMSC, ε=1:

{markdown_table(joint.loc[(joint.dataset == 'gmsc') & (joint.epsilon == 1), ['model', 'strategy', 'Cost_before', 'Cost', 'approval_pct', 'saving_pct_vs_own_uncalibrated']])}

Отдельно воспроизведён конвейер автора 2 на сохранённой LR (GMSC, ε=1, split=0, separate_split): оценка поправки на train_cal, вычисление порога и тестовой стоимости. a, b, FN, FP, Cost и порог совпали с опубликованными значениями (`partner_replay.json`). Повторное обучение LR для этой проверки не выполнялось.

## Проверки и передача результатов

Оригинальные файлы `results/runs/`, `common.py`, признаки и пять разбиений сохранены. Каждый каталог `repeats/repeat_00..09/runs/` содержит 90 приватных моделей и 10 копий общих NP-ссылок; эти копии не являются новыми независимыми NP-обучениями. Все десять каталогов проходят `common.validate_runs("mlp", runs_dir=...)`, проверяются полное покрытие строк, роли, конечные логиты, бюджет и история PRV. Дополнительные контроли находятся в `clipping_NONPRIVATE/`. Полные результаты пригодны для передачи автору 2 без изменения исходных потребителей данных.

Воспроизведение: `python author1_robustness.py all`. Готовые запуски пропускаются через `common.run_exists`; результаты контроля завершаются метафайлом JSON. Просмотр и повторное выполнение также доступны в `author1_robustness.ipynb`. Хеш замороженного common.py: `{FROZEN_COMMON}`.
'''
    (OUT / "article_author1.md").write_text(prose, encoding="utf-8")
    print("ARTICLE AND FIGURES SAVED", flush=True)
    return main_table, gradient_table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["test", "pilot", "repeats", "clipping", "analyze", "report", "all"])
    parser.add_argument("--dataset", choices=common.DATASETS, help="Optional disjoint dataset shard for repeats")
    args = parser.parse_args()
    if args.stage in ("test", "all"):
        self_test("cpu")
        if torch.cuda.is_available():
            self_test("cuda")
    if args.stage in ("pilot", "repeats", "all"):
        run_repeats(pilot=args.stage == "pilot", datasets=[args.dataset] if args.dataset else None)
    if args.stage in ("clipping", "all"):
        run_clipping()
    if args.stage in ("analyze", "all"):
        analyze()
    if args.stage in ("report", "all"):
        make_report()
