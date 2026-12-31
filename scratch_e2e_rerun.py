"""End-to-end dirmult_lme comparison: batched fast path vs statsmodels loop.

Usage:  python scratch_e2e.py <ref|fast> <outfile> <config-name>

Both modes call the SAME installed dirmult_lme; `ref` disables the fast path
by passing an empty-but-truthy fit_kwarg equivalent, so instead we force the
slow branch by monkeypatching the gate.  Simpler: `ref` passes
fit_method="bfgs" (statsmodels' own first default), which routes to the
per-feature MixedLM loop and is what the current released code does.
"""

import sys
import time
import warnings

import numpy as np
import pandas as pd

from skbio.stats.composition import dirmult_lme

CONFIGS = {
    "small": dict(n_samples=60, n_feats=20, group_size=5, draws=16, seed=0),
    "medium": dict(n_samples=100, n_feats=50, group_size=5, draws=32, seed=1),
    "wide": dict(n_samples=120, n_feats=200, group_size=6, draws=16, seed=2),
    "unbal": dict(n_samples=90, n_feats=40, group_size=None, draws=24, seed=3),
    "bigdraws": dict(n_samples=100, n_feats=50, group_size=5, draws=128, seed=4),
    "emp": dict(n_samples=200, n_feats=500, group_size=4, draws=32, seed=5),
    "bench_s": dict(n_samples=100, n_feats=50, group_size=5, draws=128, seed=42),
    "bench_l": dict(n_samples=200, n_feats=300, group_size=5, draws=128, seed=42),
}


def make_table(n_samples, n_feats, group_size, seed, **kw):
    rng = np.random.default_rng(seed)
    if group_size is None:
        sizes = rng.integers(2, 9, size=40)
        sizes = sizes[np.cumsum(sizes) <= n_samples]
        rem = n_samples - sizes.sum()
        if rem > 0:
            sizes = np.append(sizes, rem)
        patient = np.repeat(np.arange(len(sizes)), sizes)
    else:
        patient = np.repeat(np.arange(n_samples // group_size), group_size)
    n_samples = len(patient)
    counts = rng.integers(1, 1000, size=(n_samples, n_feats))
    table = pd.DataFrame(
        counts,
        index=[f"s{i}" for i in range(n_samples)],
        columns=[f"f{i}" for i in range(n_feats)],
    )
    meta = pd.DataFrame(
        {
            "patient": patient,
            "time": rng.normal(size=n_samples),
            "treatment": (np.arange(n_samples) % 2).astype(float),
        },
        index=table.index,
    )
    return table, meta


def main():
    mode, out, cfg_name = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg = CONFIGS[cfg_name]
    table, meta = make_table(**cfg)
    kwargs = {} if mode == "fast" else {"fit_method": ["bfgs", "lbfgs", "cg"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        res = dirmult_lme(
            table,
            meta,
            formula="time + treatment",
            grouping="patient",
            draws=cfg["draws"],
            seed=cfg["seed"],
            **kwargs,
        )
        el = time.perf_counter() - t0
    res.to_pickle(out)
    print(f"{mode} {cfg_name} elapsed={el:.3f}s")


if __name__ == "__main__":
    main()
