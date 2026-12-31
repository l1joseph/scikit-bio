"""Rebenchmark dirmult_lme's closed-form batched fit vs the per-feature fallback.

Same statistical configuration both ways (fit_method="bfgs" forces the old
per-feature MixedLM.fit loop per _randint_applicable; fit_method=None uses
the new closed-form batched path). Real full dirmult_lme() calls, no
extrapolation.
"""
import time
import numpy as np
import pandas as pd

from skbio.stats.composition._dirmult import dirmult_lme


def make_data(n_samples, n_features, n_groups, seed=0):
    rng = np.random.default_rng(seed)
    sizes = np.full(n_groups, n_samples // n_groups)
    sizes[: n_samples - sizes.sum()] += 1
    groups = np.repeat(np.arange(n_groups), sizes)
    covar2 = rng.integers(0, 2, size=n_samples)
    covar3 = rng.integers(0, 2, size=n_samples)

    base = rng.lognormal(mean=6.0, sigma=1.0, size=n_features)
    beta2 = rng.normal(0, 0.3, size=n_features)
    beta3 = rng.normal(0, 0.3, size=n_features)
    group_effect = rng.normal(0, 0.4, size=(n_groups, n_features))

    log_mean = (
        np.log(base)[None, :]
        + beta2[None, :] * covar2[:, None]
        + beta3[None, :] * covar3[:, None]
        + group_effect[groups]
    )
    mean = np.exp(log_mean)
    counts = rng.poisson(mean).astype(int)
    counts = np.clip(counts, 0, None)
    # avoid all-zero rows/columns, which trip the pseudocount/CLR machinery
    counts[counts.sum(axis=1) == 0] = 1
    zero_cols = counts.sum(axis=0) == 0
    counts[:, zero_cols] = 1

    index = [f"subject{i}" for i in range(n_samples)]
    columns = [f"feature{j}" for j in range(n_features)]
    table = pd.DataFrame(counts, index=index, columns=columns)
    metadata = pd.DataFrame(
        {"Covar1": groups, "Covar2": covar2, "Covar3": covar3}, index=index
    )
    return table, metadata


def run(n_samples, n_features, n_groups, draws=128, seed=0):
    table, metadata = make_data(n_samples, n_features, n_groups, seed=seed)
    kwargs = dict(
        table=table,
        metadata=metadata,
        formula="Covar2 + Covar3",
        grouping="Covar1",
        draws=draws,
        seed=0,
    )

    t0 = time.perf_counter()
    res_new = dirmult_lme(**kwargs)
    t_new = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_old = dirmult_lme(**kwargs, fit_method="bfgs")
    t_old = time.perf_counter() - t0

    return t_old, t_new, res_old, res_new


if __name__ == "__main__":
    configs = [(100, 50, 20), (200, 300, 40)]
    print("samples,features,groups,old_s,new_s,speedup")
    for n_samples, n_features, n_groups in configs:
        t_old, t_new, res_old, res_new = run(n_samples, n_features, n_groups)
        print(
            f"{n_samples},{n_features},{n_groups},{t_old:.2f},{t_new:.4f},"
            f"{t_old / t_new:.1f}"
        )
