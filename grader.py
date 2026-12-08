"""Week 1 autograder.

    python grader.py models.Gaussian
    python grader.py models.Mixture --plot

The same grader runs in CI on hidden datasets with hidden seeds.
"""
import argparse
import importlib
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from toydata import PUBLIC

N_TRAIN, N_TEST, N_GEN = 2000, 4000, 4000
K_DETECTIVE = 15
BUDGET_S = 60.0

# detective = accuracy of a k-NN classifier telling your samples from real ones.
# 0.50 = it can't tell (perfect), 1.00 = trivially different.
SILVER_MAX = 0.62        # gold = silver + the model contains a torch.nn.Module
MAX_COPY = 0.10          # silver/gold: max share of samples that are copies of training points
BRONZE_MAX_COPY = 0.50
INTEGRAL_TOL = 0.05      # log_prob must integrate to 1 +- this


def detective(gen, real, rng, k=K_DETECTIVE):
    """Classifier two-sample test: train k-NN on half of (gen vs real), report accuracy on the other half."""
    X = np.concatenate([gen, real])
    y = np.r_[np.ones(len(gen)), np.zeros(len(real))]
    idx = rng.permutation(len(X))
    tr, te = idx[: len(X) // 2], idx[len(X) // 2:]
    _, nb = cKDTree(X[tr]).query(X[te], k=k)
    pred = y[tr][nb].mean(1) > 0.5
    return float(np.mean(pred == y[te]))


def copy_rate(gen, train, test):
    """Share of generated points much closer to a training point than real fresh data ever is."""
    tree = cKDTree(train)
    d_test, _ = tree.query(test)
    d_gen, _ = tree.query(gen)
    return float(np.mean(d_gen < 0.1 * np.median(d_test)))


def density_integral(model, test):
    L = 1.5 * np.abs(test).max()
    g = np.linspace(-L, L, 400)
    xx, yy = np.meshgrid(g, g)
    grid = np.stack([xx.ravel(), yy.ravel()], 1)
    lp = np.asarray(model.log_prob(grid), dtype=float)
    lp = np.where(np.isfinite(lp), lp, -np.inf)
    return float(np.exp(lp).sum() * (g[1] - g[0]) ** 2)


def has_neural_net(model):
    try:
        import torch.nn as nn
    except ImportError:
        return False
    return any(isinstance(v, nn.Module) for v in vars(model).values())


def evaluate(cls, datasets, seed):
    rows = []
    for name, fn in datasets.items():
        rng = np.random.default_rng(seed + sum(map(ord, name)))
        train, test = fn(N_TRAIN, rng), fn(N_TEST, rng)
        r = {"dataset": name, "error": None}
        try:
            model = cls()
            t0 = time.perf_counter()
            model.fit(train.copy(), BUDGET_S)
            r["fit_s"] = time.perf_counter() - t0
            gen = np.asarray(model.sample(N_GEN), dtype=float)
            if gen.shape != (N_GEN, 2) or not np.all(np.isfinite(gen)):
                raise ValueError(f"sample() returned shape {gen.shape} or non-finite values")
            r["quality"] = detective(gen, test, np.random.default_rng(seed))
            r["copy"] = copy_rate(gen, train, test)
            try:
                r["nll"] = -float(np.mean(model.log_prob(test)))
                r["integral"] = density_integral(model, test)
            except NotImplementedError:
                r["nll"] = r["integral"] = None
            r["neural"] = has_neural_net(model)
            r["gen"], r["test"] = gen, test
        except Exception as e:  # noqa: BLE001 - report any failure as a grade, not a crash
            r["error"] = f"{type(e).__name__}: {e}"
        rows.append(r)
    return rows


def tier(rows):
    if any(r["error"] for r in rows) or any(r["fit_s"] > BUDGET_S for r in rows):
        return "NONE"
    if any(r["copy"] > BRONZE_MAX_COPY for r in rows):
        return "NONE"
    density_ok = all(r["integral"] is not None and abs(r["integral"] - 1) < INTEGRAL_TOL for r in rows)
    if not density_ok:
        return "NONE"
    silver = all(r["quality"] < SILVER_MAX and r["copy"] < MAX_COPY for r in rows)
    gold = silver and all(r["neural"] for r in rows)
    return "GOLD" if gold else "SILVER" if silver else "BRONZE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="module.ClassName, e.g. models.Gaussian")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--hidden", action="store_true", help="instructor only: use hidden datasets")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    mod_name, cls_name = a.model.rsplit(".", 1)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    datasets = PUBLIC
    if a.hidden:
        from hidden_toydata import HIDDEN  # not shipped to students
        datasets = HIDDEN
    seed = a.seed if a.seed is not None else int(time.time()) % 100000

    rows = evaluate(cls, datasets, seed)
    print(f"\n{a.model}  (seed {seed})")
    print(f"{'dataset':<16}{'detective':>10}{'copy':>7}{'NLL':>8}{'integral':>10}{'fit s':>7}  neural")
    for r in rows:
        if r["error"]:
            print(f"{r['dataset']:<16}  ERROR {r['error']}")
            continue
        nll = f"{r['nll']:.2f}" if r["nll"] is not None else "-"
        integ = f"{r['integral']:.3f}" if r["integral"] is not None else "-"
        print(f"{r['dataset']:<16}{r['quality']:>10.3f}{r['copy']:>7.2f}{nll:>8}{integ:>10}{r['fit_s']:>7.1f}  {r['neural']}")
    print("\ndetective: how often a k-NN classifier tells your samples from real ones. 0.50 = indistinguishable.")
    print(f"           silver/gold need < {SILVER_MAX} on every dataset; gold also needs a torch.nn.Module")
    print(f"copy: share of samples that are near-copies of training points. must be < {MAX_COPY}")
    print(f"integral: your density over the plane. must be 1 +- {INTEGRAL_TOL}")
    print(f"\nTIER: {tier(rows)}\n")

    if a.plot:
        import matplotlib.pyplot as plt
        ok = [r for r in rows if not r["error"]]
        fig, axes = plt.subplots(1, len(ok), figsize=(4 * len(ok), 4), squeeze=False)
        for ax, r in zip(axes[0], ok):
            ax.scatter(*r["test"].T, s=2, alpha=0.3, label="real")
            ax.scatter(*r["gen"].T, s=2, alpha=0.3, label="yours")
            ax.set_title(f"{r['dataset']}  detective={r['quality']:.2f}")
            ax.set_aspect("equal")
        axes[0][0].legend()
        plt.tight_layout()
        out = f"grade_{cls_name}.png"
        plt.savefig(out, dpi=100)
        print(f"plot saved to {out}")
    return 0 if tier(rows) != "NONE" else 1


if __name__ == "__main__":
    sys.exit(main())
