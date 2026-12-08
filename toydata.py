"""2D toy distributions. Every function returns an (n, 2) float array.

These are the PUBLIC datasets. The grader also tests your model on hidden
datasets you will never see, so don't tune your model to these three.
"""
import numpy as np


def moons(n, rng):
    t = rng.uniform(0, np.pi, n)
    upper = rng.random(n) < 0.5
    x = np.where(upper, np.cos(t), 1 - np.cos(t))
    y = np.where(upper, np.sin(t), 0.5 - np.sin(t))
    X = np.stack([x, y], 1) * 2.0 - np.array([1.0, 0.25])
    return X + rng.normal(0, 0.1, X.shape)


def eight_gaussians(n, rng):
    angles = rng.integers(0, 8, n) * (2 * np.pi / 8)
    centers = 2.5 * np.stack([np.cos(angles), np.sin(angles)], 1)
    return centers + rng.normal(0, 0.2, (n, 2))


def ring(n, rng):
    t = rng.uniform(0, 2 * np.pi, n)
    r = 2.5 + rng.normal(0, 0.15, n)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


PUBLIC = {"moons": moons, "eight_gaussians": eight_gaussians, "ring": ring}
