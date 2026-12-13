"""Your models for Week 1. Run:  python grader.py models.Gaussian

Agents are allowed and expected. You will be asked to explain, predict and
change any line of this file in a spot check, with no agent.
"""
import numpy as np
import time
import torch
import torch.nn as nn

from genmodel import GenerativeModel
from sklearn.mixture import GaussianMixture


def make_grid(X, B, pad_frac=0.1):
    xmin = X.min(axis=0)
    xmax = X.max(axis=0)

    # Pad each side by a fraction of the data range
    data_range = xmax - xmin
    lo = xmin - pad_frac * data_range
    hi = xmax + pad_frac * data_range

    # Width of each bin along each axis
    w = (hi - lo) / B

    return lo, hi, w


def tokenize(X, lo, w, B):
    T = np.floor((X - lo) / w).astype(int)

    # Keep all indices inside the valid range [0, B-1]
    T = np.clip(T, 0, B - 1)

    return T

class Memorizer(GenerativeModel):
    """Complete example. Run the grader on it BEFORE reading further.
    Prediction card: will it pass? Why / why not?"""

    def fit(self, X, budget_s=60.0):
        self.X = X.copy()
        self.rng = np.random.default_rng(0)

    def sample(self, n):
        return self.X[self.rng.integers(0, len(self.X), n)]



class Gaussian(GenerativeModel):
    def fit(self, X, budget_s=60.0):
        # Estimate mean and covariance
        self.mu = np.mean(X, axis=0)
        self.cov = np.cov(X, rowvar=False)

        # Cholesky decomposition: cov = L @ L.T
        self.L = np.linalg.cholesky(self.cov)

        # Reproducible random number generator
        self.rng = np.random.default_rng(0)

        return self

    def sample(self, n):
        # Generate standard normal noise
        eps = self.rng.normal(size=(n, len(self.mu)))

        # Transform noise into Gaussian samples
        return self.mu + eps @ self.L.T

    def log_prob(self, X):
        d = len(self.mu)

        # Center the input data
        diff = X - self.mu

        # Solve L @ z = (x - mu)
        z = np.linalg.solve(self.L, diff.T).T

        # Squared Mahalanobis distance
        quadratic = np.sum(z ** 2, axis=1)

        # Log determinant of covariance
        log_det = 2 * np.sum(np.log(np.diag(self.L)))

        # Multivariate Gaussian log-density
        return -0.5 * (
            quadratic + log_det + d * np.log(2 * np.pi)
        )



class Mixture(GenerativeModel):

    def fit(self, X, budget_s=60.0):
        start = time.time()

        # Candidate numbers of Gaussian components
        Ks = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64]

        best_bic = np.inf
        self.g = None
        self.K = None

        for K in Ks:

            # Respect the time budget
            if time.time() - start > budget_s * 0.85:
                break

            try:
                model = GaussianMixture(
                    n_components=K,
                    covariance_type="full",
                    random_state=0,
                    n_init=1,
                    max_iter=100,
                    reg_covar=1e-5
                )

                model.fit(X)

                bic = model.bic(X)

                if bic < best_bic:
                    best_bic = bic
                    self.g = model
                    self.K = K

            except (ValueError, np.linalg.LinAlgError):
                continue

        if self.g is None:
            raise RuntimeError("No Gaussian mixture model could be fitted.")

        return self

    def sample(self, n):
        X, _ = self.g.sample(n)

        # Shuffle samples to avoid component-sorted output
        rng = np.random.default_rng(0)
        return X[rng.permutation(n)]

    def log_prob(self, X):
        return self.g.score_samples(X)


class TwoTokenGPT(GenerativeModel):
    B = 64
    STEPS = 1500

    def _feat(self, tok):
        return nn.functional.one_hot(
            tok.long(), self.B + 1
        ).float()

    def fit(self, X, budget_s=60.0):
        import time

        torch.manual_seed(0)
        start_time = time.perf_counter()

        B = self.B
        self.lo, self.hi, self.w = make_grid(X, B)

        T = torch.tensor(
            tokenize(X, self.lo, self.w, B),
            dtype=torch.long
        )

        t1, t2 = T[:, 0], T[:, 1]
        start = torch.full_like(t1, B)

        # Teacher-forcing training pairs:
        # START -> t1, and t1 -> t2
        inp = torch.cat([start, t1])
        tgt = torch.cat([t1, t2])

        in_dim = self._feat(torch.tensor([0])).shape[1]

        # Shared neural network: previous token -> next-token logits
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, B)
        )

        optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)

        # Mini-batch training
        batch_size = 512
        n_pairs = len(inp)

        self.net.train()

        self.losses = []

        for step in range(self.STEPS):
            if time.perf_counter() - start_time >= 0.8 * budget_s:
                break

            idx = torch.randint(0, n_pairs, (batch_size,))

            x_batch = self._feat(inp[idx])
            y_batch = tgt[idx]

            logits = self.net(x_batch)
            loss = nn.functional.cross_entropy(logits, y_batch)

            self.losses.append(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        self.net.eval()
        self.rng = np.random.default_rng(0)

        return self

    def _probs(self, prev_tokens):
        # (n,) previous tokens -> (n, B) next-token probabilities
        with torch.no_grad():
            return torch.softmax(self.net(self._feat(torch.as_tensor(prev_tokens))), -1).numpy()

    def sample(self, n):
        B = self.B

        # First token: sample from p(t1)
        p1 = self._probs([B])[0]
        t1 = self.rng.choice(B, size=n, p=p1)

        # Second token: sample from p(t2 | t1)
        p2 = self._probs(t1)

        u = self.rng.random(n)
        cdf = np.cumsum(p2, axis=1)
        t2 = np.sum(u[:, None] > cdf, axis=1)
        t2 = np.clip(t2, 0, B - 1)

        # Uniform position within each selected grid cell
        tokens = np.column_stack([t1, t2])
        return self.lo + (tokens + self.rng.random((n, 2))) * self.w

    def log_prob(self, X):
        B = self.B
        X = np.asarray(X)

        # Check whether points are inside the grid
        inside = np.all(
            (X >= self.lo) & (X < self.hi), axis=1
        )

        result = np.full(len(X), -np.inf)

        if not np.any(inside):
            return result

        Xin = X[inside]
        T = tokenize(Xin, self.lo, self.w, B)
        t1, t2 = T[:, 0], T[:, 1]

        # P(t1) = network(START)
        p1 = self._probs([B])[0]

        # P(t2 | t1) = network(t1)
        p2 = self._probs(t1)

        log_p1 = np.log(p1[t1])
        log_p2 = np.log(p2[np.arange(len(t2)), t2])

        # Convert cell probability into continuous density
        log_cell_area = np.log(self.w[0] * self.w[1])

        result[inside] = log_p1 + log_p2 - log_cell_area

        return result
