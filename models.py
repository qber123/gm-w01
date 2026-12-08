"""Your models for Week 1. Run:  python grader.py models.Gaussian

Agents are allowed and expected. You will be asked to explain, predict and
change any line of this file in a spot check, with no agent.
"""
import numpy as np

from genmodel import GenerativeModel


class Memorizer(GenerativeModel):
    """Complete example. Run the grader on it BEFORE reading further.
    Prediction card: will it pass? Why / why not?"""

    def fit(self, X, budget_s=60.0):
        self.X = X.copy()
        self.rng = np.random.default_rng(0)

    def sample(self, n):
        return self.X[self.rng.integers(0, len(self.X), n)]


class Gaussian(GenerativeModel):
    """BRONZE. One multivariate Gaussian. Implement fit, sample AND log_prob (numpy only)."""

    def fit(self, X, budget_s=60.0):
        raise NotImplementedError

    def sample(self, n):
        raise NotImplementedError

    def log_prob(self, X):
        raise NotImplementedError


class Mixture(GenerativeModel):
    """SILVER. Mixture of K Gaussians. sklearn is allowed; your own EM earns respect, not points.
    You choose K. The grader uses datasets you have never seen. How will you choose K then?"""

    def fit(self, X, budget_s=60.0):
        raise NotImplementedError

    def sample(self, n):
        raise NotImplementedError

    def log_prob(self, X):
        raise NotImplementedError


class TwoTokenGPT(GenerativeModel):
    """GOLD. A neural autoregressive model, the same idea as GPT, with a sequence of length 2.

    1. Discretize each coordinate into B bins  ->  a point becomes two tokens (t1, t2).
    2. Model p(t1) and p(t2 | t1) with a small PyTorch network trained with cross-entropy.
    3. sample: draw t1, then t2 | t1, then a uniform position inside the chosen cell.
    4. log_prob must be a density over continuous R^2, not a probability of a token.
       The grader checks that it integrates to 1.
    """

    def fit(self, X, budget_s=60.0):
        raise NotImplementedError

    def sample(self, n):
        raise NotImplementedError

    def log_prob(self, X):
        raise NotImplementedError
