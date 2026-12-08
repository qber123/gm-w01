"""The one interface every model in this course implements (VAE, GAN, AR, diffusion...).

A generative model is just two promises:
  1. fit(X)      - look at data
  2. sample(n)   - produce new data that looks like it came from the same place
Optionally a third:
  3. log_prob(X) - say how likely a point is (not every model can do this!)
"""
import numpy as np


class GenerativeModel:
    def fit(self, X: np.ndarray, budget_s: float = 60.0) -> None:
        """X: (n, d) training data. Must finish within budget_s seconds of CPU time."""
        raise NotImplementedError

    def sample(self, n: int) -> np.ndarray:
        """Return (n, d) new samples."""
        raise NotImplementedError

    def log_prob(self, X: np.ndarray) -> np.ndarray:
        """Return (n,) log-density of each row of X. Optional: leave unimplemented if your model can't."""
        raise NotImplementedError
