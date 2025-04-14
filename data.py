import numpy as np
from scipy.stats import norm
import torch


def generate_data(
    num_samples=400000, mu=0, sigma=1, b2b_sigma=0.03, bins=4000, L=-3, R=3, seed=42
):
    edges = np.linspace(L, R, bins + 1)
    cdfs = norm.cdf(edges, loc=mu, scale=sigma)
    rg = np.random.default_rng(seed)
    n_exp = np.diff(cdfs) * num_samples
    # n_exp_sys = n_exp * rg.normal(1, b2b, bins)
    n_exp_sys = n_exp * (1 + b2b_sigma * rg.normal(0, 1, bins))
    n_obs = rg.poisson(n_exp_sys)

    x = 0.5 * (edges[:-1] + edges[1:])
    N = rg.poisson(num_samples)
    mu = rg.normal(mu, sigma / num_samples**0.5)
    sigma = rg.normal(sigma, sigma / num_samples**0.5)
    b2b = rg.normal(0, b2b_sigma, bins)
    mask = n_obs > 0
    x, n_obs, b2b, b2b_sigma = (
        torch.tensor(x[mask]),
        torch.tensor(n_obs[mask]),
        torch.tensor(b2b[mask]),
        torch.ones(bins)[mask] * b2b_sigma,
    )
    return x, n_obs, N, mu, sigma, b2b, b2b_sigma
