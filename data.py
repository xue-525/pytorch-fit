import numpy as np
from scipy.stats import norm


def generate_data(
    num_samples=400000, mu=0, sigma=1, b2b=0.03, bins=10, L=-3, R=3, seed=42
):
    edges = np.linspace(L, R, bins + 1)
    cdfs = norm.cdf(edges, loc=mu, scale=sigma)
    rg = np.random.default_rng(seed)
    n_exp = np.diff(cdfs) * num_samples
    n_exp_sys = n_exp * rg.normal(1, b2b, bins)
    n_obs = rg.poisson(n_exp_sys)
    centers = 0.5 * (edges[:-1] + edges[1:])
    Nr = rg.poisson(num_samples)
    mur = rg.normal(mu, sigma)
    sigmar = rg.normal(sigma, sigma / num_samples**0.5)
    b2br = rg.normal(0, b2b, bins)
    return centers, n_obs, Nr, mur, sigmar, b2br, np.ones_like(b2br) * b2b
