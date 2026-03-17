import numpy as np
import torch


def generate_data(
    num_samples=400000, mu=0, sigma=1, b2b_sigma=0.03, bins=200, L=-3, R=3, seed=0
):
    """
    Generate simulated data for Gaussian spectrum fitting.

    Parameters
    ----------
    num_samples : int
        Total number of samples.
    mu : float
        Gaussian mean.
    sigma : float
        Gaussian standard deviation.
    b2b_sigma : float
        Bin-by-bin systematic error sigma.
    bins : int
        Number of histogram bins.
    L, R : float
        Histogram boundaries.
    seed : int
        Random seed. If 0, generate Asimov (no-fluctuation) data.

    Returns
    -------
    tuple
        (x, n_obs, N, mu, sigma, b2b, b2b_sigma)
    """
    edges = np.linspace(L, R, bins + 1)
    if seed > 0:
        rg = np.random.default_rng(seed)
    N = num_samples
    mu = mu
    sigma = sigma
    x = 0.5 * (edges[:-1] + edges[1:])
    bin_width = x[1] - x[0]
    if seed > 0:
        N = rg.poisson(num_samples)
        mu = rg.normal(mu, sigma / num_samples**0.5)
        sigma = rg.normal(sigma, sigma / num_samples**0.5)
        b2b = rg.normal(0, b2b_sigma, bins)
    else:
        N = num_samples
        mu = mu
        sigma = sigma
        b2b = np.zeros(bins)

    def gaus(x, mu, sigma):
        return (torch.pi * 2 * sigma**2) ** -0.5 * torch.exp(-0.5 * ((x - mu) / sigma) ** 2) * bin_width

    n_exp = gaus(torch.tensor(x), mu, sigma) * N
    if seed > 0:
        n_obs = rg.poisson(n_exp)
    else:
        n_obs = n_exp
    n_obs = n_obs * (1 + b2b)
    mask = n_obs > 0
    x, n_obs, b2b, b2b_sigma = (
        torch.tensor(x[mask]),
        torch.tensor(n_obs[mask]),
        torch.tensor(b2b[mask]),
        torch.ones(bins)[mask] * b2b_sigma,
    )
    return x, n_obs, N, mu, sigma, b2b, b2b_sigma
