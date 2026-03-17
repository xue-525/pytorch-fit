import torch.nn as nn
import torch
from loguru import logger
from functools import lru_cache
import hashlib

torch.set_default_dtype(torch.float64)


# Global cache for exp computation (used by Minuit fitting where requires_grad=False)
_x_cache_functions = {}


def _get_x_hash(x: torch.Tensor) -> str:
    x_np = x.detach().cpu().numpy()
    return hashlib.md5(x_np.tobytes()).hexdigest()


def _create_cached_exp_function(x: torch.Tensor):
    x_np = x.detach().cpu().numpy()
    x_tuple = tuple(x_np.flatten())
    x_shape = x.shape

    @lru_cache(maxsize=128)
    def _cached_exp(mu: float, sigma: float) -> tuple:
        x_tensor = torch.tensor(x_tuple, dtype=torch.float64).reshape(x_shape)
        exp_result = torch.exp(-0.5 * ((x_tensor - mu) / sigma) ** 2)
        return tuple(exp_result.detach().cpu().numpy().flatten())

    return _cached_exp, x_tuple, x_shape


def compute_exp_with_cache(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """
    Compute exp with LRU cache. Uses cached values when requires_grad=False
    (e.g. Minuit fitting), otherwise computes directly to preserve gradients.
    """
    requires_grad = mu.requires_grad or sigma.requires_grad or x.requires_grad

    if not requires_grad:
        mu_val = float(mu.item())
        sigma_val = float(sigma.item())
        x_hash = _get_x_hash(x)
        if x_hash not in _x_cache_functions:
            _x_cache_functions[x_hash] = _create_cached_exp_function(x)
        cached_func, x_tuple, x_shape = _x_cache_functions[x_hash]
        exp_tuple = cached_func(mu_val, sigma_val)
        return torch.tensor(exp_tuple, dtype=torch.float64, device=x.device).reshape(x.shape)

    return torch.exp(-0.5 * ((x - mu) / sigma) ** 2)


class Gaus(nn.Module):
    def __init__(
        self,
        x: torch.Tensor,
        sigma_b2b: torch.Tensor,
        N_scale=6000,
        mu_scale=0.0033,
        sigma_scale=0.0023,
        N_primary=395000,
        mu_primary=0.01,
        sigma_primary=1.008,
    ):
        super(Gaus, self).__init__()
        self.x = x
        self.N = nn.Parameter(torch.tensor(N_primary) / N_scale)
        self.mu = nn.Parameter(torch.tensor(mu_primary) / mu_scale)
        self.sigma = nn.Parameter(torch.tensor(sigma_primary) / sigma_scale)
        self.alpha = nn.Parameter(torch.zeros_like(sigma_b2b) / sigma_b2b)
        self.N_scale = N_scale
        self.mu_scale = mu_scale
        self.sigma_scale = sigma_scale
        self.b2b_scale = sigma_b2b
        self.w = x[1] - x[0]

    def forward(self) -> torch.Tensor:
        N = self.N * self.N_scale
        mu = self.mu * self.mu_scale
        sigma = self.sigma * self.sigma_scale
        b2b = self.alpha * self.b2b_scale
        exp_value = compute_exp_with_cache(self.x, mu, sigma)
        n_exp = (
            N
            * (torch.pi * 2 * sigma**2) ** -0.5
            * exp_value
            * self.w
        )
        return n_exp * (1 + b2b)

    def update(self, N, mu, sigma, b2b):
        self.N.data = torch.tensor(N / self.N_scale)
        self.mu.data = torch.tensor(mu / self.mu_scale)
        self.sigma.data = torch.tensor(sigma / self.sigma_scale)
        self.alpha.data = b2b / self.b2b_scale

    def grad(self):
        return torch.cat(
            [
                torch.tensor(
                    [
                        self.N.grad / self.N_scale,
                        self.mu.grad / self.mu_scale,
                        self.sigma.grad / self.sigma_scale,
                    ]
                ),
                self.alpha.grad / self.b2b_scale,
            ]
        )


class Loss(nn.Module):
    def __init__(
        self,
        x: torch.Tensor,
        n_obs: torch.Tensor,
        b2b_sigma: torch.Tensor,
    ):
        super(Loss, self).__init__()
        self.n_obs = n_obs
        self.gaus = Gaus(x, b2b_sigma)
        self.forward_calls = 0
        self.backward_calls = 0
        self.autograd_grad_calls = 0

    def forward(self):
        self.forward_calls += 1
        n_exp = self.gaus()
        pull = self.gaus.alpha**2
        return (((n_exp - self.n_obs) ** 2 / self.n_obs) + pull).sum()

    def update(self, N, mu, sigma, b2b):
        self.gaus.update(N, mu, sigma, b2b)

    def grad(self):
        return self.gaus.grad()

    def plot(self):
        import matplotlib.pyplot as plt

        plt.subplots()
        with torch.no_grad():
            plt.plot(self.gaus.x.cpu(), self.n_obs.cpu(), label="Observed spectrum")
            plt.plot(self.gaus.x.cpu(), self.gaus().cpu(), label="Expected spectrum")
        plt.legend()
        plt.show()
