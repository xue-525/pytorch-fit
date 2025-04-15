import torch.nn as nn
import torch
from loguru import logger


class Gaus(nn.Module):
    def __init__(
        self,
        x: torch.Tensor,
        sigma_b2b: torch.Tensor,
        N=400000,
        mu=0,
        sigma=1,
        N_scale=6000,
        mu_scale=0.0033,
        sigma_scale=0.0023,
    ):
        super(Gaus, self).__init__()
        self.x = x
        self.N = nn.Parameter(torch.tensor(N) / N_scale)
        self.mu = nn.Parameter(torch.tensor(mu) / mu_scale)
        self.sigma = nn.Parameter(torch.tensor(sigma) / sigma_scale)
        self.alpha = nn.Parameter(torch.zeros_like(sigma_b2b))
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
        n_exp = (
            N
            * (torch.pi * 2 * sigma**2) ** -0.5
            * torch.exp(-0.5 * ((self.x - mu) / sigma) ** 2)
            * self.w
        )
        # with torch.no_grad():
        #     logger.debug(
        #         f"{N} {mu} {sigma} {self.alpha} {b2b} {n_exp} {n_exp * (1 + b2b)}"
        #     )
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
        N=400000,
        mu=0,
        sigma=1,
    ):
        super(Loss, self).__init__()
        self.n_obs = n_obs
        self.gaus = Gaus(x, b2b_sigma, N, mu, sigma)

    def forward(self):
        n_exp = self.gaus()
        p2 = self.n_obs * torch.log(self.n_obs / n_exp)
        ll = torch.sum(n_exp - self.n_obs + p2)
        pull = self.gaus.alpha**2
        return ll + pull.sum()
        # return (((n_exp - self.n_obs) ** 2 / self.n_obs) + pull).sum()
        # return (pull + self.gaus.N + self.gaus.mu + self.gaus.sigma).sum()

    def update(self, N, mu, sigma, b2b):
        self.gaus.update(N, mu, sigma, b2b)

    def grad(self):
        return self.gaus.grad()

    def plot(self):
        import matplotlib.pyplot as plt

        plt.subplots()
        with torch.no_grad():
            plt.plot(self.gaus.x.cpu(), self.n_obs.cpu(), label="Observed")
            plt.plot(self.gaus.x.cpu(), self.gaus().cpu(), label="Expected")
        plt.legend()
        plt.show()
