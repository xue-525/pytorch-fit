from iminuit import Minuit
import numpy as np
import torch
from model import Loss
from loguru import logger


class Helper:
    def __init__(self, x, n_obs, b2b, b2b_sigma):
        self.x = x
        self.n_obs = n_obs
        self.loss = Loss(x, n_obs, b2b, b2b_sigma)
        self.n1 = 0
        self.n2 = 0

    def __call__(self, args):
        N, mu, sigma, *b2b = args
        b2b = torch.tensor(b2b)
        self.loss.gaus.update(N, mu, sigma, b2b)
        logger.info(f"n1 {self.n1}")
        logger.debug(f"{args}")
        self.n1 += 1
        return self.loss().item()

    def grad(self, args):
        N, mu, sigma, *b2b = args
        b2b = torch.tensor(b2b)
        self.loss.gaus.update(N, mu, sigma, b2b)
        logger.info(f"n2 {self.n2}")
        logger.debug(f"{args}")
        self.n2 += 1
        self.loss.zero_grad()
        self.loss().backward()
        return self.loss.gaus.grad()


def fit(x, n_obs, b2b, b2b_sigma, N, mu, sigma, use_scipy=False):
    helper = Helper(x, n_obs, b2b, b2b_sigma)
    initial_guess = N, mu, sigma, *np.zeros_like(b2b)
    names = ["N", "mu", "sigma"] + [f"b2b_{i}" for i in range(len(b2b))]
    m = Minuit(helper, initial_guess, grad=True, name=names)
    m.strategy = 2
    if use_scipy:
        m.scipy(method="CG")
    else:
        m.migrad()
    return m
