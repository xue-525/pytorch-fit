import time
from iminuit import Minuit
import numpy as np
import torch
from model import Loss
from loguru import logger


class Helper:
    def __init__(self, x, n_obs, b2b_sigma):
        self.x = x
        self.n_obs = n_obs
        self.loss = Loss(x, n_obs, b2b_sigma)
        self.n1 = 0
        self.n2 = 0
        self.x = []
        self.t = []
        self.y = []
        self.t0 = time.perf_counter()

    def __call__(self, args):
        N, mu, sigma, *b2b = args
        b2b = torch.tensor(b2b)
        self.loss.gaus.update(N, mu, sigma, b2b)
        # logger.info(f"n1 {self.n1}")
        # logger.debug(f"{args}")
        # self.n1 += 1
        chi2 = self.loss().item()
        t = time.perf_counter()
        self.x.append(self.n1 + self.n2)
        self.t.append(t - self.t0)
        self.y.append(chi2)
        return chi2

    def grad(self, args):
        N, mu, sigma, *b2b = args
        b2b = torch.tensor(b2b)
        self.loss.gaus.update(N, mu, sigma, b2b)
        # logger.info(f"n2 {self.n2}")
        # logger.debug(f"{args}")
        # self.n2 += 1
        self.loss.zero_grad()
        self.loss().backward()
        grad = self.loss.gaus.grad()
        t = time.perf_counter()
        self.x.append(self.n1 + self.n2)
        self.t.append(t - self.t0)
        self.y.append(self.y[-1])
        return grad


def fit(x, n_obs, b2b_sigma, use_scipy=False):
    helper = Helper(x, n_obs, b2b_sigma)
    initial_guess = 400000, 0, 1, *np.zeros_like(b2b_sigma)
    names = ["N", "mu", "sigma"] + [f"b2b_{i}" for i in range(len(b2b_sigma))]
    m = Minuit(helper, initial_guess, grad=True, name=names)
    m.strategy = 2
    if use_scipy:
        m.scipy(method="CG")
    else:
        m.migrad()
    return m, helper.x, helper.y, helper.t
