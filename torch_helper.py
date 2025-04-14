import time
from iminuit import Minuit
import numpy as np
import torch
from model import Loss
from loguru import logger


def fit(x, n_obs, b2b, b2b_sigma, n_iter=100, lr=1e-4):
    names = ["N", "mu", "sigma"] + [f"b2b_{i}" for i in range(len(b2b))]
    poisson = Loss(x, n_obs, b2b, b2b_sigma)
    optimizer = torch.optim.SGD(poisson.parameters(), lr=lr)

    x = []
    y = []
    t = []

    t0 = time.time()
    for i in range(n_iter):
        optimizer.zero_grad()
        loss = poisson()
        loss.backward()
        optimizer.step()
        x.append(i)
        t.append(time.time() - t0)
        y.append(loss.item())

    return x, y, t, poisson
