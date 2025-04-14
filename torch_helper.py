import time
from iminuit import Minuit
import numpy as np
import torch
from model import Loss
from loguru import logger


def fit(x, n_obs, b2b_sigma, n_iter=100, lr=1e-4):
    poisson = Loss(x, n_obs, b2b_sigma)
    optimizer = torch.optim.SGD(poisson.parameters(), lr=lr)
    schedular = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, threshold=1e-8, threshold_mode="rel"
    )

    x = []
    y = []
    t = []
    lr = []

    t0 = time.time()

    for i in range(n_iter):
        optimizer.zero_grad()
        loss = poisson()
        loss.backward()
        optimizer.step()
        # schedular.step(loss.item())
        x.append(i)
        t.append(time.time() - t0)
        y.append(loss.item())
        lr.append(optimizer.param_groups[0]["lr"])
        if len(y) >= 2 and np.abs(y[-1] - y[-2]) < 1e-7:
            break

    return x, y, t, lr, poisson
