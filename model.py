import torch.nn as nn
import torch
from loguru import logger
from functools import lru_cache
import numpy as np
import hashlib

torch.set_default_dtype(torch.float64)


# 全局字典，为每个不同的 x 存储一个缓存函数
_x_cache_functions = {}


def _get_x_hash(x: torch.Tensor) -> str:
    """生成 x 张量的哈希值"""
    x_np = x.detach().cpu().numpy()
    return hashlib.md5(x_np.tobytes()).hexdigest()


def _create_cached_exp_function(x: torch.Tensor):
    """
    为特定的 x 创建一个缓存的 exp 计算函数
    
    Parameters
    ----------
    x : torch.Tensor
        输入数据点
        
    Returns
    -------
    callable
        缓存的 exp 计算函数
    """
    # 存储 x 的副本（用于计算）
    x_np = x.detach().cpu().numpy()
    x_tuple = tuple(x_np.flatten())
    x_shape = x.shape
    x_device = x.device
    
    @lru_cache(maxsize=128)
    def _cached_exp(mu: float, sigma: float) -> tuple:
        """
        使用 lru_cache 缓存 exp 计算
        
        Parameters
        ----------
        mu : float
            均值参数
        sigma : float
            标准差参数
            
        Returns
        -------
        tuple
            exp 计算结果的元组（仅值，不包含梯度信息）
        """
        # 将 x_tuple 转换回 torch.Tensor
        x_tensor = torch.tensor(x_tuple, dtype=torch.float64).reshape(x_shape)
        
        # 计算 exp（使用 detach 的值，因为这是缓存的值）
        # 注意：缓存的 exp 值不包含梯度信息，但我们可以用它来检查是否需要重新计算
        exp_result = torch.exp(-0.5 * ((x_tensor - mu) / sigma) ** 2)
        
        # 返回元组（可哈希）
        return tuple(exp_result.detach().cpu().numpy().flatten())
    
    return _cached_exp, x_tuple, x_shape, x_device


def compute_exp_with_cache(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """
    使用 lru_cache 计算 exp 值
    
    当参数 (mu, sigma) 相同时，使用缓存的值。
    注意：为了保持梯度信息，我们总是重新计算，但使用缓存来检查是否需要计算。
    如果参数相同且不需要梯度，可以直接使用缓存值。
    
    Parameters
    ----------
    x : torch.Tensor
        输入数据点
    mu : torch.Tensor
        均值（标量）
    sigma : torch.Tensor
        标准差（标量）
        
    Returns
    -------
    torch.Tensor
        exp 计算结果（保持梯度信息）
    """
    # 将参数转换为 Python 标量用于缓存键
    mu_val = float(mu.item())
    sigma_val = float(sigma.item())
    
    # 获取 x 的哈希值
    x_hash = _get_x_hash(x)
    
    # 获取或创建该 x 的缓存函数
    if x_hash not in _x_cache_functions:
        _x_cache_functions[x_hash] = _create_cached_exp_function(x)
    
    cached_func, x_tuple, x_shape, x_device = _x_cache_functions[x_hash]
    
    # 检查是否需要梯度
    requires_grad = mu.requires_grad or sigma.requires_grad or x.requires_grad
    
    if not requires_grad:
        # 如果不需要梯度，可以使用缓存的值
        exp_tuple = cached_func(mu_val, sigma_val)
        exp_result = torch.tensor(exp_tuple, dtype=torch.float64, device=x.device)
        exp_result = exp_result.reshape(x.shape)
        return exp_result
    else:
        # 如果需要梯度，必须重新计算（但可以检查缓存来跳过重复计算）
        # 实际上，在需要梯度的情况下，参数每次都会不同（因为优化器会更新）
        # 所以这里直接计算
        exp_result = torch.exp(-0.5 * ((x - mu) / sigma) ** 2)
        return exp_result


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
        # 使用缓存的 exp 计算
        exp_value = compute_exp_with_cache(self.x, mu, sigma)
        n_exp = (
            N
            * (torch.pi * 2 * sigma**2) ** -0.5
            * exp_value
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
    ):
        super(Loss, self).__init__()
        self.n_obs = n_obs
        self.gaus = Gaus(x, b2b_sigma)
        # Counters for instrumentation
        self.forward_calls = 0
        self.backward_calls = 0
        self.autograd_grad_calls = 0

    def forward(self):
        # Count chi2 (loss) evaluations
        self.forward_calls += 1
        n_exp = self.gaus()
        p2 = self.n_obs * torch.log(self.n_obs / n_exp)
        ll = torch.sum(n_exp - self.n_obs + p2)
        pull = self.gaus.alpha**2
        # return ll + pull.sum()
        return (((n_exp - self.n_obs) ** 2 / self.n_obs) + pull).sum()
        # return (pull + self.gaus.N + self.gaus.mu + self.gaus.sigma).sum()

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
