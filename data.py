import numpy as np
from scipy.stats import norm
import torch


# def generate_data(
#     num_samples=400000, mu=0, sigma=1, b2b_sigma=0.03, bins=200, L=-3, R=3, seed=0
# ):
#     """
#     生成模拟数据
    
#     Parameters
#     ----------
#     num_samples : int
#         总样本数
#     mu : float
#         高斯分布的中心位置
#     sigma : float
#         高斯分布的标准差
#     b2b_sigma : float
#         系统误差的标准差
#     bins : int
#         直方图的bin数量
#     L : float
#         直方图的左边界
#     R : float
#         直方图的右边界
#     seed : int
#         随机数种子
    
#     Returns
#     -------
#     tuple
#         (x, n_obs, N, mu, sigma, b2b, b2b_sigma)
#     """
#     edges = np.linspace(L, R, bins + 1)
#     cdfs = norm.cdf(edges, loc=mu, scale=sigma)
#     rg = np.random.default_rng(seed)
#     n_exp = np.diff(cdfs) * num_samples
#     # n_exp_sys = n_exp * rg.normal(1, b2b, bins)
#     n_exp_sys = n_exp * (1 + b2b_sigma * rg.normal(0, 1, bins))
#     n_obs = rg.poisson(n_exp_sys)

#     x = 0.5 * (edges[:-1] + edges[1:])
#     N = rg.poisson(num_samples)
#     mu = rg.normal(mu, sigma / num_samples**0.5)
#     sigma = rg.normal(sigma, sigma / num_samples**0.5)
#     b2b = rg.normal(0, b2b_sigma, bins)
#     mask = n_obs > 0
#     x, n_obs, b2b, b2b_sigma = (
#         torch.tensor(x[mask]),
#         torch.tensor(n_obs[mask]),
#         torch.tensor(b2b[mask]),
#         torch.ones(bins)[mask] * b2b_sigma,
#     )
#     return x, n_obs, N, mu, sigma, b2b, b2b_sigma


# def generate_asimov_data(
#     num_samples=400000, mu=0, sigma=1, b2b_sigma=0.03, bins=200, L=-3, R=3
# ):
#     """
#     生成Asimov数据
    
#     Asimov数据是一种"期望"数据，用于理论预测和系统误差研究。
#     与真实数据不同，Asimov数据：
#     1. 不包含统计涨落（使用期望值而非泊松采样）
#     2. 不包含系统误差的随机实现（使用理论值）
#     3. 用于理论预测、系统误差研究和拟合算法测试
    
#     Parameters
#     ----------
#     num_samples : int
#         总样本数
#     mu : float
#         高斯分布的中心位置
#     sigma : float
#         高斯分布的标准差
#     b2b_sigma : float
#         系统误差的标准差（用于计算理论误差）
#     bins : int
#         直方图的bin数量
#     L : float
#         直方图的左边界
#     R : float
#         直方图的右边界
    
#     Returns
#     -------
#     tuple
#         (x, n_obs, N, mu, sigma, b2b, b2b_sigma)
#         其中n_obs是期望值（非整数），其他参数与真实数据相同
#     """
#     edges = np.linspace(L, R, bins + 1)
#     cdfs = norm.cdf(edges, loc=mu, scale=sigma)
#     n_exp = np.diff(cdfs) * num_samples
    
#     # Asimov数据：使用期望值，不添加系统误差的随机实现
#     # 系统误差的期望值为0，所以n_exp_sys = n_exp
#     n_exp_sys = n_exp
#     n_obs = n_exp_sys  # 使用期望值，不进行泊松采样

#     x = 0.5 * (edges[:-1] + edges[1:])
#     N = num_samples  # 使用理论值，不进行泊松采样
#     # 使用理论参数值，不添加统计涨落
#     mu = mu
#     sigma = sigma
#     b2b = np.zeros(bins)  # 系统误差的理论值为0
#     mask = n_obs > 0
#     x, n_obs, b2b, b2b_sigma = (
#         torch.tensor(x[mask]),
#         torch.tensor(n_obs[mask], dtype=torch.float64),  # 保持浮点数类型
#         torch.tensor(b2b[mask]),
#         torch.ones(bins)[mask] * b2b_sigma,
#     )
#     return x, n_obs, N, mu, sigma, b2b, b2b_sigma


# def generate_data_with_asimov(
#     num_samples=400000, mu=0, sigma=1, b2b_sigma=0.03, bins=200, L=-3, R=3, seed=0, asimov=False
# ):
#     """
#     生成数据的统一接口，可以选择生成真实数据或Asimov数据
    
#     Parameters
#     ----------
#     num_samples : int
#         总样本数
#     mu : float
#         高斯分布的中心位置
#     sigma : float
#         高斯分布的标准差
#     b2b_sigma : float
#         系统误差的标准差
#     bins : int
#         直方图的bin数量
#     L : float
#         直方图的左边界
#     R : float
#         直方图的右边界
#     seed : int
#         随机数种子（仅对真实数据有效）
#     asimov : bool
#         是否生成Asimov数据
    
#     Returns
#     -------
#     tuple
#         (x, n_obs, N, mu, sigma, b2b, b2b_sigma)
#     """
#     if asimov:
#         return generate_asimov_data(num_samples, mu, sigma, b2b_sigma, bins, L, R)
#     else:
#         return generate_data(num_samples, mu, sigma, b2b_sigma, bins, L, R, seed)

def generate_data(
    num_samples=400000, mu=0, sigma=1, b2b_sigma=0.03, bins=200, L=-3, R=3, seed=1
):
    """
    生成模拟数据
    
    Parameters
    ----------
    num_samples : int
        总样本数
    mu : float
        高斯分布的中心位置
    sigma : float
        高斯分布的标准差
    b2b_sigma : float
        系统误差的标准差
    bins : int
        直方图的bin数量
    L : float
        直方图的左边界
    R : float
        直方图的右边界
    seed : int
        随机数种子
    
    Returns
    -------
    tuple
        (x, n_obs, N, mu, sigma, b2b, b2b_sigma)
    """
    edges = np.linspace(L, R, bins + 1)
    if seed>0:
        rg = np.random.default_rng(seed)
    N = num_samples
    mu = mu
    sigma = sigma 
    x = 0.5 * (edges[:-1] + edges[1:])
    bin_width = x[1] - x[0]
    if seed>0:
        N = rg.poisson(num_samples)
        mu = rg.normal(mu, sigma / num_samples**0.5)
        sigma = rg.normal(sigma, sigma / num_samples**0.5)
        b2b = rg.normal(0, b2b_sigma, bins)
    else:
        N = num_samples
        mu = mu
        sigma = sigma
        b2b = np.zeros(bins)
    def gaus(x,mu,sigma):
        return (torch.pi * 2 * sigma**2) ** -0.5 * torch.exp(-0.5 * ((x - mu) / sigma) ** 2) * bin_width
    n_exp = gaus(torch.tensor(x),mu,sigma) * N
    if seed>0:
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