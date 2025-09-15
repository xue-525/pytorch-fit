"""
快速测试改进的混合拟合方法
"""

import torch
import numpy as np
from data import generate_data
from improved_hybrid_fit import improved_hybrid_fit
from minuit_helper import fit
from loguru import logger

def quick_test():
    """快速测试改进效果"""
    
    # 设置
    torch.set_default_dtype(torch.float64)
    
    # 生成测试数据
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200)
    
    logger.info("Quick test of improved hybrid fitting...")
    
    # 1. 纯iminuit方法
    logger.info("Running pure iminuit...")
    import time
    minuit_start = time.perf_counter()
    m, minuit_x, minuit_y, minuit_t = fit(x, n_obs, b2b_sigma, use_scipy=False)
    minuit_time = time.perf_counter() - minuit_start
    
    # 2. 改进的混合方法
    logger.info("Running improved hybrid...")
    hybrid_results = improved_hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=1000,
        sgd_lr=1e-3,
        sgd_tolerance=1e-8,
        minuit_strategy=2,
        use_scipy=False,
        minuit_tolerance=1e-6,
        max_minuit_iterations=500
    )
    
    # 比较结果
    logger.info("="*50)
    logger.info("QUICK COMPARISON RESULTS")
    logger.info("="*50)
    logger.info(f"Pure iminuit:     {minuit_time:.4f}s, {m.nfcn:5d} iterations, loss: {m.fval:.6f}")
    logger.info(f"Improved hybrid:  {hybrid_results['total_time']:.4f}s, {hybrid_results['minuit_iterations']:5d} minuit iterations, loss: {hybrid_results['final_loss']:.6f}")
    
    # 计算改进效果
    iteration_reduction = (m.nfcn - hybrid_results['minuit_iterations']) / m.nfcn * 100
    time_reduction = (minuit_time - hybrid_results['total_time']) / minuit_time * 100
    
    logger.info(f"iminuit iteration reduction: {iteration_reduction:.1f}%")
    logger.info(f"Total time reduction: {time_reduction:.1f}%")
    logger.info("="*50)
    
    # 输出chi2值
    print(f"Pure iminuit chi2 = {m.fval:.6f}")
    print(f"Improved hybrid chi2 = {hybrid_results['final_loss']:.6f}")
    
    return {
        'pure_minuit': {'time': minuit_time, 'iterations': m.nfcn, 'loss': m.fval},
        'improved_hybrid': hybrid_results
    }

if __name__ == "__main__":
    results = quick_test()
