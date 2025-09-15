"""
快速测试精度感知的混合拟合方法
"""

import torch
import numpy as np
from data import generate_data
from precision_aware_hybrid_fit import precision_aware_hybrid_fit
from minuit_helper import fit
from loguru import logger

def quick_precision_test():
    """快速测试精度感知方法的效果"""
    
    # 设置double精度
    torch.set_default_dtype(torch.float64)
    
    # 生成测试数据
    x, n_obs, N_true, mu_true, sigma_true, b2b, b2b_sigma = generate_data(bins=200)
    
    logger.info("Quick test of precision-aware hybrid fitting...")
    
    # 1. 纯iminuit方法
    logger.info("Running pure iminuit...")
    import time
    minuit_start = time.perf_counter()
    m, minuit_x, minuit_y, minuit_t = fit(x, n_obs, b2b_sigma, use_scipy=False)
    minuit_time = time.perf_counter() - minuit_start
    
    # 2. 精度感知混合方法
    logger.info("Running precision-aware hybrid...")
    precision_results = precision_aware_hybrid_fit(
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
    logger.info("PRECISION-AWARE QUICK COMPARISON RESULTS")
    logger.info("="*50)
    logger.info(f"Pure iminuit:     {minuit_time:.4f}s, {m.nfcn:5d} iterations, loss: {m.fval:.6f}")
    logger.info(f"Precision-aware:  {precision_results['total_time']:.4f}s, {precision_results['minuit_iterations']:5d} minuit iterations, loss: {precision_results['final_loss']:.6f}")
    
    # 计算改进效果
    iteration_reduction = (m.nfcn - precision_results['minuit_iterations']) / m.nfcn * 100
    time_reduction = (minuit_time - precision_results['total_time']) / minuit_time * 100
    
    logger.info(f"iminuit iteration reduction: {iteration_reduction:.1f}%")
    logger.info(f"Total time reduction: {time_reduction:.1f}%")
    
    # 精度分析
    precision_analysis = precision_results['precision_analysis']
    logger.info(f"Loss improvement: {precision_analysis['loss_improvement']:.2e}")
    logger.info(f"Loss reconstruction diff: {precision_analysis['loss_reconstruction_diff']:.2e}")
    logger.info("="*50)
    
    # 输出chi2值
    print(f"Pure iminuit chi2 = {m.fval:.6f}")
    print(f"Precision-aware hybrid chi2 = {precision_results['final_loss']:.6f}")
    
    return {
        'pure_minuit': {'time': minuit_time, 'iterations': m.nfcn, 'loss': m.fval},
        'precision_aware': precision_results
    }

if __name__ == "__main__":
    results = quick_precision_test()
