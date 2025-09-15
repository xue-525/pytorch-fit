"""
测试精度感知的混合拟合方法
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from data import generate_data
from precision_aware_hybrid_fit import precision_aware_hybrid_fit, compare_precision_methods
from loguru import logger

def test_precision_aware_hybrid():
    """测试精度感知的混合拟合方法"""
    
    # 设置double精度
    torch.set_default_dtype(torch.float64)
    
    # 生成测试数据
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200)
    
    logger.info("Testing precision-aware hybrid fitting approach...")
    logger.info(f"True parameters: N={N_true}, mu={mu_true}, sigma={sigma_true}")
    
    # 测试精度感知的混合拟合
    results = precision_aware_hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=2000,
        sgd_lr=1e-3,
        sgd_tolerance=1e-8,
        minuit_strategy=2,
        use_scipy=False,
        minuit_tolerance=1e-6,
        max_minuit_iterations=500
    )
    
    # 打印结果
    logger.info("="*50)
    logger.info("PRECISION-AWARE HYBRID FITTING RESULTS")
    logger.info("="*50)
    logger.info(f"Total time: {results['total_time']:.4f} seconds")
    logger.info(f"SGD time: {results['sgd_time']:.4f} seconds")
    logger.info(f"iminuit time: {results['minuit_time']:.4f} seconds")
    logger.info(f"Final loss: {results['final_loss']:.6f}")
    logger.info(f"iminuit iterations: {results['minuit_iterations']}")
    logger.info(f"Improvement ratio: {results['improvement_ratio']:.6f}")
    
    logger.info("Final parameters:")
    params = results['parameters']
    logger.info(f"  N: {params['N']:.2f} (true: {N_true})")
    logger.info(f"  mu: {params['mu']:.6f} (true: {mu_true})")
    logger.info(f"  sigma: {params['sigma']:.6f} (true: {sigma_true})")
    
    # 检查参数精度
    N_error = abs(params['N'] - N_true) / N_true * 100
    mu_error = abs(params['mu'] - mu_true) / abs(mu_true) * 100 if mu_true != 0 else abs(params['mu'] - mu_true)
    sigma_error = abs(params['sigma'] - sigma_true) / sigma_true * 100
    
    logger.info("Parameter errors:")
    logger.info(f"  N error: {N_error:.2f}%")
    logger.info(f"  mu error: {mu_error:.6f}")
    logger.info(f"  sigma error: {sigma_error:.2f}%")
    
    # 精度分析
    precision_analysis = results['precision_analysis']
    logger.info("Precision analysis:")
    logger.info(f"  SGD final loss: {precision_analysis['sgd_final_loss']:.10f}")
    logger.info(f"  iminuit final loss: {precision_analysis['minuit_final_loss']:.10f}")
    logger.info(f"  Loss improvement: {precision_analysis['loss_improvement']:.2e}")
    logger.info(f"  Loss reconstruction diff: {precision_analysis['loss_reconstruction_diff']:.2e}")
    
    # 检查iminuit收敛
    m = results['minuit_object']
    logger.info(f"iminuit converged: {m.valid}")
    logger.info(f"Function evaluations: {m.nfcn}")
    logger.info(f"Gradient evaluations: {m.ngrad}")
    
    # 输出chi2值
    final_chi2 = results['final_loss']
    print(f"Final chi2 = {final_chi2:.6f}")
    
    return results

def test_comparison():
    """比较不同精度设置下的混合拟合效果"""
    
    # 设置double精度
    torch.set_default_dtype(torch.float64)
    
    # 生成测试数据
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200)
    
    logger.info("Comparing precision-aware hybrid fitting methods...")
    
    # 运行比较
    comparison_results = compare_precision_methods(x, n_obs, b2b_sigma)
    
    return comparison_results

def plot_precision_comparison(comparison_results):
    """绘制精度比较结果"""
    
    # 提取数据
    original = comparison_results['original']
    precision_aware = comparison_results['precision_aware']
    pure_minuit = comparison_results['pure_minuit']
    
    # 创建比较图
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 迭代次数比较
    methods = ['Pure iminuit', 'Original hybrid', 'Precision-aware hybrid']
    iterations = [pure_minuit['iterations'], 
                  original['minuit_object'].nfcn, 
                  precision_aware['minuit_iterations']]
    colors = ['red', 'orange', 'green']
    
    bars = ax1.bar(methods, iterations, color=colors, alpha=0.7)
    ax1.set_ylabel('iminuit Iterations')
    ax1.set_title('iminuit Iterations Comparison')
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar, iter_count in zip(bars, iterations):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{iter_count}', ha='center', va='bottom')
    
    # 2. 时间比较
    times = [pure_minuit['time'], 
             original['total_time'], 
             precision_aware['total_time']]
    
    bars = ax2.bar(methods, times, color=colors, alpha=0.7)
    ax2.set_ylabel('Total Time (seconds)')
    ax2.set_title('Total Fitting Time Comparison')
    ax2.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar, time_val in zip(bars, times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{time_val:.3f}s', ha='center', va='bottom')
    
    # 3. Loss比较
    losses = [pure_minuit['loss'], 
              original['final_loss'], 
              precision_aware['final_loss']]
    
    bars = ax3.bar(methods, losses, color=colors, alpha=0.7)
    ax3.set_ylabel('Final Loss (χ²)')
    ax3.set_title('Final Loss Comparison')
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # 添加数值标签
    for bar, loss_val in zip(bars, losses):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height * 1.1,
                f'{loss_val:.6f}', ha='center', va='bottom')
    
    # 4. 改进效果
    original_reduction = (pure_minuit['iterations'] - original['minuit_object'].nfcn) / pure_minuit['iterations'] * 100
    precision_reduction = (pure_minuit['iterations'] - precision_aware['minuit_iterations']) / pure_minuit['iterations'] * 100
    
    reductions = [0, original_reduction, precision_reduction]
    
    bars = ax4.bar(methods, reductions, color=colors, alpha=0.7)
    ax4.set_ylabel('Iteration Reduction (%)')
    ax4.set_title('iminuit Iteration Reduction')
    ax4.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar, reduction in zip(bars, reductions):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{reduction:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('precision_aware_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def quick_precision_test():
    """快速测试精度感知方法的效果"""
    
    # 设置double精度
    torch.set_default_dtype(torch.float64)
    
    # 生成测试数据
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200)
    
    logger.info("Quick test of precision-aware hybrid fitting...")
    
    # 1. 纯iminuit方法
    logger.info("Running pure iminuit...")
    from minuit_helper import fit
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
    # 快速测试精度感知方法
    # logger.info("Testing precision-aware hybrid method...")
    # precision_results = quick_precision_test()
    
    # 完整比较测试
    logger.info("\nRunning full comparison...")
    comparison_results = test_comparison()
    
    # 绘制比较结果
    logger.info("Generating comparison plots...")
    plot_precision_comparison(comparison_results)
