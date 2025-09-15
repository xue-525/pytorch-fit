#!/usr/bin/env python3
"""
测试Asimov数据生成功能
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import generate_data, generate_asimov_data, generate_data_with_asimov

def test_asimov_data():
    """测试Asimov数据生成功能"""
    
    print("Testing Asimov data generation...")
    
    # 设置参数
    num_samples = 100000
    mu = 0.0
    sigma = 1.0
    b2b_sigma = 0.05
    bins = 100
    L = -4
    R = 4
    
    # 生成真实数据
    print("Generating real data...")
    x_real, n_obs_real, N_real, mu_real, sigma_real, b2b_real, b2b_sigma_real = generate_data(
        num_samples=num_samples, mu=mu, sigma=sigma, b2b_sigma=b2b_sigma, 
        bins=bins, L=L, R=R, seed=42
    )
    
    # 生成Asimov数据
    print("Generating Asimov data...")
    x_asimov, n_obs_asimov, N_asimov, mu_asimov, sigma_asimov, b2b_asimov, b2b_sigma_asimov = generate_asimov_data(
        num_samples=num_samples, mu=mu, sigma=sigma, b2b_sigma=b2b_sigma, 
        bins=bins, L=L, R=R
    )
    
    # 使用统一接口生成Asimov数据
    print("Generating Asimov data using unified interface...")
    x_asimov2, n_obs_asimov2, N_asimov2, mu_asimov2, sigma_asimov2, b2b_asimov2, b2b_sigma_asimov2 = generate_data_with_asimov(
        num_samples=num_samples, mu=mu, sigma=sigma, b2b_sigma=b2b_sigma, 
        bins=bins, L=L, R=R, seed=42, asimov=True
    )
    
    # 打印比较结果
    print("\n" + "="*60)
    print("Data Comparison")
    print("="*60)
    
    print(f"Real data:")
    print(f"  N: {N_real:.0f} (expected: {num_samples})")
    print(f"  mu: {mu_real:.6f} (expected: {mu})")
    print(f"  sigma: {sigma_real:.6f} (expected: {sigma})")
    print(f"  n_obs type: {n_obs_real.dtype}")
    print(f"  n_obs range: {n_obs_real.min().item():.1f} - {n_obs_real.max().item():.1f}")
    print(f"  b2b range: {b2b_real.min().item():.4f} - {b2b_real.max().item():.4f}")
    
    print(f"\nAsimov data:")
    print(f"  N: {N_asimov:.0f} (expected: {num_samples})")
    print(f"  mu: {mu_asimov:.6f} (expected: {mu})")
    print(f"  sigma: {sigma_asimov:.6f} (expected: {sigma})")
    print(f"  n_obs type: {n_obs_asimov.dtype}")
    print(f"  n_obs range: {n_obs_asimov.min().item():.1f} - {n_obs_asimov.max().item():.1f}")
    print(f"  b2b range: {b2b_asimov.min().item():.4f} - {b2b_asimov.max().item():.4f}")
    
    print(f"\nUnified interface Asimov data:")
    print(f"  N: {N_asimov2:.0f} (expected: {num_samples})")
    print(f"  mu: {mu_asimov2:.6f} (expected: {mu})")
    print(f"  sigma: {sigma_asimov2:.6f} (expected: {sigma})")
    print(f"  n_obs type: {n_obs_asimov2.dtype}")
    print(f"  n_obs range: {n_obs_asimov2.min().item():.1f} - {n_obs_asimov2.max().item():.1f}")
    print(f"  b2b range: {b2b_asimov2.min().item():.4f} - {b2b_asimov2.max().item():.4f}")
    
    # 验证统一接口的一致性
    print(f"\nUnified interface consistency check:")
    print(f"  x values match: {torch.allclose(x_asimov, x_asimov2)}")
    print(f"  n_obs values match: {torch.allclose(n_obs_asimov, n_obs_asimov2)}")
    print(f"  N values match: {N_asimov == N_asimov2}")
    print(f"  mu values match: {mu_asimov == mu_asimov2}")
    print(f"  sigma values match: {sigma_asimov == sigma_asimov2}")
    
    # 创建比较图
    print("\nCreating comparison plots...")
    
    # 图1：数据分布比较
    plt.figure(figsize=(15, 10))
    
    # 子图1：真实数据
    plt.subplot(2, 2, 1)
    plt.bar(x_real.numpy(), n_obs_real.numpy(), width=0.08, alpha=0.7, color='blue', label='Real Data')
    plt.xlabel('x')
    plt.ylabel('Counts')
    plt.title('Real Data Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2：Asimov数据
    plt.subplot(2, 2, 2)
    plt.bar(x_asimov.numpy(), n_obs_asimov.numpy(), width=0.08, alpha=0.7, color='red', label='Asimov Data')
    plt.xlabel('x')
    plt.ylabel('Counts')
    plt.title('Asimov Data Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3：重叠比较
    plt.subplot(2, 2, 3)
    plt.bar(x_real.numpy(), n_obs_real.numpy(), width=0.08, alpha=0.5, color='blue', label='Real Data')
    plt.bar(x_asimov.numpy(), n_obs_asimov.numpy(), width=0.08, alpha=0.5, color='red', label='Asimov Data')
    plt.xlabel('x')
    plt.ylabel('Counts')
    plt.title('Real vs Asimov Data Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图4：差异分析
    plt.subplot(2, 2, 4)
    # 计算差异（需要对齐x值）
    x_common = torch.intersect1d(x_real, x_asimov)
    real_indices = torch.searchsorted(x_real, x_common)
    asimov_indices = torch.searchsorted(x_asimov, x_common)
    
    real_common = n_obs_real[real_indices]
    asimov_common = n_obs_asimov[asimov_indices]
    diff = real_common - asimov_common
    
    plt.bar(x_common.numpy(), diff.numpy(), width=0.08, alpha=0.7, color='green', label='Real - Asimov')
    plt.xlabel('x')
    plt.ylabel('Count Difference')
    plt.title('Real - Asimov Difference')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('asimov_data_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved asimov_data_comparison.png")
    
    # 图2：统计特性比较
    plt.figure(figsize=(12, 8))
    
    # 子图1：数据平滑性比较
    plt.subplot(2, 2, 1)
    plt.plot(x_real.numpy(), n_obs_real.numpy(), 'b-', alpha=0.7, label='Real Data', linewidth=1)
    plt.plot(x_asimov.numpy(), n_obs_asimov.numpy(), 'r-', alpha=0.7, label='Asimov Data', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('Counts')
    plt.title('Data Smoothness Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2：累积分布
    plt.subplot(2, 2, 2)
    cumsum_real = torch.cumsum(n_obs_real, dim=0)
    cumsum_asimov = torch.cumsum(n_obs_asimov, dim=0)
    plt.plot(x_real.numpy(), cumsum_real.numpy(), 'b-', alpha=0.7, label='Real Data', linewidth=1)
    plt.plot(x_asimov.numpy(), cumsum_asimov.numpy(), 'r-', alpha=0.7, label='Asimov Data', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('Cumulative Counts')
    plt.title('Cumulative Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3：相对误差
    plt.subplot(2, 2, 3)
    rel_error = (real_common - asimov_common) / asimov_common * 100
    plt.bar(x_common.numpy(), rel_error.numpy(), width=0.08, alpha=0.7, color='orange', label='Relative Error (%)')
    plt.xlabel('x')
    plt.ylabel('Relative Error (%)')
    plt.title('Relative Error: (Real - Asimov) / Asimov')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图4：统计摘要
    plt.subplot(2, 2, 4)
    stats_data = [
        ['Total Counts', f'{n_obs_real.sum().item():.0f}', f'{n_obs_asimov.sum().item():.0f}'],
        ['Mean Counts', f'{n_obs_real.mean().item():.2f}', f'{n_obs_asimov.mean().item():.2f}'],
        ['Std Counts', f'{n_obs_real.std().item():.2f}', f'{n_obs_asimov.std().item():.2f}'],
        ['Min Counts', f'{n_obs_real.min().item():.0f}', f'{n_obs_asimov.min().item():.0f}'],
        ['Max Counts', f'{n_obs_real.max().item():.0f}', f'{n_obs_asimov.max().item():.0f}']
    ]
    
    plt.axis('off')
    table = plt.table(cellText=stats_data, 
                     colLabels=['Statistic', 'Real Data', 'Asimov Data'],
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    plt.title('Statistical Summary')
    
    plt.tight_layout()
    plt.savefig('asimov_statistics_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved asimov_statistics_comparison.png")
    
    print("\nAsimov data test completed successfully!")
    print("Generated files:")
    print("- asimov_data_comparison.png")
    print("- asimov_statistics_comparison.png")
    
    return {
        'real_data': (x_real, n_obs_real, N_real, mu_real, sigma_real, b2b_real, b2b_sigma_real),
        'asimov_data': (x_asimov, n_obs_asimov, N_asimov, mu_asimov, sigma_asimov, b2b_asimov, b2b_sigma_asimov)
    }

if __name__ == "__main__":
    results = test_asimov_data()
