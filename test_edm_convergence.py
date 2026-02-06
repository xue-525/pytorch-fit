"""
Test and demonstrate EDM convergence criteria in SGD fitting
Compare different EDM calculation methods: approximate, exact, and hybrid
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from data import generate_data
from torch_helper import fit
from loguru import logger
import time


def compare_edm_methods():
    """Compare different EDM calculation methods"""
    
    # Setup
    torch.set_default_dtype(torch.float64)
    
    # Generate test data
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200,seed=1)
    
    logger.info("="*60)
    logger.info("Comparing Different EDM Calculation Methods")
    logger.info("="*60)
    logger.info(f"True parameters: N={N_true}, mu={mu_true}, sigma={sigma_true}")
    
    # Method 1: Approximate EDM calculation
    logger.info("\nMethod 1: Approximate EDM calculation (fast, diagonal Hessian approximation)")
    start_time = time.time()
    x1, y1, t1, lr1, model1, edm1 = fit(
        x, n_obs, b2b_sigma, 
        n_iter=100000, 
        lr=1e-2,
        lbfgs_max_iter=20,
        lbfgs_line_search_fn='strong_wolfe',  # 使用强Wolfe线搜索
        use_edm=True,
        edm_tolerance=1e-9
    )
    time1 = time.time() - start_time
    
    # Extract fitted parameters
    with torch.no_grad():
        N1 = model1.gaus.N.item() * model1.gaus.N_scale
        mu1 = model1.gaus.mu.item() * model1.gaus.mu_scale
        sigma1 = model1.gaus.sigma.item() * model1.gaus.sigma_scale
    
    logger.info(f"Iterations: {len(x1)}")
    logger.info(f"Time: {time1:.4f} seconds")
    logger.info(f"Final loss: {y1[-1]:.6f}")
    logger.info(f"Fitted parameters: N={N1:.2f}, mu={mu1:.6f}, sigma={sigma1:.6f}")
    
    # Method 2: Exact EDM calculation
    logger.info("\nMethod 2: Exact EDM calculation (accurate, full Hessian matrix)")
    start_time = time.time()


    # 自定义L-BFGS参数
    x2, y2, t2, lr2, model2, edm2 = fit(
        x, n_obs, b2b_sigma,
        n_iter=100,
        lr=1.0,  # L-BFGS通常使用较大的学习率
        lbfgs_max_iter=20,
        lbfgs_line_search_fn='strong_wolfe',  # 使用强Wolfe线搜索
        use_edm=True,
        edm_tolerance=1e-9
    )
    time2 = time.time() - start_time
    
    with torch.no_grad():
        N2 = model2.gaus.N.item() * model2.gaus.N_scale
        mu2 = model2.gaus.mu.item() * model2.gaus.mu_scale
        sigma2 = model2.gaus.sigma.item() * model2.gaus.sigma_scale
    
    logger.info(f"Iterations: {len(x2)}")
    logger.info(f"Time: {time2:.4f} seconds")
    logger.info(f"Final loss: {y2[-1]:.6f}")
    logger.info(f"Fitted parameters: N={N2:.2f}, mu={mu2:.6f}, sigma={sigma2:.6f}")
    
    # # Method 3: Hybrid EDM calculation
    # logger.info("\nMethod 3: Hybrid EDM calculation (combines approximate and exact methods)")
    # start_time = time.time()
    # x3, y3, t3, lr3, model3, edm3 = fit(
    #     x, n_obs, b2b_sigma, 
    #     n_iter=100000, 
    #     lr=1e-2,
    #     use_edm=True,
    #     edm_tolerance=1e-7,
    #     edm_method='hybrid'
    # )
    # time3 = time.time() - start_time
    
    # with torch.no_grad():
    #     N3 = model3.gaus.N.item() * model3.gaus.N_scale
    #     mu3 = model3.gaus.mu.item() * model3.gaus.mu_scale
    #     sigma3 = model3.gaus.sigma.item() * model3.gaus.sigma_scale
    
    # logger.info(f"Iterations: {len(x3)}")
    # logger.info(f"Time: {time3:.4f} seconds")
    # logger.info(f"Final loss: {y3[-1]:.6f}")
    # logger.info(f"Fitted parameters: N={N3:.2f}, mu={mu3:.6f}, sigma={sigma3:.6f}")
    
    # 为了保持代码结构，创建空的占位符
    x3, y3, t3, lr3, model3, edm3, time3 = [], [], [], [], None, [], 0
    
    # Summary comparison
    logger.info("\n" + "="*60)
    logger.info("EDM Methods Comparison Summary")
    logger.info("="*60)
    
    # Calculate parameter errors
    def calc_errors(N_fit, mu_fit, sigma_fit):
        N_sigma = abs(N_fit - N_true) / 1300 
        mu_sigma = abs(mu_fit - mu_true) / 0.0023 
        sigma_sigma = abs(sigma_fit - sigma_true) / 0.0016
        return N_sigma, mu_sigma, sigma_sigma
    
    N_sigma1, mu_sigma1, sigma_sigma1 = calc_errors(N1, mu1, sigma1)
    N_sigma2, mu_sigma2, sigma_sigma2 = calc_errors(N2, mu2, sigma2)
    # N_sigma3, mu_sigma3, sigma_sigma3 = calc_errors(N3, mu3, sigma3)
    
    def cal_criterion(N_sigma, mu_sigma, sigma_sigma, y):
        N_sigma_sq = N_sigma**2
        mu_sigma_sq = mu_sigma**2
        sigma_sigma_sq = sigma_sigma**2
        if N_sigma_sq < y[-1]:
            logger.info(f"N_sigma_sq: {N_sigma_sq} < {y[-1]}")
        if mu_sigma_sq < y[-1]:
            logger.info(f"mu_sigma_sq:{mu_sigma_sq} < {y[-1]}")
        if sigma_sigma_sq < y[-1]:
            logger.info(f"sigma_sigma_sq:{sigma_sigma_sq} < {y[-1]}")
            
    cal_criterion(N_sigma1, mu_sigma1, sigma_sigma1, y1)
    cal_criterion(N_sigma2, mu_sigma2, sigma_sigma2, y2)
    # cal_criterion(N_sigma3, mu_sigma3, sigma_sigma3, y3)
    
    logger.info(f"Method 1 (Approximate): {len(x1):5d} iter, {time1:6.2f}s, loss {y1[-1]:8.4f}")
    logger.info(f"  Parameter errors: N={N_sigma1:.2f}σ, mu={mu_sigma1:.2f}σ, sigma={sigma_sigma1:.2f}σ")
    logger.info(f"{N_sigma1**2}")
    logger.info(f"Method 2 (Exact):       {len(x2):5d} iter, {time2:6.2f}s, loss {y2[-1]:8.4f}")
    logger.info(f"  Parameter errors: N={N_sigma2:.2f}σ, mu={mu_sigma2:.2f}σ, sigma={sigma_sigma2:.2f}σ")
    
    # logger.info(f"Method 3 (Hybrid):      {len(x3):5d} iter, {time3:6.2f}s, loss {y3[-1]:8.4f}")
    # logger.info(f"  Parameter errors: N={N_sigma3:.2f}σ, mu={mu_sigma3:.2f}σ, sigma={sigma_sigma3:.2f}σ")
    
    # Plot convergence curves separately
    plot_loss_vs_iterations(x1, y1, x2, y2, x3, y3)
    plot_loss_vs_time(t1, y1, t2, y2, t3, y3)
    plot_learning_rate_schedule(x1, lr1, x2, lr2, x3, lr3)
    # plot_parameter_errors(N_sigma1, mu_sigma1, sigma_sigma1, N_sigma2, mu_sigma2, sigma_sigma2, N_sigma3, mu_sigma3, sigma_sigma3)
    plot_edm_vs_iterations(x1, y1, edm1, x2, y2, edm2, x3, y3, edm3)
    
    return {
        'approximate': (x1, y1, t1, lr1, model1, time1, edm1),
        'exact': (x2, y2, t2, lr2, model2, time2, edm2),
        'hybrid': (x3, y3, t3, lr3, model3, time3, edm3)
    }


def plot_loss_vs_iterations(x1, y1, x2, y2, x3, y3):
    """Plot loss function vs iteration number"""
    plt.figure(figsize=(10, 6))
    plt.plot(x1, y1, 'b-', label='Approximate EDM', alpha=0.8, linewidth=2)
    plt.plot(x2, y2, 'r-', label='Exact EDM', alpha=0.8, linewidth=2)
    # plt.plot(x3, y3, 'g-', label='Hybrid EDM', alpha=0.8, linewidth=2)
    plt.xlabel('Iteration Number')
    plt.ylabel('Loss Function')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Loss Function Convergence Curves')
    plt.tight_layout()
    plt.savefig('loss_vs_iterations.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_loss_vs_time(t1, y1, t2, y2, t3, y3):
    """Plot loss function vs computation time"""
    plt.figure(figsize=(10, 6))
    plt.plot(t1, y1, 'b-', label='Approximate EDM', alpha=0.8, linewidth=2)
    plt.plot(t2, y2, 'r-', label='Exact EDM', alpha=0.8, linewidth=2)
    # plt.plot(t3, y3, 'g-', label='Hybrid EDM', alpha=0.8, linewidth=2)
    plt.xlabel('Time (seconds)')
    plt.ylabel('Loss Function')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Loss Function vs Computation Time')
    plt.tight_layout()
    plt.savefig('loss_vs_time.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_learning_rate_schedule(x1, lr1, x2, lr2, x3, lr3):
    """Plot learning rate schedule"""
    plt.figure(figsize=(10, 6))
    plt.plot(x1, lr1, 'b-', label='Approximate EDM', alpha=0.8, linewidth=2)
    plt.plot(x2, lr2, 'r-', label='Exact EDM', alpha=0.8, linewidth=2)
    # plt.plot(x3, lr3, 'g-', label='Hybrid EDM', alpha=0.8, linewidth=2)
    plt.xlabel('Iteration Number')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Learning Rate Schedule')
    plt.tight_layout()
    plt.savefig('learning_rate_schedule.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_parameter_errors(N_sigma1, mu_sigma1, sigma_sigma1, N_sigma2, mu_sigma2, sigma_sigma2, N_sigma3, mu_sigma3, sigma_sigma3):
    """Plot parameter errors comparison"""
    plt.figure(figsize=(10, 6))
    
    methods = ['Approximate\nEDM', 'Exact\nEDM', 'Hybrid\nEDM']
    x_pos = np.arange(len(methods))
    width = 0.25
    
    N_errors = [N_sigma1, N_sigma2, N_sigma3]
    mu_errors = [mu_sigma1, mu_sigma2, mu_sigma3]
    sigma_errors = [sigma_sigma1, sigma_sigma2, sigma_sigma3]
    
    plt.bar(x_pos - width, N_errors, width, label='N Error', color='blue', alpha=0.7)
    plt.bar(x_pos, mu_errors, width, label='μ Error', color='red', alpha=0.7)
    plt.bar(x_pos + width, sigma_errors, width, label='σ Error', color='green', alpha=0.7)
    
    plt.xlabel('EDM Method')
    plt.ylabel('Relative Error (σ)')
    plt.xticks(x_pos, methods)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    plt.title('Parameter Errors Comparison')
    plt.tight_layout()
    plt.savefig('parameter_errors.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_edm_vs_iterations(x1, y1, edm1, x2, y2, edm2, x3, y3, edm3):
    """Plot EDM values and loss function vs iteration number"""
    plt.style.use('Paper.mplstyle')
    plt.figure(figsize=(12, 8))
    
    # 过滤掉None值并创建有效的数据点
    def filter_edm_data(x_data, edm_data):
        valid_indices = [i for i, edm in enumerate(edm_data) if edm is not None]
        valid_x = [x_data[i] for i in valid_indices]
        valid_edm = [edm_data[i] for i in valid_indices]
        return valid_x, valid_edm
    
    x1_valid, edm1_valid = filter_edm_data(x1, edm1)
    x2_valid, edm2_valid = filter_edm_data(x2, edm2)
    # x3_valid, edm3_valid = filter_edm_data(x3, edm3)  # 注释掉hybrid方法
    
    # 子图1：EDM曲线和Loss曲线
    plt.subplot(1, 1, 1)
    
    # EDM曲线 - 使用实线，颜色鲜明
    plt.plot(x1_valid, edm1_valid, color='#1f77b4', linestyle='-', label='Approximate EDM', alpha=0.9, linewidth=3)
    # plt.plot(x2_valid, edm2_valid, color='#ff7f0e', linestyle='-', label='1/2g^T*H^(-1)*g EDM', alpha=0.9, linewidth=3)
    # plt.plot(x3_valid, edm3_valid, 'g-', label='Hybrid EDM', alpha=0.8, linewidth=2)  # 注释掉hybrid方法
    
    # Loss曲线 - 使用虚线，不同颜色
    plt.plot(x1, y1, color='#2ca02c', linestyle='--', label='Approximate Loss', alpha=0.8, linewidth=2.5)
    # plt.plot(x2, y2, color='#d62728', linestyle='--', label='1/2g^T*H^(-1)*g Loss', alpha=0.8, linewidth=2.5)    
    # 添加收敛阈值线
    plt.axhline(y=1e-7, color='black', linestyle='--', alpha=0.5, label='EDM Tolerance (1e-7)')
    # plt.axhline(y=1e-6, color='gray', linestyle=':', alpha=0.5, label='High Precision (1e-6)')
    # plt.axhline(y=1e-5, color='lightgray', linestyle=':', alpha=0.5, label='Standard (1e-5)')
    
    plt.xlabel('Iteration Number')
    plt.ylabel('Value (Log Scale)')
    plt.yscale('log')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.title('EDM and Loss Function Convergence Comparison')
    

    
    # # 子图3：EDM的局部放大图（最后1000次迭代）
    # plt.subplot(3, 1, 3)
    # max_iter = max(len(x1_valid), len(x2_valid)) if len(x1_valid) > 0 and len(x2_valid) > 0 else 0
    
    # # 截取最后1000次迭代的数据
    # def get_last_n(x_data, edm_data, n):
    #     if len(x_data) <= n:
    #         return x_data, edm_data
    #     return x_data[-n:], edm_data[-n:]
    
    # if len(x1_valid) > 0:
    #     x1_last, edm1_last = get_last_n(x1_valid, edm1_valid, 1000)
    #     plt.plot(x1_last, edm1_last, 'b-', label='Approximate EDM', alpha=0.8, linewidth=2)
    
    # if len(x2_valid) > 0:
    #     x2_last, edm2_last = get_last_n(x2_valid, edm2_valid, 1000)
    #     plt.plot(x2_last, edm2_last, 'r-', label='Exact EDM', alpha=0.8, linewidth=2)
    
    # # x3_last, edm3_last = get_last_n(x3_valid, edm3_valid, 1000)  # 注释掉hybrid方法
    # # plt.plot(x3_last, edm3_last, 'g-', label='Hybrid EDM', alpha=0.8, linewidth=2)  # 注释掉hybrid方法
    
    # # 添加收敛阈值线
    # plt.axhline(y=1e-7, color='black', linestyle='--', alpha=0.5, label='EDM Tolerance (1e-7)')
    # plt.axhline(y=1e-6, color='gray', linestyle=':', alpha=0.5, label='High Precision (1e-6)')
    # plt.axhline(y=1e-5, color='lightgray', linestyle=':', alpha=0.5, label='Standard (1e-5)')
    
    # plt.xlabel('Iteration Number')
    # plt.ylabel('EDM Value')
    # plt.yscale('log')
    # plt.legend()
    # plt.grid(True, alpha=0.3)
    # plt.title('EDM Convergence Curves (Last 1000 Iterations)')
    
    plt.tight_layout()
    plt.savefig('edm_vs_iterations2.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # 打印EDM统计信息
    print("\nEDM Statistics:")
    print("="*50)
    for method, edm_data in [("Approximate", edm1_valid), ("Exact", edm2_valid)]:  # 注释掉hybrid方法
        if edm_data:
            print(f"{method:12s}: Initial EDM = {edm_data[0]:.2e}, Final EDM = {edm_data[-1]:.2e}, "
                  f"Min EDM = {min(edm_data):.2e}, Max EDM = {max(edm_data):.2e}")
        else:
            print(f"{method:12s}: No EDM data available")


def demonstrate_edm_physics():
    """
    Demonstrate the physical meaning and mathematical principles of EDM
    """
    logger.info("\n" + "="*60)
    logger.info("EDM (Estimated Distance to Minimum) Physical Meaning")
    logger.info("="*60)
    
    print("""
    Mathematical Definition and Physical Meaning of EDM:
    ===================================================
    
    1. Mathematical Formula:
       EDM = 1/2 * g^T * H^(-1) * g
       
       Where:
       - g: gradient vector ∇f(x)
       - H: Hessian matrix (second derivative matrix)
       - H^(-1): inverse Hessian matrix (error matrix)
    
    2. Physical Meaning:
       EDM estimates the "distance" from current parameter position to the true minimum.
       
       - Near the minimum, the function can be approximated by quadratic form:
         f(x) ≈ f(x_min) + 1/2 * (x-x_min)^T * H * (x-x_min)
       
       - EDM is actually the function value difference from current point to minimum
         under this quadratic approximation:
         EDM ≈ f(x) - f(x_min)
       
       - It comprehensively considers:
         * Gradient magnitude (first-order information): larger gradient means farther from minimum
         * Function curvature (second-order information): considers curvature in different directions through Hessian matrix
    
    3. Convergence Criteria in iMinuit:
       - Standard convergence: EDM < tolerance * 2 * UP
       - Where:
         * tolerance: user-defined tolerance (default 1e-4)
         * UP: error definition (1.0 for χ² fitting, 0.5 for negative log-likelihood)
       
       - For χ² fitting, default criterion is: EDM < 2e-4
    
    4. Applying EDM in SGD:
       Since SGD usually doesn't have exact Hessian matrix, we use approximation methods:
       
       a) Diagonal Hessian approximation:
          Assume H is diagonal matrix, H_ii ≈ 1/lr (inverse of learning rate)
          Then: EDM ≈ lr * ||g||²/2
       
       b) Loss history estimation:
          Use recent loss value changes to estimate second derivatives
          EDM ≈ |Δf|² / (2 * |Δ²f|)
       
       c) Hybrid method:
          Combine multiple estimation methods, taking average or weighted average
    
    5. EDM Threshold Selection:
       - EDM < 1e-3: general convergence (suitable for most applications)
       - EDM < 1e-4: standard convergence (iMinuit default)
       - EDM < 1e-6: high precision convergence (for precision measurements)
       - EDM < 1e-8: extremely high precision (special requirements)
    
    6. EDM vs Traditional Convergence Criteria:
       Traditional method: |f(x_n) - f(x_{n-1})| < ε
       - Only considers function value changes
       - May stop prematurely in flat regions
       - Doesn't consider parameter space scale
       
       EDM method:
       - Considers gradient and curvature information
       - More robust convergence criteria
       - Automatically adapts to parameter space scale
       - Related to parameter error estimation
    """)


def compare_learning_rate_methods():
    """Compare fixed vs dynamic learning rate scheduling methods"""
    
    # Setup
    torch.set_default_dtype(torch.float64)
    
    # Generate test data
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200)
    
    logger.info("\n" + "="*60)
    logger.info("Comparing Fixed vs Dynamic Learning Rate Methods")
    logger.info("="*60)
    logger.info(f"True parameters: N={N_true}, mu={mu_true}, sigma={sigma_true}")
    
    # Method 1: Fixed learning rate (traditional SGD)
    logger.info("\nMethod 1: Fixed Learning Rate (traditional SGD)")
    start_time = time.time()
    x1, y1, t1, lr1, model1, edm1 = fit(
        x, n_obs, b2b_sigma, 
        n_iter=100000, 
        lr=1e-2,
        use_edm=True,
        edm_tolerance=1e-7,
        edm_method='approximate',
        use_scheduler=False  # Fixed learning rate
    )
    time1 = time.time() - start_time
    
    # Extract fitted parameters
    with torch.no_grad():
        N1 = model1.gaus.N.item() * model1.gaus.N_scale
        mu1 = model1.gaus.mu.item() * model1.gaus.mu_scale
        sigma1 = model1.gaus.sigma.item() * model1.gaus.sigma_scale
    
    logger.info(f"Iterations: {len(x1)}")
    logger.info(f"Time: {time1:.4f} seconds")
    logger.info(f"Final loss: {y1[-1]:.6f}")
    logger.info(f"Fitted parameters: N={N1:.2f}, mu={mu1:.6f}, sigma={sigma1:.6f}")
    
    # Method 2: ReduceLROnPlateau scheduler (adaptive based on loss plateau)
    logger.info("\nMethod 2: ReduceLROnPlateau (reduces LR when loss plateaus)")
    start_time = time.time()
    x2, y2, t2, lr2, model2, edm2 = fit(
        x, n_obs, b2b_sigma, 
        n_iter=100000, 
        lr=1e-2,  # Initial learning rate
        use_edm=True,
        edm_tolerance=1e-7,
        edm_method='approximate',
        use_scheduler=True,
        scheduler_type='plateau',
        scheduler_params={'factor': 0.5, 'patience': 30, 'threshold': 1e-5, 'min_lr': 1e-6}
    )
    time2 = time.time() - start_time
    
    with torch.no_grad():
        N2 = model2.gaus.N.item() * model2.gaus.N_scale
        mu2 = model2.gaus.mu.item() * model2.gaus.mu_scale
        sigma2 = model2.gaus.sigma.item() * model2.gaus.sigma_scale
    
    logger.info(f"Iterations: {len(x2)}")
    logger.info(f"Time: {time2:.4f} seconds")
    logger.info(f"Final loss: {y2[-1]:.6f}")
    logger.info(f"Fitted parameters: N={N2:.2f}, mu={mu2:.6f}, sigma={sigma2:.6f}")
    
    # Method 3: Cosine Annealing scheduler
    logger.info("\nMethod 3: Cosine Annealing (smooth periodic LR reduction)")
    start_time = time.time()
    x3, y3, t3, lr3, model3, edm3 = fit(
        x, n_obs, b2b_sigma, 
        n_iter=100000, 
        lr=1e-2,  # Initial learning rate
        use_edm=True,
        edm_tolerance=1e-7,
        edm_method='approximate',
        use_scheduler=True,
        scheduler_type='cosine',
        scheduler_params={'T_max': 500, 'eta_min': 1e-6}
    )
    time3 = time.time() - start_time
    
    with torch.no_grad():
        N3 = model3.gaus.N.item() * model3.gaus.N_scale
        mu3 = model3.gaus.mu.item() * model3.gaus.mu_scale
        sigma3 = model3.gaus.sigma.item() * model3.gaus.sigma_scale
    
    logger.info(f"Iterations: {len(x3)}")
    logger.info(f"Time: {time3:.4f} seconds")
    logger.info(f"Final loss: {y3[-1]:.6f}")
    logger.info(f"Fitted parameters: N={N3:.2f}, mu={mu3:.6f}, sigma={sigma3:.6f}")
    
    # Summary comparison
    logger.info("\n" + "="*60)
    logger.info("Learning Rate Methods Comparison Summary")
    logger.info("="*60)
    
    # Calculate parameter errors
    def calc_errors(N_fit, mu_fit, sigma_fit):
        N_err = abs(N_fit - N_true) / N_true * 100
        mu_err = abs(mu_fit - mu_true) / abs(mu_true) * 100 if mu_true != 0 else abs(mu_fit - mu_true)
        sigma_err = abs(sigma_fit - sigma_true) / sigma_true * 100
        return N_err, mu_err, sigma_err
    
    N_err1, mu_err1, sigma_err1 = calc_errors(N1, mu1, sigma1)
    N_err2, mu_err2, sigma_err2 = calc_errors(N2, mu2, sigma2)
    N_err3, mu_err3, sigma_err3 = calc_errors(N3, mu3, sigma3)
    
    logger.info(f"Method 1 (Fixed LR):        {len(x1):5d} iter, {time1:6.2f}s, loss {y1[-1]:8.4f}")
    logger.info(f"  Parameter errors: N={N_err1:.2f}%, mu={mu_err1:.2f}%, sigma={sigma_err1:.2f}%")
    
    logger.info(f"Method 2 (Plateau LR):      {len(x2):5d} iter, {time2:6.2f}s, loss {y2[-1]:8.4f}")
    logger.info(f"  Parameter errors: N={N_err2:.2f}%, mu={mu_err2:.2f}%, sigma={sigma_err2:.2f}%")
    
    logger.info(f"Method 3 (Cosine LR):       {len(x3):5d} iter, {time3:6.2f}s, loss {y3[-1]:8.4f}")
    logger.info(f"  Parameter errors: N={N_err3:.2f}%, mu={mu_err3:.2f}%, sigma={sigma_err3:.2f}%")
    
    # Plot comparison for learning rate methods
    plot_lr_comparison(x1, y1, lr1, x2, y2, lr2, x3, y3, lr3)
    plot_edm_vs_iterations(x1, y1, edm1, x2, y2, edm2, x3, y3, edm3)
    
    return {
        'fixed_lr': (x1, y1, t1, lr1, model1, time1, edm1),
        'plateau_scheduler': (x2, y2, t2, lr2, model2, time2, edm2),
        'cosine_scheduler': (x3, y3, t3, lr3, model3, time3, edm3)
    }


def plot_lr_comparison(x1, y1, lr1, x2, y2, lr2, x3, y3, lr3):
    """Plot comparison of learning rate methods"""
    
    # Plot 1: Loss convergence
    plt.figure(figsize=(10, 6))
    plt.plot(x1, y1, 'b-', label='Fixed LR', alpha=0.8, linewidth=2)
    plt.plot(x2, y2, 'r-', label='ReduceLROnPlateau', alpha=0.8, linewidth=2)
    plt.plot(x3, y3, 'g-', label='Cosine Annealing', alpha=0.8, linewidth=2)
    plt.xlabel('Iteration Number')
    plt.ylabel('Loss Function')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Loss Convergence: Fixed vs Adaptive Learning Rate')
    plt.tight_layout()
    plt.savefig('lr_method_loss_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Plot 2: Learning rate evolution
    plt.figure(figsize=(10, 6))
    plt.plot(x1, lr1, 'b-', label='Fixed LR', alpha=0.8, linewidth=2)
    plt.plot(x2, lr2, 'r-', label='ReduceLROnPlateau', alpha=0.8, linewidth=2)
    plt.plot(x3, lr3, 'g-', label='Cosine Annealing', alpha=0.8, linewidth=2)
    plt.xlabel('Iteration Number')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Learning Rate Evolution: Fixed vs Adaptive')
    plt.tight_layout()
    plt.savefig('lr_method_evolution.png', dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    # Run EDM method comparison tests
    results_edm = compare_edm_methods()
    
    # Run learning rate method comparison tests
    # results_lr = compare_learning_rate_methods()
    
    # Display EDM physical meaning
    demonstrate_edm_physics()
