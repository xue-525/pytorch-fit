import time
import numpy as np
import torch
from iminuit import Minuit
from model import Loss
from loguru import logger


class PrecisionAwareHybridHelper:
    """精度感知的混合拟合助手类，确保SGD和iminuit使用相同的数值精度"""
    def __init__(self, x, n_obs, b2b_sigma, sgd_model):
        self.x = x
        self.n_obs = n_obs
        self.loss = Loss(x, n_obs, b2b_sigma)
        self.sgd_model = sgd_model
        self.n1 = 0
        self.n2 = 0
        self.x_trace = []
        self.t_trace = []
        self.y_trace = []
        self.t0 = time.perf_counter()
        
        # 存储SGD的最终参数作为参考
        with torch.no_grad():
            self.sgd_final_loss = self.loss().item()

    def __call__(self, args):
        N, mu, sigma, *b2b = args
        # 确保参数是double精度
        b2b = torch.tensor(b2b, dtype=torch.float64)
        self.loss.gaus.update(N, mu, sigma, b2b)
        self.n1 += 1
        chi2 = self.loss().item()
        t = time.perf_counter()
        self.x_trace.append(self.n1 + self.n2)
        self.t_trace.append(t - self.t0)
        self.y_trace.append(chi2)
        return chi2

    def grad(self, args):
        N, mu, sigma, *b2b = args
        # 确保参数是double精度
        b2b = torch.tensor(b2b, dtype=torch.float64)
        self.loss.gaus.update(N, mu, sigma, b2b)
        self.n2 += 1
        self.loss.zero_grad()
        self.loss().backward()
        grad = self.loss.gaus.grad()
        t = time.perf_counter()
        self.x_trace.append(self.n1 + self.n2)
        self.t_trace.append(t - self.t0)
        self.y_trace.append(self.y_trace[-1] if self.y_trace else 0)
        return grad


def precision_aware_hybrid_fit(x, n_obs, b2b_sigma, 
                              sgd_iterations=100, 
                              sgd_lr=1e-4, 
                              sgd_tolerance=1e-7,
                              minuit_strategy=2,
                              use_scipy=False,
                              minuit_tolerance=1e-6,
                              max_minuit_iterations=1000):
    """
    精度感知的混合拟合方法，解决SGD和iminuit之间的精度差异问题
    
    关键改进：
    1. 确保SGD使用double精度
    2. 精确的参数传递和转换
    3. 更好的收敛控制
    4. 精度一致性检查
    """
    
    total_start_time = time.perf_counter()
    
    # 确保使用double精度
    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    
    try:
        # Phase 1: 高精度SGD拟合
        logger.info("Starting precision-aware SGD phase...")
        sgd_start_time = time.perf_counter()
        
        # 确保输入数据是double精度
        x = x.double()
        n_obs = n_obs.double()
        b2b_sigma = b2b_sigma.double()
        
        poisson = Loss(x, n_obs, b2b_sigma)
        
        # 使用Adam优化器，通常比SGD更稳定
        optimizer = torch.optim.Adam(poisson.parameters(), lr=sgd_lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, threshold=1e-12, threshold_mode="rel", patience=50, factor=0.5
        )

        sgd_x = []
        sgd_y = []
        sgd_t = []
        sgd_lr = []

        for i in range(sgd_iterations):
            optimizer.zero_grad()
            loss = poisson()
            loss.backward()
            optimizer.step()
            scheduler.step(loss.item())
            
            sgd_x.append(i)
            sgd_t.append(time.perf_counter() - sgd_start_time)
            sgd_y.append(loss.item())
            sgd_lr.append(optimizer.param_groups[0]["lr"])
            
            # 更严格的收敛检查
            if len(sgd_y) >= 20:
                recent_losses = sgd_y[-20:]
                loss_std = np.std(recent_losses)
                loss_mean = np.mean(recent_losses)
                if loss_std < sgd_tolerance and loss_mean < sgd_y[0] * 0.1:
                    logger.info(f"SGD converged after {i+1} iterations (std={loss_std:.2e})")
                    break
        
        sgd_time = time.perf_counter() - sgd_start_time
        logger.info(f"SGD phase completed in {sgd_time:.4f} seconds, final loss: {sgd_y[-1]:.6f}")
        
        # 高精度参数提取
        with torch.no_grad():
            N_sgd = float(poisson.gaus.N.item() * poisson.gaus.N_scale)
            mu_sgd = float(poisson.gaus.mu.item() * poisson.gaus.mu_scale)
            sigma_sgd = float(poisson.gaus.sigma.item() * poisson.gaus.sigma_scale)
            b2b_sgd = (poisson.gaus.alpha * poisson.gaus.b2b_scale).cpu().numpy().astype(np.float64)
        
        logger.info(f"SGD parameters (double precision): N={N_sgd:.8f}, mu={mu_sgd:.10f}, sigma={sigma_sgd:.10f}")
        
        # 精度一致性检查
        logger.info("Checking precision consistency...")
        with torch.no_grad():
            # 使用提取的参数重新计算loss
            poisson.gaus.update(N_sgd, mu_sgd, sigma_sgd, torch.tensor(b2b_sgd, dtype=torch.float64))
            reconstructed_loss = poisson().item()
            loss_diff = abs(reconstructed_loss - sgd_y[-1])
            logger.info(f"Loss reconstruction difference: {loss_diff:.2e}")
            
            if loss_diff > 1e-6:
                logger.warning(f"Large loss difference detected: {loss_diff:.2e}")
        
        # Phase 2: 高精度iminuit拟合
        logger.info("Starting precision-aware iminuit phase...")
        minuit_start_time = time.perf_counter()
        
        # 创建高精度初始猜测
        initial_guess = (N_sgd, mu_sgd, sigma_sgd, *b2b_sgd)
        names = ["N", "mu", "sigma"] + [f"b2b_{i}" for i in range(len(b2b_sigma))]
        
        # 创建精度感知助手
        helper = PrecisionAwareHybridHelper(x, n_obs, b2b_sigma, poisson)
        m = Minuit(helper, initial_guess, grad=True, name=names)
        m.strategy = minuit_strategy
        
        # 设置高精度收敛标准
        m.tol = minuit_tolerance
        m.errordef = 1.0
        
        # 运行iminuit优化
        try:
            if use_scipy:
                m.scipy(method="CG", options={'maxiter': max_minuit_iterations, 'gtol': minuit_tolerance})
            else:
                m.migrad()
        except Exception as e:
            logger.warning(f"iminuit optimization failed: {e}")
            # 如果失败，尝试更宽松的设置
            m.tol = minuit_tolerance * 100
            if use_scipy:
                m.scipy(method="CG", options={'maxiter': max_minuit_iterations * 2, 'gtol': minuit_tolerance * 100})
            else:
                m.migrad()
        
        minuit_time = time.perf_counter() - minuit_start_time
        total_time = time.perf_counter() - total_start_time
        
        logger.info(f"iminuit phase completed in {minuit_time:.4f} seconds")
        logger.info(f"Total fitting time: {total_time:.4f} seconds")
        logger.info(f"Final loss: {m.fval:.6f}")
        logger.info(f"iminuit iterations: {m.nfcn}")
        
        # 检查改进效果
        improvement_ratio = helper.sgd_final_loss / m.fval if m.fval > 0 else 1.0
        logger.info(f"Loss improvement ratio: {improvement_ratio:.6f}")
        
        # 精度分析
        logger.info("Precision analysis:")
        logger.info(f"  SGD final loss: {sgd_y[-1]:.10f}")
        logger.info(f"  iminuit final loss: {m.fval:.10f}")
        logger.info(f"  Loss improvement: {sgd_y[-1] - m.fval:.2e}")
        
        # 获取最终参数
        final_params = {
            'N': m.values['N'],
            'mu': m.values['mu'], 
            'sigma': m.values['sigma'],
            'b2b': np.array([m.values[f'b2b_{i}'] for i in range(len(b2b_sigma))])
        }
        
        return {
            'sgd_results': (sgd_x, sgd_y, sgd_t, sgd_lr, poisson),
            'minuit_results': (m, helper.x_trace, helper.y_trace, helper.t_trace),
            'total_time': total_time,
            'sgd_time': sgd_time,
            'minuit_time': minuit_time,
            'final_loss': m.fval,
            'parameters': final_params,
            'minuit_object': m,
            'improvement_ratio': improvement_ratio,
            'minuit_iterations': m.nfcn,
            'precision_analysis': {
                'sgd_final_loss': sgd_y[-1],
                'minuit_final_loss': m.fval,
                'loss_improvement': sgd_y[-1] - m.fval,
                'loss_reconstruction_diff': loss_diff
            }
        }
        
    finally:
        # 恢复原始数据类型
        torch.set_default_dtype(original_dtype)


def compare_precision_methods(x, n_obs, b2b_sigma):
    """比较不同精度设置下的混合拟合效果"""
    logger.info("Comparing precision-aware hybrid fitting methods...")
    
    # 确保输入数据是double精度
    x = x.double()
    n_obs = n_obs.double()
    b2b_sigma = b2b_sigma.double()
    
    # 1. 原始混合方法（可能有精度问题）
    logger.info("Running original hybrid method...")
    from hybrid_fit import hybrid_fit
    original_results = hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=1000,
        sgd_lr=1e-3,
        sgd_tolerance=1e-6,
        minuit_strategy=2,
        use_scipy=False
    )
    
    # 2. 精度感知混合方法
    logger.info("Running precision-aware hybrid method...")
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
    
    # 3. 纯iminuit方法
    logger.info("Running pure iminuit method...")
    from minuit_helper import fit
    minuit_start = time.perf_counter()
    m, minuit_x, minuit_y, minuit_t = fit(x, n_obs, b2b_sigma, use_scipy=False)
    minuit_time = time.perf_counter() - minuit_start
    
    # 打印比较结果
    logger.info("="*70)
    logger.info("PRECISION-AWARE HYBRID METHOD COMPARISON")
    logger.info("="*70)
    logger.info(f"Pure iminuit:           {minuit_time:.4f}s, {m.nfcn:5d} iterations, loss: {m.fval:.6f}")
    logger.info(f"Original hybrid:        {original_results['total_time']:.4f}s, {original_results['minuit_object'].nfcn:5d} minuit iterations, loss: {original_results['final_loss']:.6f}")
    logger.info(f"Precision-aware hybrid: {precision_results['total_time']:.4f}s, {precision_results['minuit_iterations']:5d} minuit iterations, loss: {precision_results['final_loss']:.6f}")
    logger.info("="*70)
    
    # 计算改进效果
    original_improvement = (m.nfcn - original_results['minuit_object'].nfcn) / m.nfcn * 100
    precision_improvement = (m.nfcn - precision_results['minuit_iterations']) / m.nfcn * 100
    
    logger.info(f"Original hybrid reduction: {original_improvement:.1f}%")
    logger.info(f"Precision-aware hybrid reduction: {precision_improvement:.1f}%")
    
    # 精度分析
    logger.info("Precision analysis:")
    logger.info(f"  Original hybrid loss improvement: {original_results['sgd_results'][1][-1] - original_results['final_loss']:.2e}")
    logger.info(f"  Precision-aware hybrid loss improvement: {precision_results['precision_analysis']['loss_improvement']:.2e}")
    
    return {
        'original': original_results,
        'precision_aware': precision_results,
        'pure_minuit': {'time': minuit_time, 'iterations': m.nfcn, 'loss': m.fval}
    }
