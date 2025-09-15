import time
import numpy as np
import torch
from iminuit import Minuit
from model import Loss
from loguru import logger


class HybridHelper:
    """Helper class for iminuit that uses the SGD-optimized model as starting point"""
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

    def __call__(self, args):
        N, mu, sigma, *b2b = args
        b2b = torch.tensor(b2b)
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
        b2b = torch.tensor(b2b)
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


def hybrid_fit(x, n_obs, b2b_sigma, 
               sgd_iterations=100, 
               sgd_lr=1e-4, 
               sgd_tolerance=1e-7,
               minuit_strategy=2,
               use_scipy=False):
    """
    Hybrid fitting approach: SGD first, then iminuit for precision
    
    Parameters:
    -----------
    x : torch.Tensor
        Input data
    n_obs : torch.Tensor
        Observed data
    b2b_sigma : torch.Tensor
        Background-to-background sigma values
    sgd_iterations : int
        Maximum number of SGD iterations
    sgd_lr : float
        Learning rate for SGD
    sgd_tolerance : float
        Convergence tolerance for SGD (stop if loss change < tolerance)
    minuit_strategy : int
        iminuit strategy (0=fast, 1=balanced, 2=precise)
    use_scipy : bool
        Whether to use scipy optimizer in iminuit
    
    Returns:
    --------
    dict with keys:
        - 'sgd_results': (x, y, t, lr, model) from SGD phase
        - 'minuit_results': (m, x, y, t) from iminuit phase
        - 'total_time': total fitting time
        - 'final_loss': final loss value
        - 'parameters': final parameter values
    """
    
    total_start_time = time.perf_counter()
    
    # Phase 1: SGD fitting for fast convergence
    logger.info("Starting SGD phase...")
    sgd_start_time = time.perf_counter()
    
    poisson = Loss(x, n_obs, b2b_sigma)
    optimizer = torch.optim.SGD(poisson.parameters(), lr=sgd_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, threshold=1e-8, threshold_mode="rel", patience=10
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
        
        # Check convergence
        if len(sgd_y) >= 2 and np.abs(sgd_y[-1] - sgd_y[-2]) < sgd_tolerance:
            logger.info(f"SGD converged after {i+1} iterations")
            break
    
    sgd_time = time.perf_counter() - sgd_start_time
    logger.info(f"SGD phase completed in {sgd_time:.4f} seconds, final loss: {sgd_y[-1]:.6f}")
    
    # Extract parameters from SGD model
    with torch.no_grad():
        N_sgd = poisson.gaus.N.item() * poisson.gaus.N_scale
        mu_sgd = poisson.gaus.mu.item() * poisson.gaus.mu_scale
        sigma_sgd = poisson.gaus.sigma.item() * poisson.gaus.sigma_scale
        b2b_sgd = (poisson.gaus.alpha * poisson.gaus.b2b_scale).cpu().numpy()
    
    logger.info(f"SGD parameters: N={N_sgd:.2f}, mu={mu_sgd:.6f}, sigma={sigma_sgd:.6f}")
    
    # Phase 2: iminuit fitting for precision
    logger.info("Starting iminuit phase...")
    minuit_start_time = time.perf_counter()
    
    # Create initial guess from SGD results
    initial_guess = (N_sgd, mu_sgd, sigma_sgd, *b2b_sgd)
    names = ["N", "mu", "sigma"] + [f"b2b_{i}" for i in range(len(b2b_sigma))]
    
    # Create helper with SGD model reference
    helper = HybridHelper(x, n_obs, b2b_sigma, poisson)
    m = Minuit(helper, initial_guess, grad=True, name=names)
    m.strategy = minuit_strategy
    
    # Run iminuit optimization
    if use_scipy:
        m.scipy(method="CG")
    else:
        m.migrad()
    
    minuit_time = time.perf_counter() - minuit_start_time
    total_time = time.perf_counter() - total_start_time
    
    logger.info(f"iminuit phase completed in {minuit_time:.4f} seconds")
    logger.info(f"Total fitting time: {total_time:.4f} seconds")
    logger.info(f"Final loss: {m.fval:.6f}")
    
    # Get final parameters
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
        'minuit_object': m
    }


def compare_fitting_methods(x, n_obs, b2b_sigma, 
                          sgd_iterations=100, 
                          sgd_lr=1e-4,
                          sgd_tolerance=1e-7):
    """
    Compare pure SGD, pure iminuit, and hybrid approach
    """
    logger.info("Comparing fitting methods...")
    
    # Pure SGD
    logger.info("Running pure SGD...")
    sgd_start = time.perf_counter()
    from torch_helper import fit as sgd_fit
    sgd_x, sgd_y, sgd_t, sgd_lr, sgd_model = sgd_fit(x, n_obs, b2b_sigma, sgd_iterations, sgd_lr)
    sgd_time = time.perf_counter() - sgd_start
    sgd_final_loss = sgd_y[-1]
    
    # Pure iminuit
    logger.info("Running pure iminuit...")
    minuit_start = time.perf_counter()
    from minuit_helper import fit as minuit_fit
    m, minuit_x, minuit_y, minuit_t = minuit_fit(x, n_obs, b2b_sigma, use_scipy=False)
    minuit_time = time.perf_counter() - minuit_start
    minuit_final_loss = m.fval
    
    # Hybrid approach
    logger.info("Running hybrid approach...")
    hybrid_results = hybrid_fit(x, n_obs, b2b_sigma, 
                               sgd_iterations=sgd_iterations, 
                               sgd_lr=sgd_lr, 
                               sgd_tolerance=sgd_tolerance)
    
    # Print comparison
    logger.info("="*50)
    logger.info("FITTING METHOD COMPARISON")
    logger.info("="*50)
    logger.info(f"Pure SGD:     {sgd_time:.4f}s, final loss: {sgd_final_loss:.6f}")
    logger.info(f"Pure iminuit: {minuit_time:.4f}s, final loss: {minuit_final_loss:.6f}")
    logger.info(f"Hybrid:       {hybrid_results['total_time']:.4f}s, final loss: {hybrid_results['final_loss']:.6f}")
    logger.info(f"  - SGD phase: {hybrid_results['sgd_time']:.4f}s")
    logger.info(f"  - iminuit phase: {hybrid_results['minuit_time']:.4f}s")
    logger.info("="*50)
    
    return {
        'sgd': {'time': sgd_time, 'loss': sgd_final_loss, 'results': (sgd_x, sgd_y, sgd_t, sgd_lr, sgd_model)},
        'minuit': {'time': minuit_time, 'loss': minuit_final_loss, 'results': (m, minuit_x, minuit_y, minuit_t)},
        'hybrid': hybrid_results
    }
