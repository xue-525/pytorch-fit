"""
Simple test script for hybrid fitting
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from data import generate_data
from hybrid_fit import hybrid_fit
from loguru import logger

def plot_hybrid_fitting_results(results):
    """Plot loss vs time and loss vs iterations for hybrid fitting"""
    
    # Extract data
    sgd_x, sgd_y, sgd_t, sgd_lr, sgd_model = results['sgd_results']
    m, minuit_x, minuit_y, minuit_t = results['minuit_results']
    
    # Convert to numpy arrays
    sgd_x = np.array(sgd_x)
    sgd_y = np.array(sgd_y)
    sgd_t = np.array(sgd_t)
    minuit_x = np.array(minuit_x)
    minuit_y = np.array(minuit_y)
    minuit_t = np.array(minuit_t)
    
    # Adjust minuit iteration numbers to continue from SGD
    if len(minuit_x) > 0:
        minuit_x_adjusted = minuit_x + len(sgd_x)
        minuit_t_adjusted = minuit_t + sgd_t[-1]
    else:
        minuit_x_adjusted = np.array([])
        minuit_t_adjusted = np.array([])
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Loss vs Time
    ax1.plot(sgd_t, sgd_y, 'b-', linewidth=2, label='SGD', alpha=0.8)
    if len(minuit_t_adjusted) > 0:
        ax1.plot(minuit_t_adjusted, minuit_y, 'r-', linewidth=2, label='iminuit', alpha=0.8)
        # Connect SGD and iminuit
        ax1.plot([sgd_t[-1], minuit_t_adjusted[0]], [sgd_y[-1], minuit_y[0]], 'k--', alpha=0.5)
    
    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('Loss (χ²)')
    ax1.set_title('Loss vs Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Loss vs Iterations
    ax2.plot(sgd_x, sgd_y, 'b-', linewidth=2, label='SGD', alpha=0.8)
    if len(minuit_x_adjusted) > 0:
        ax2.plot(minuit_x_adjusted, minuit_y, 'r-', linewidth=2, label='iminuit', alpha=0.8)
        # Connect SGD and iminuit
        ax2.plot([sgd_x[-1], minuit_x_adjusted[0]], [sgd_y[-1], minuit_y[0]], 'k--', alpha=0.5)
    
    ax2.set_xlabel('Iterations')
    ax2.set_ylabel('Loss (χ²)')
    ax2.set_title('Loss vs Iterations')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    # Add vertical line to separate SGD and iminuit phases
    if len(minuit_x_adjusted) > 0:
        ax2.axvline(x=len(sgd_x), color='gray', linestyle=':', alpha=0.7, label='SGD → iminuit')
        ax2.legend()
    
    plt.tight_layout()
    plt.savefig('hybrid_fitting_convergence.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print chi2 value with 6 decimal places
    final_chi2 = results['final_loss']
    print(f"Final chi2 = {final_chi2:.6f}")

def test_hybrid_fit():
    """Test the hybrid fitting approach"""
    
    # Set up
    torch.set_default_dtype(torch.float64)
    
    # Generate test data
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins = 200)
    
    logger.info("Testing hybrid fitting approach...")
    logger.info(f"True parameters: N={N_true}, mu={mu_true}, sigma={sigma_true}")
    
    # Test hybrid fitting
    results = hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=30000,
        sgd_lr=1e-2,
        sgd_tolerance=1e-6,
        minuit_strategy=2,
        use_scipy=False
    )
    
    # Print results
    logger.info("="*50)
    logger.info("HYBRID FITTING RESULTS")
    logger.info("="*50)
    logger.info(f"Total time: {results['total_time']:.4f} seconds")
    logger.info(f"SGD time: {results['sgd_time']:.4f} seconds")
    logger.info(f"iminuit time: {results['minuit_time']:.4f} seconds")
    logger.info(f"Final loss: {results['final_loss']:.6f}")
    
    logger.info("Final parameters:")
    params = results['parameters']
    logger.info(f"  N: {params['N']:.2f} (true: {N_true})")
    logger.info(f"  mu: {params['mu']:.6f} (true: {mu_true})")
    logger.info(f"  sigma: {params['sigma']:.6f} (true: {sigma_true})")
    
    # Check parameter accuracy
    N_error = abs(params['N'] - N_true) / N_true * 100
    mu_error = abs(params['mu'] - mu_true) / abs(mu_true) * 100 if mu_true != 0 else abs(params['mu'] - mu_true)
    sigma_error = abs(params['sigma'] - sigma_true) / sigma_true * 100
    
    logger.info("Parameter errors:")
    logger.info(f"  N error: {N_error:.2f}%")
    logger.info(f"  mu error: {mu_error:.6f}")
    logger.info(f"  sigma error: {sigma_error:.2f}%")
    
    # Check iminuit convergence
    m = results['minuit_object']
    logger.info(f"iminuit converged: {m.valid}")
    logger.info(f"Function evaluations: {m.nfcn}")
    logger.info(f"Gradient evaluations: {m.ngrad}")
    
    # Plot results
    logger.info("Generating plots...")
    plot_hybrid_fitting_results(results)
    
    return results

if __name__ == "__main__":
    test_hybrid_fit()
