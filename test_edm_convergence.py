"""
Test and compare EDM convergence methods: approximate vs exact.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from data import generate_data
from torch_helper import fit, compute_param_errors
from loguru import logger
import time


def compare_edm_methods():
    """Compare approximate and exact EDM calculation methods."""

    torch.set_default_dtype(torch.float64)

    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200, seed=1)

    logger.info("=" * 60)
    logger.info("Comparing EDM Calculation Methods")
    logger.info("=" * 60)
    logger.info(f"True parameters: N={N_true}, mu={mu_true}, sigma={sigma_true}")

    # Method 1: Approximate EDM
    logger.info("\nMethod 1: Approximate EDM (0.5 * ||g||^2)")
    start_time = time.time()
    x1, y1, t1, lr1, model1, edm1 = fit(
        x, n_obs, b2b_sigma,
        n_iter=100000,
        lr=1e-2,
        line_search_fn='strong_wolfe',
        edm_threshold=1e-9,
        edm_method='approximate',
    )
    time1 = time.time() - start_time

    with torch.no_grad():
        N1 = model1.gaus.N.item() * model1.gaus.N_scale
        mu1 = model1.gaus.mu.item() * model1.gaus.mu_scale
        sigma1 = model1.gaus.sigma.item() * model1.gaus.sigma_scale

    logger.info(f"Iterations: {len(x1)}")
    logger.info(f"Time: {time1:.4f} seconds")
    logger.info(f"Final loss: {y1[-1]:.6f}")
    logger.info(f"Fitted parameters: N={N1:.2f}, mu={mu1:.6f}, sigma={sigma1:.6f}")

    # Method 2: Exact EDM
    logger.info("\nMethod 2: Exact EDM (0.5 * g^T * H^{-1} * g)")
    start_time = time.time()
    x2, y2, t2, lr2, model2, edm2 = fit(
        x, n_obs, b2b_sigma,
        n_iter=100,
        lr=1e-2,
        line_search_fn='strong_wolfe',
        edm_threshold=1e-9,
        edm_method='exact',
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

    # Compute parameter errors from Hessian
    logger.info("\nComputing parameter errors from Hessian...")
    errors1, cov1 = compute_param_errors(model1)
    errors2, cov2 = compute_param_errors(model2)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Summary")
    logger.info("=" * 60)

    for method_name, N_fit, mu_fit, sigma_fit, errs, iters, t, loss_vals in [
        ("Approximate", N1, mu1, sigma1, errors1, x1, time1, y1),
        ("Exact", N2, mu2, sigma2, errors2, x2, time2, y2),
    ]:
        logger.info(f"\nMethod: {method_name} EDM ({len(iters)} iter, {t:.2f}s, loss {loss_vals[-1]:.4f})")
        logger.info(f"  Best-fit: N={N_fit:.2f} ± {errs['N']:.2f}, "
                     f"mu={mu_fit:.6f} ± {errs['mu']:.6f}, "
                     f"sigma={sigma_fit:.6f} ± {errs['sigma']:.6f}")
        pull_N = (N_fit - N_true) / errs['N']
        pull_mu = (mu_fit - mu_true) / errs['mu']
        pull_sigma = (sigma_fit - sigma_true) / errs['sigma']
        logger.info(f"  Pull (bestfit-true)/error: N={pull_N:.2f}σ, mu={pull_mu:.2f}σ, sigma={pull_sigma:.2f}σ")

    # Plots
    plot_loss_vs_iterations(x1, y1, x2, y2)
    plot_loss_vs_time(t1, y1, t2, y2)
    plot_edm_vs_iterations(x1, y1, edm1, x2, y2, edm2)

    return {
        'approximate': (x1, y1, t1, lr1, model1, time1, edm1),
        'exact': (x2, y2, t2, lr2, model2, time2, edm2),
    }


def plot_loss_vs_iterations(x1, y1, x2, y2):
    """Plot loss vs iteration number."""
    plt.figure(figsize=(10, 6))
    plt.plot(x1, y1, 'b-', label='Approximate EDM', alpha=0.8, linewidth=2)
    plt.plot(x2, y2, 'r-', label='Exact EDM', alpha=0.8, linewidth=2)
    plt.xlabel('Iteration Number')
    plt.ylabel('Loss Function')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Loss Function Convergence')
    plt.tight_layout()
    plt.savefig('loss_vs_iterations.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_loss_vs_time(t1, y1, t2, y2):
    """Plot loss vs computation time."""
    plt.figure(figsize=(10, 6))
    plt.plot(t1, y1, 'b-', label='Approximate EDM', alpha=0.8, linewidth=2)
    plt.plot(t2, y2, 'r-', label='Exact EDM', alpha=0.8, linewidth=2)
    plt.xlabel('Time (seconds)')
    plt.ylabel('Loss Function')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.title('Loss Function vs Computation Time')
    plt.tight_layout()
    plt.savefig('loss_vs_time.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_edm_vs_iterations(x1, y1, edm1, x2, y2, edm2):
    """Plot EDM and loss vs iteration number."""
    plt.figure(figsize=(12, 8))

    def filter_edm(x_data, edm_data):
        valid = [(x, e) for x, e in zip(x_data, edm_data) if e is not None]
        if not valid:
            return [], []
        return [v[0] for v in valid], [v[1] for v in valid]

    x1_v, edm1_v = filter_edm(x1, edm1)
    x2_v, edm2_v = filter_edm(x2, edm2)

    if x1_v:
        plt.plot(x1_v, edm1_v, 'b-', label='Approximate EDM', alpha=0.9, linewidth=3)
    if x2_v:
        plt.plot(x2_v, edm2_v, 'r-', label='Exact EDM', alpha=0.9, linewidth=3)

    plt.plot(x1, y1, 'b--', label='Approximate Loss', alpha=0.6, linewidth=2)
    plt.plot(x2, y2, 'r--', label='Exact Loss', alpha=0.6, linewidth=2)

    plt.axhline(y=1e-9, color='black', linestyle='--', alpha=0.5, label='EDM Threshold (1e-9)')

    plt.xlabel('Iteration Number')
    plt.ylabel('Value (Log Scale)')
    plt.yscale('log')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.title('EDM and Loss Convergence')
    plt.tight_layout()
    plt.savefig('edm_vs_iterations.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Print EDM statistics
    print("\nEDM Statistics:")
    print("=" * 50)
    for method, edm_data in [("Approximate", edm1_v), ("Exact", edm2_v)]:
        if edm_data:
            print(f"{method:12s}: Initial={edm_data[0]:.2e}, Final={edm_data[-1]:.2e}, "
                  f"Min={min(edm_data):.2e}")
        else:
            print(f"{method:12s}: No EDM data")


if __name__ == "__main__":
    results = compare_edm_methods()
