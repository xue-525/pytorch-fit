"""
Complete usage example for hybrid fitting approach
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from data import generate_data
from hybrid_fit import hybrid_fit, compare_fitting_methods

def main():
    """Main example demonstrating hybrid fitting"""
    
    print("="*80)
    print("HYBRID FITTING USAGE EXAMPLE")
    print("="*80)
    
    # Set up
    torch.set_default_dtype(torch.float64)
    
    # Generate test data
    print("1. Generating test data...")
    x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data(bins=200)
    print(f"   True parameters: N={N_true}, mu={mu_true:.6f}, sigma={sigma_true:.6f}")
    print(f"   Data shape: x={x.shape}, n_obs={n_obs.shape}")
    
    # Example 1: Basic hybrid fitting
    print("\n2. Basic hybrid fitting...")
    results = hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=50,
        sgd_lr=1e-4,
        sgd_tolerance=1e-6,
        minuit_strategy=2,
        use_scipy=False
    )
    
    print(f"   Total time: {results['total_time']:.4f} seconds")
    print(f"   Final loss: {results['final_loss']:.6f}")
    print(f"   Final N: {results['parameters']['N']:.2f}")
    print(f"   Final mu: {results['parameters']['mu']:.6f}")
    print(f"   Final sigma: {results['parameters']['sigma']:.6f}")
    
    # Example 2: Compare all methods
    print("\n3. Comparing all fitting methods...")
    comparison = compare_fitting_methods(
        x, n_obs, b2b_sigma,
        sgd_iterations=50,
        sgd_lr=1e-4,
        sgd_tolerance=1e-6
    )
    
    # Example 3: Different SGD parameters
    print("\n4. Testing different SGD parameters...")
    
    # Fast SGD
    results_fast = hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=20,
        sgd_lr=5e-4,
        sgd_tolerance=1e-5,
        minuit_strategy=1,
        use_scipy=False
    )
    print(f"   Fast SGD: {results_fast['total_time']:.4f}s, loss: {results_fast['final_loss']:.6f}")
    
    # Precise SGD
    results_precise = hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=100,
        sgd_lr=1e-5,
        sgd_tolerance=1e-8,
        minuit_strategy=2,
        use_scipy=False
    )
    print(f"   Precise SGD: {results_precise['total_time']:.4f}s, loss: {results_precise['final_loss']:.6f}")
    
    # Example 4: Using scipy optimizer
    print("\n5. Testing with scipy optimizer...")
    results_scipy = hybrid_fit(
        x, n_obs, b2b_sigma,
        sgd_iterations=50,
        sgd_lr=1e-4,
        sgd_tolerance=1e-6,
        minuit_strategy=2,
        use_scipy=True
    )
    print(f"   Scipy optimizer: {results_scipy['total_time']:.4f}s, loss: {results_scipy['final_loss']:.6f}")
    
    # Example 5: Accessing detailed results
    print("\n6. Accessing detailed results...")
    m = results['minuit_object']
    print(f"   iminuit converged: {m.valid}")
    print(f"   Function evaluations: {m.nfcn}")
    print(f"   Gradient evaluations: {m.ngrad}")
    print(f"   Parameter uncertainties:")
    for name in ['N', 'mu', 'sigma']:
        print(f"     {name}: {m.values[name]:.6f} ± {m.errors[name]:.6f}")
    
    # Example 6: Plotting results
    print("\n7. Creating plots...")
    try:
        create_plots(comparison, results)
        print("   Plots created successfully!")
    except Exception as e:
        print(f"   Plot creation failed: {e}")
    
    print("\n" + "="*80)
    print("EXAMPLE COMPLETED SUCCESSFULLY!")
    print("="*80)

def create_plots(comparison, results):
    """Create comparison plots"""
    
    # Extract data
    sgd_x, sgd_y, sgd_t, sgd_lr, sgd_model = comparison['sgd']['results']
    m, minuit_x, minuit_y, minuit_t = comparison['minuit']['results']
    hybrid_results = results
    
    # Create figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Loss vs iterations
    ax1.plot(sgd_x, sgd_y, label='Pure SGD', alpha=0.7)
    ax1.plot(minuit_x, minuit_y, label='Pure iminuit', alpha=0.7)
    ax1.plot(hybrid_results['sgd_results'][0], hybrid_results['sgd_results'][1], 
             label='Hybrid SGD phase', alpha=0.7)
    ax1.plot(hybrid_results['minuit_results'][0], hybrid_results['minuit_results'][1], 
             label='Hybrid iminuit phase', alpha=0.7)
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Loss')
    ax1.set_yscale('log')
    ax1.legend()
    ax1.set_title('Loss vs Iterations')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Loss vs time
    ax2.plot(sgd_t, sgd_y, label='Pure SGD', alpha=0.7)
    ax2.plot(minuit_t, minuit_y, label='Pure iminuit', alpha=0.7)
    ax2.plot(hybrid_results['sgd_results'][2], hybrid_results['sgd_results'][1], 
             label='Hybrid SGD phase', alpha=0.7)
    ax2.plot(hybrid_results['minuit_results'][3], hybrid_results['minuit_results'][1], 
             label='Hybrid iminuit phase', alpha=0.7)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Loss')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.set_title('Loss vs Time')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Learning rate schedule
    ax3.plot(sgd_x, sgd_lr, label='SGD Learning Rate', color='blue')
    ax3.set_xlabel('Iterations')
    ax3.set_ylabel('Learning Rate')
    ax3.set_yscale('log')
    ax3.legend()
    ax3.set_title('SGD Learning Rate Schedule')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Performance comparison
    methods = ['Pure SGD', 'Pure iminuit', 'Hybrid']
    times = [comparison['sgd']['time'], comparison['minuit']['time'], hybrid_results['total_time']]
    losses = [comparison['sgd']['loss'], comparison['minuit']['loss'], hybrid_results['final_loss']]
    
    x_pos = np.arange(len(methods))
    ax4_twin = ax4.twinx()
    
    bars1 = ax4.bar(x_pos - 0.2, times, 0.4, label='Time (s)', alpha=0.7, color='blue')
    bars2 = ax4_twin.bar(x_pos + 0.2, losses, 0.4, label='Final Loss', alpha=0.7, color='orange')
    
    ax4.set_xlabel('Method')
    ax4.set_ylabel('Time (s)', color='blue')
    ax4_twin.set_ylabel('Final Loss', color='orange')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(methods)
    ax4.set_title('Performance Comparison')
    
    # Add value labels
    for i, (time_val, loss_val) in enumerate(zip(times, losses)):
        ax4.text(i - 0.2, time_val + max(times)*0.01, f'{time_val:.3f}s', 
                 ha='center', va='bottom', fontsize=9)
        ax4_twin.text(i + 0.2, loss_val + max(losses)*0.01, f'{loss_val:.2e}', 
                      ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('hybrid_fit_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main()
