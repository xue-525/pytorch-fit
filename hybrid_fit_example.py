"""
Example usage of hybrid fitting approach
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from data import generate_data
from hybrid_fit import hybrid_fit, compare_fitting_methods
from loguru import logger

# Set up
torch.set_default_dtype(torch.float64)

# Generate test data
x, n_obs, N_true, mu_true, sigma_true, b2b_true, b2b_sigma = generate_data()
logger.info(f"True parameters: N={N_true}, mu={mu_true}, sigma={sigma_true}")

# Example 1: Simple hybrid fitting
print("="*60)
print("EXAMPLE 1: Simple Hybrid Fitting")
print("="*60)

results = hybrid_fit(
    x, n_obs, b2b_sigma,
    sgd_iterations=50,      # SGD iterations
    sgd_lr=1e-4,           # SGD learning rate
    sgd_tolerance=1e-6,    # SGD convergence tolerance
    minuit_strategy=2,     # iminuit strategy (precise)
    use_scipy=False        # Use migrad instead of scipy
)

print(f"Total fitting time: {results['total_time']:.4f} seconds")
print(f"Final loss: {results['final_loss']:.6f}")
print(f"Final parameters:")
for key, value in results['parameters'].items():
    if key == 'b2b':
        print(f"  {key}: {value[:5]}... (showing first 5 values)")
    else:
        print(f"  {key}: {value:.6f}")

# Example 2: Compare all methods
print("\n" + "="*60)
print("EXAMPLE 2: Compare All Fitting Methods")
print("="*60)

comparison = compare_fitting_methods(
    x, n_obs, b2b_sigma,
    sgd_iterations=50,
    sgd_lr=1e-4,
    sgd_tolerance=1e-6
)

# Example 3: Plotting results
print("\n" + "="*60)
print("EXAMPLE 3: Plotting Results")
print("="*60)

# Extract results for plotting
sgd_x, sgd_y, sgd_t, sgd_lr, sgd_model = comparison['sgd']['results']
m, minuit_x, minuit_y, minuit_t = comparison['minuit']['results']
hybrid_results = comparison['hybrid']

# Create plots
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

# Plot 3: Learning rate schedule (SGD only)
ax3.plot(sgd_x, sgd_lr, label='SGD Learning Rate')
ax3.set_xlabel('Iterations')
ax3.set_ylabel('Learning Rate')
ax3.set_yscale('log')
ax3.legend()
ax3.set_title('SGD Learning Rate Schedule')

# Plot 4: Final parameter comparison
methods = ['Pure SGD', 'Pure iminuit', 'Hybrid']
times = [comparison['sgd']['time'], comparison['minuit']['time'], hybrid_results['total_time']]
losses = [comparison['sgd']['loss'], comparison['minuit']['loss'], hybrid_results['final_loss']]

x_pos = np.arange(len(methods))
ax4_twin = ax4.twinx()

bars1 = ax4.bar(x_pos - 0.2, times, 0.4, label='Time (s)', alpha=0.7)
bars2 = ax4_twin.bar(x_pos + 0.2, losses, 0.4, label='Final Loss', alpha=0.7, color='orange')

ax4.set_xlabel('Method')
ax4.set_ylabel('Time (s)', color='blue')
ax4_twin.set_ylabel('Final Loss', color='orange')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(methods)
ax4.set_title('Performance Comparison')

# Add value labels on bars
for i, (time_val, loss_val) in enumerate(zip(times, losses)):
    ax4.text(i - 0.2, time_val + max(times)*0.01, f'{time_val:.3f}s', 
             ha='center', va='bottom', fontsize=9)
    ax4_twin.text(i + 0.2, loss_val + max(losses)*0.01, f'{loss_val:.2e}', 
                  ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

# Example 4: Access iminuit results
print("\n" + "="*60)
print("EXAMPLE 4: Accessing iminuit Results")
print("="*60)

m = hybrid_results['minuit_object']
print(f"iminuit convergence: {m.valid}")
print(f"Function evaluations: {m.nfcn}")
print(f"Gradient evaluations: {m.ngrad}")
print(f"Final loss: {m.fval}")
print(f"Parameter uncertainties:")
for name in m.parameters:
    print(f"  {name}: {m.values[name]:.6f} ± {m.errors[name]:.6f}")

# Example 5: Custom SGD parameters
print("\n" + "="*60)
print("EXAMPLE 5: Custom SGD Parameters")
print("="*60)

# Try with different SGD settings
results_fast = hybrid_fit(
    x, n_obs, b2b_sigma,
    sgd_iterations=20,      # Fewer iterations
    sgd_lr=5e-4,           # Higher learning rate
    sgd_tolerance=1e-5,    # Less strict tolerance
    minuit_strategy=1,     # Balanced iminuit strategy
    use_scipy=False
)

print(f"Fast hybrid fitting time: {results_fast['total_time']:.4f} seconds")
print(f"Fast hybrid final loss: {results_fast['final_loss']:.6f}")

# Try with scipy optimizer
results_scipy = hybrid_fit(
    x, n_obs, b2b_sigma,
    sgd_iterations=50,
    sgd_lr=1e-4,
    sgd_tolerance=1e-6,
    minuit_strategy=2,
    use_scipy=True  # Use scipy instead of migrad
)

print(f"Scipy hybrid fitting time: {results_scipy['total_time']:.4f} seconds")
print(f"Scipy hybrid final loss: {results_scipy['final_loss']:.6f}")
