# L-BFGS Fitter Development Specification

## 1. Design Principles

This project MUST strictly follow the following software engineering principles:

### KISS (Keep It Simple, Stupid)

* Keep all implementations as simple and minimal as possible
* Avoid unnecessary abstraction layers
* Prefer clarity over cleverness
* Each function should have a clear and single purpose

### YAGNI (You Aren't Gonna Need It)

* Do NOT implement features that are not immediately required
* Avoid speculative generalization
* Only implement what is needed for:

  * L-BFGS fitting
  * EDM-based convergence check
  * Comparison with Minuit

### SOLID Principles

#### S — Single Responsibility Principle

* Each class/module should have only ONE responsibility
* Example:

  * `Model`: compute prediction
  * `Loss`: compute χ²
  * `Optimizer`: update parameters
  * `ConvergenceChecker`: compute EDM

#### O — Open/Closed Principle

* Code should be open for extension, but closed for modification
* Use interfaces/abstractions where appropriate (but do not over-engineer)

#### L — Liskov Substitution Principle

* Any optimizer (SGD, L-BFGS, Minuit-wrapper) should be interchangeable

#### I — Interface Segregation Principle

* Avoid large, monolithic interfaces
* Keep APIs minimal and task-specific

#### D — Dependency Inversion Principle

* High-level modules should not depend on low-level details
* Use dependency injection where helpful

---

## 2. Goal of This Project

Develop a fast and stable fitter using:

* L-BFGS optimization (PyTorch-based)
* EDM (Estimated Distance to Minimum) as stopping criterion
* Performance comparable or better than Minuit
* Numerical results consistent with Minuit

---

## 3. Core Requirements

### 3.1 Optimization

* Use PyTorch `torch.optim.LBFGS`
* Enable autograd for gradient computation
* Support closure-based evaluation

---

### 3.2 EDM Definition (Critical)

We define EDM consistent with Minuit:

[
\mathrm{EDM} = \frac{1}{2} \nabla f^T H^{-1} \nabla f
]

Where:

* (f = \chi^2)
* (\nabla f): gradient
* (H^{-1}): inverse Hessian approximation

---

### 3.3 Practical EDM Approximation

Since exact Hessian is unavailable:

* Use L-BFGS internal approximation of inverse Hessian
* Or approximate:

[
\mathrm{EDM} \approx \frac{1}{2} |\nabla f|^2
]

(Provide both options; default = gradient norm approximation)

---

### 3.4 Convergence Criterion

Stop optimization when:

```
EDM < EDM_threshold
```

Recommended default:

```
EDM_threshold = 1e-4 ~ 1e-6
```

Must be configurable.

---

## 4. Architecture

### 4.1 Modules

#### Model

* Input: parameters
* Output: predicted spectrum

#### Loss

* Compute χ²
* Must be differentiable

#### OptimizerWrapper

* Wrap PyTorch L-BFGS
* Handle closure logic

#### ConvergenceChecker

* Compute EDM
* Decide stop condition

#### Fitter (Core Controller)

* Orchestrates:

  * forward
  * backward
  * optimization step
  * convergence check

---

## 5. Execution Flow

```
Initialize parameters

while not converged:
    compute loss
    compute gradient (autograd)
    optimizer.step(closure)
    compute EDM
    check convergence
```

---

## 6. Performance Constraints

* Minimize:

  * unnecessary tensor copies
  * CPU-GPU transfer
* Reuse computation graph when possible
* Avoid Python loops in core math

---

## 7. Validation

### Must verify:

1. χ² minimum matches Minuit
2. Parameter values consistent with Minuit
3. EDM behavior similar to Minuit
4. Runtime is improved

---

## 8. Explicit Non-Goals (Important for YAGNI)

Do NOT implement:

* GUI
* Distributed training
* Arbitrary plugin systems
* Complex configuration frameworks
* Automatic differentiation replacement

---

## 9. Deliverables

* Clean, minimal codebase
* Reproducible fitting script
* Benchmark vs Minuit
* EDM convergence plot

---

## 10. Notes for Claude

* Prefer readability over micro-optimization
* Keep functions short (< 50 lines)
* Use type hints where helpful
* Add minimal but clear comments
* Avoid overengineering abstractions

---

## 11. Expected Outcome

A fast, stable, and physically reliable fitter that:

* Matches Minuit accuracy
* Uses EDM for convergence
* Achieves better performance via L-BFGS
