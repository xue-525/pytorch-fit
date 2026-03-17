import time
import torch
from model import Loss
from loguru import logger
from edm_convergence import ConvergenceChecker


def compute_hessian(loss_fn):
    """
    Compute the Hessian matrix of the loss function via autograd.

    Parameters
    ----------
    loss_fn : nn.Module
        Loss function object with parameters().

    Returns
    -------
    torch.Tensor
        Hessian matrix of shape (n_params, n_params).
    """
    params = list(loss_fn.parameters())
    n_params = sum(p.numel() for p in params)

    loss = loss_fn()

    first_grads = torch.autograd.grad(
        outputs=loss, inputs=params, create_graph=True, retain_graph=True
    )
    if hasattr(loss_fn, "autograd_grad_calls"):
        loss_fn.autograd_grad_calls += 1

    first_grad_flat = torch.cat([g.flatten() for g in first_grads])

    hessian = torch.zeros(
        n_params, n_params, device=first_grad_flat.device, dtype=first_grad_flat.dtype
    )

    for i in range(n_params):
        second_grads = torch.autograd.grad(
            outputs=first_grad_flat[i],
            inputs=params,
            retain_graph=True,
            allow_unused=True,
        )
        if hasattr(loss_fn, "autograd_grad_calls"):
            loss_fn.autograd_grad_calls += 1

        start_idx = 0
        for param, second_grad in zip(params, second_grads):
            if second_grad is not None:
                param_size = param.numel()
                hessian[i, start_idx : start_idx + param_size] = second_grad.flatten()
                start_idx += param_size

    return hessian


def compute_param_errors(loss_fn):
    """
    Compute parameter errors using the Hessian matrix at the minimum.

    For a chi-square loss: cov = 2 * H^{-1}, then transform to physical
    parameter space using the Jacobian of the scaling transformation.

    Parameters
    ----------
    loss_fn : Loss
        The loss function object after fitting (at minimum).

    Returns
    -------
    dict
        Parameter errors: {'N': sigma_N, 'mu': sigma_mu, 'sigma': sigma_sigma}
    torch.Tensor
        Full covariance matrix in physical parameter space.
    """
    hessian = compute_hessian(loss_fn)

    # Symmetrize and regularize
    H = 0.5 * (hessian + hessian.T)
    eps = 1e-8
    H_reg = H + eps * torch.eye(H.shape[0], device=H.device, dtype=H.dtype)

    try:
        L = torch.linalg.cholesky(H_reg)
        inv_H = torch.cholesky_inverse(L)
    except Exception:
        inv_H = torch.linalg.inv(H_reg)

    # cov = 2 * H^{-1} for chi-square loss
    cov_int = 2.0 * inv_H

    # Build Jacobian scaling: physical = internal * scale
    gaus = loss_fn.gaus
    scales = torch.cat([
        torch.tensor([gaus.N_scale, gaus.mu_scale, gaus.sigma_scale]),
        gaus.b2b_scale,
    ])
    J = torch.diag(scales)

    # Transform to physical parameter space
    cov_phys = J @ cov_int @ J.T

    # Extract errors (sqrt of diagonal)
    errors = torch.sqrt(torch.diag(cov_phys)).detach()

    return {
        'N': errors[0].item(),
        'mu': errors[1].item(),
        'sigma': errors[2].item(),
    }, cov_phys.detach()


def fit(
    x,
    n_obs,
    b2b_sigma,
    n_iter=100,
    lr=1.0,
    edm_threshold=1e-4,
    edm_method="approximate",
    line_search_fn="strong_wolfe",
    stop_criterion="edm",
    loss_tolerance=1e-9,
):
    """
    Fit using L-BFGS with configurable convergence criterion.

    Parameters
    ----------
    x : torch.Tensor
        Bin centers.
    n_obs : torch.Tensor
        Observed counts.
    b2b_sigma : torch.Tensor
        Bin-by-bin systematic error sigma.
    n_iter : int
        Maximum number of outer iterations.
    lr : float
        Learning rate for L-BFGS.
    edm_threshold : float
        EDM convergence threshold.
    edm_method : str
        EDM method: "approximate" (0.5*||g||^2) or "exact" (0.5*g^T*H^{-1}*g).
    line_search_fn : str or None
        Line search function: "strong_wolfe" or None.
    stop_criterion : str
        Convergence criterion:
        - "edm": stop when EDM < edm_threshold (default)
        - "loss_change": stop when |loss_change| < loss_tolerance
        - "both": stop when either condition is met
    loss_tolerance : float
        Loss change tolerance, used when stop_criterion is "loss_change" or "both".

    Returns
    -------
    tuple
        (iterations, losses, times, learning_rates, loss_object, edm_values)
    """
    poisson = Loss(x, n_obs, b2b_sigma)

    optimizer = torch.optim.LBFGS(
        poisson.parameters(),
        lr=lr,
        max_iter=20,
        max_eval=25,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        history_size=100,
        line_search_fn=line_search_fn,
    )

    checker = ConvergenceChecker(threshold=edm_threshold)
    use_edm = stop_criterion in ("edm", "both")
    use_loss_change = stop_criterion in ("loss_change", "both")

    iter_list = []
    loss_list = []
    time_list = []
    lr_list = []
    edm_list = []
    prev_loss = None

    t0 = time.time()

    def closure():
        optimizer.zero_grad()
        loss = poisson()
        loss.backward()
        if hasattr(poisson, "backward_calls"):
            poisson.backward_calls += 1
        return loss

    for i in range(n_iter):
        optimizer.step(closure)

        with torch.no_grad():
            current_loss = poisson().item()

        # Check loss change convergence
        if use_loss_change and prev_loss is not None:
            loss_change = abs(current_loss - prev_loss)
            if loss_change < loss_tolerance:
                logger.info(
                    f"Loss change converged at iter {i}: "
                    f"|Δloss|={loss_change:.2e} < {loss_tolerance:.2e}"
                )
                iter_list.append(i)
                time_list.append(time.time() - t0)
                loss_list.append(current_loss)
                lr_list.append(optimizer.param_groups[0]["lr"])
                edm_list.append(None)
                break
        prev_loss = current_loss

        # Compute EDM and check convergence
        current_edm = None
        if use_edm and i > 0:
            optimizer.zero_grad()
            loss_for_edm = poisson()
            loss_for_edm.backward()

            gradients = []
            for p in poisson.parameters():
                if p.grad is not None:
                    gradients.append(p.grad.data.flatten())

            if gradients:
                gradient_vector = torch.cat(gradients)

                if edm_method == "exact":
                    try:
                        hessian = compute_hessian(poisson)
                        current_edm = checker.compute_edm_exact(
                            gradient_vector, hessian=hessian
                        )
                    except Exception as e:
                        logger.warning(f"Exact EDM failed, fallback to approximate: {e}")
                        current_edm = checker.compute_edm_approximate(gradient_vector)
                else:
                    current_edm = checker.compute_edm_approximate(gradient_vector)

                converged, status = checker.check_convergence(current_edm)

                if i % 5 == 0 or converged:
                    logger.info(
                        f"Iter {i}: Loss={current_loss:.6f}, "
                        f"EDM={current_edm:.6e}, {status}"
                    )

                if converged:
                    iter_list.append(i)
                    time_list.append(time.time() - t0)
                    loss_list.append(current_loss)
                    lr_list.append(optimizer.param_groups[0]["lr"])
                    edm_list.append(current_edm)
                    break

        iter_list.append(i)
        time_list.append(time.time() - t0)
        loss_list.append(current_loss)
        lr_list.append(optimizer.param_groups[0]["lr"])
        edm_list.append(current_edm)

    logger.info(
        f"Iterations: {len(iter_list)}, "
        f"Forward calls: {poisson.forward_calls}, "
        f"Backward calls: {poisson.backward_calls}, "
        f"autograd.grad calls: {poisson.autograd_grad_calls}"
    )

    return iter_list, loss_list, time_list, lr_list, poisson, edm_list
