"""
EDM (Estimated Distance to Minimum) convergence checker.
Provides exact and approximate EDM computation for L-BFGS fitting.
"""

import torch
from typing import Tuple, Optional


class _DiagHessianTracker:
    """Tracks diagonal Hessian approximation via Adam-style second moment."""

    def __init__(self, size: int, beta2: float = 0.999, eps: float = 1e-8):
        self.v = torch.zeros(size, dtype=torch.float64)
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

    def update_and_compute(self, grad: torch.Tensor) -> float:
        g = grad.flatten()
        if g.shape[0] != self.v.shape[0]:
            self.v = torch.zeros_like(g, dtype=torch.float64)
        self.t += 1
        self.v = self.beta2 * self.v + (1 - self.beta2) * (g ** 2)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return 0.5 * torch.sum(g ** 2 / (v_hat + self.eps)).item()


class ConvergenceChecker:
    """
    EDM-based convergence checker, consistent with iMinuit's definition.

    EDM = 0.5 * g^T * H^{-1} * g

    Convergence criterion: EDM < threshold
    """

    def __init__(self, threshold: float = 1e-4):
        self.threshold = threshold
        self.history: list[float] = []
        self._diag_tracker: Optional[_DiagHessianTracker] = None

    def compute_edm_exact(
        self,
        gradient: torch.Tensor,
        hessian: Optional[torch.Tensor] = None,
        inv_hessian: Optional[torch.Tensor] = None,
    ) -> float:
        """
        Exact EDM: 0.5 * g^T * H^{-1} * g

        Parameters
        ----------
        gradient : torch.Tensor
            Gradient vector.
        hessian : torch.Tensor, optional
            Hessian matrix. Used if inv_hessian is not provided.
        inv_hessian : torch.Tensor, optional
            Inverse Hessian matrix. Takes priority over hessian.

        Returns
        -------
        float
            EDM value.
        """
        g = gradient.flatten()

        if inv_hessian is not None:
            inv_H = inv_hessian
        elif hessian is not None:
            H = 0.5 * (hessian + hessian.T)
            eps = 1e-8
            H_reg = H + eps * torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
            try:
                L = torch.linalg.cholesky(H_reg)
                inv_H = torch.cholesky_inverse(L)
            except Exception:
                inv_H = torch.linalg.inv(H_reg)
        else:
            raise ValueError("Must provide hessian or inv_hessian")

        return 0.5 * torch.dot(g, torch.matmul(inv_H, g)).item()

    def compute_edm_approximate(
        self, gradient: torch.Tensor, use_diag: bool = False
    ) -> float:
        """
        Approximate EDM computation.

        Parameters
        ----------
        gradient : torch.Tensor
            Gradient vector.
        use_diag : bool
            If False (default): 0.5 * ||g||^2 (gradient norm, assumes H=I).
            If True: 0.5 * sum(g_i^2 / v_hat_i), where v_hat_i is an
            Adam-style running estimate of H_ii. More accurate after
            many iterations but requires warmup.

        Returns
        -------
        float
            Approximate EDM value.
        """
        g = gradient.flatten()
        if not use_diag:
            return 0.5 * torch.sum(g ** 2).item()

        if self._diag_tracker is None:
            self._diag_tracker = _DiagHessianTracker(g.shape[0])
        return self._diag_tracker.update_and_compute(g)

    def check_convergence(self, edm: float) -> Tuple[bool, str]:
        """
        Check if EDM satisfies convergence criterion.

        Returns
        -------
        Tuple[bool, str]
            (converged, status message)
        """
        self.history.append(edm)
        if edm < self.threshold:
            return True, f"Converged (EDM={edm:.2e} < {self.threshold:.2e})"
        return False, f"Not converged (EDM={edm:.2e} > {self.threshold:.2e})"
