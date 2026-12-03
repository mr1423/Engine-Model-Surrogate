"""Weighted, masked SVD basis for one target (PLAN section 7.1).

Input ``Z`` is the standardized residual (N, R) of **training rows only**.
Speeds are weighted by ``sqrt(w_r)``; masked points are filled by iterative
low-rank completion starting from zero (the standardized mean).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.surrogate import contracts as c


class CurveBasis:
    """``Z ~= coeffs @ decode_matrix`` with components orthonormal in weighted space."""

    def __init__(self, k: int = c.SVD_K, max_iter: int = 1000, tol: float = 1e-6, ridge: float = 1e-6) -> None:
        if k < 1 or max_iter < 1 or tol <= 0 or ridge <= 0:
            raise ValueError("k, max_iter, tol and ridge must be positive")
        self.k, self.max_iter, self.tol, self.ridge = int(k), int(max_iter), float(tol), float(ridge)
        self.components_: np.ndarray | None = None  # (K, R), weighted space
        self.sqrt_w_: np.ndarray | None = None      # (R,)
        self.energy_cum_: np.ndarray | None = None  # (K,)
        self.resid_var_: np.ndarray | None = None   # (R,) truncation variance, Z space
        self.n_iter_: int = 0
        self.converged_: bool = False

    def fit(self, Z: np.ndarray, mask: np.ndarray, w: np.ndarray) -> "CurveBasis":
        Z, mask = self._check(Z, mask)
        n, r = Z.shape
        w = np.asarray(w, dtype=np.float64)
        if w.shape != (r,) or not (np.isfinite(w).all() and (w > 0).all()):
            raise ValueError("w must be (R,), finite and > 0")
        k = min(self.k, n, r)
        if k < self.k:
            raise ValueError(f"need at least k={self.k} rows and speeds, got {(n, r)}")
        if not mask.any():
            raise ValueError("no observed points")
        sw = np.sqrt(w)
        A = np.where(mask, Z, 0.0) * sw
        self.converged_ = bool(mask.all())
        for it in range(1, self.max_iter + 1):
            _, _, vt = np.linalg.svd(A, full_matrices=False)
            self.n_iter_ = it
            if mask.all():
                break
            low = (A @ vt[:k].T) @ vt[:k]
            new = np.where(mask, A, low)
            delta = float(np.max(np.abs(new - A)))
            A = new
            if delta < self.tol:
                self.converged_ = True
                break
        _, s, vt = np.linalg.svd(A, full_matrices=False)
        vt = vt[:k]
        # Fix the sign so results do not depend on the LAPACK build.
        sign = np.sign(vt[np.arange(k), np.argmax(np.abs(vt), axis=1)])
        self.components_ = vt * sign[:, None]
        self.sqrt_w_ = sw
        total = float(np.sum(s**2))
        self.energy_cum_ = np.cumsum(s[:k] ** 2) / total if total > 0 else np.ones(k)
        resid = np.where(mask, Z - self.inverse(self.transform(Z, mask)), 0.0)
        count = mask.sum(axis=0)
        self.resid_var_ = np.where(count > 0, (resid**2).sum(axis=0) / np.maximum(count, 1), 0.0)
        return self

    @property
    def decode_matrix(self) -> np.ndarray:
        """(K, R) matrix D with ``Z = coeffs @ D``; use it for differentiable decoding."""
        self._require_fitted()
        return self.components_ / self.sqrt_w_[None, :]

    def transform(self, Z: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Coefficients (N, K) by ridge least squares on the observed points of each row."""
        self._require_fitted()
        Z, mask = self._check(Z, mask)
        V = self.components_
        A = np.where(mask, Z, 0.0) * self.sqrt_w_
        gram = np.einsum("kr,nr,jr->nkj", V, mask.astype(np.float64), V)
        gram += self.ridge * np.eye(V.shape[0])[None]
        return np.linalg.solve(gram, (A @ V.T)[:, :, None])[:, :, 0]

    def inverse(self, coeffs: np.ndarray) -> np.ndarray:
        """Standardized curves (N, R)."""
        return np.asarray(coeffs, dtype=np.float64) @ self.decode_matrix

    def inverse_var(self, coeff_var: np.ndarray, *, truncation: bool = True) -> np.ndarray:
        """Per-speed variance from independent coefficient variances, plus truncation variance."""
        var = np.asarray(coeff_var, dtype=np.float64) @ (self.decode_matrix**2)
        return var + self.resid_var_[None, :] if truncation else var

    def to_dict(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "k": self.k, "ridge": self.ridge, "components": self.components_.tolist(),
            "sqrt_w": self.sqrt_w_.tolist(), "energy_cum": self.energy_cum_.tolist(),
            "resid_var": self.resid_var_.tolist(), "n_iter": self.n_iter_, "converged": self.converged_,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurveBasis":
        obj = cls(k=int(data["k"]), ridge=float(data["ridge"]))
        obj.components_ = np.asarray(data["components"], dtype=np.float64)
        obj.sqrt_w_ = np.asarray(data["sqrt_w"], dtype=np.float64)
        obj.energy_cum_ = np.asarray(data["energy_cum"], dtype=np.float64)
        obj.resid_var_ = np.asarray(data["resid_var"], dtype=np.float64)
        obj.n_iter_, obj.converged_ = int(data["n_iter"]), bool(data["converged"])
        return obj

    def _require_fitted(self) -> None:
        if self.components_ is None:
            raise RuntimeError("CurveBasis is not fitted")

    @staticmethod
    def _check(Z: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z = np.asarray(Z, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool)
        if Z.ndim != 2 or mask.shape != Z.shape:
            raise ValueError("Z and mask must both be (N, R)")
        if not np.isfinite(Z[mask]).all():
            raise ValueError("Z non-finite where mask is True")
        return Z, mask
