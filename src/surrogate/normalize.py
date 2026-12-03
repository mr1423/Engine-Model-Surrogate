"""Input and target normalization for the engine surrogate (PLAN.md §4.1, §10).

- ``InputScaler``: Fixed min-max scaling to ``[0, 1]`` using ``contracts.INPUT_BOUNDS``
  (including fuel descriptors). Never fitted on data.
- ``TargetScaler``: Per-speed standardization of residual curves ``R = Y - mu``,
  fitted on training-fold rows only, respecting per-target boolean masks and
  flooring standard deviations at ``std_floor``. JSON serializable.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contracts import (
    CALIB_COLS,
    DESIGN_COLS,
    FUEL_COLS,
    INPUT_BOUNDS,
    RPM_GRID,
    rpm_weights,
)

CONTINUOUS_INPUT_COLS: tuple[str, ...] = DESIGN_COLS + CALIB_COLS + FUEL_COLS


class InputScaler:
    """Fixed-bound min-max scaler mapping ``[lo, hi] -> [0, 1]`` in float64.

    Parameters
    ----------
    bounds:
        Mapping of column name to ``(lo, hi)`` bounds. Defaults to ``INPUT_BOUNDS``.
    cols:
        Ordered column names to scale. Defaults to ``tuple(bounds.keys())``.
    """

    def __init__(
        self,
        bounds: dict[str, tuple[float, float]] = INPUT_BOUNDS,
        cols: Sequence[str] | None = None,
    ) -> None:
        self.bounds: dict[str, tuple[float, float]] = {
            str(k): (float(v[0]), float(v[1])) for k, v in bounds.items()
        }
        self.cols: tuple[str, ...] = (
            tuple(self.bounds.keys()) if cols is None else tuple(cols)
        )
        if not self.cols:
            raise ValueError("cols must be non-empty")
        for c in self.cols:
            if c not in self.bounds:
                raise KeyError(f"column {c!r} not found in bounds")
            lo_v, hi_v = self.bounds[c]
            if not (np.isfinite(lo_v) and np.isfinite(hi_v) and hi_v > lo_v):
                raise ValueError(f"invalid bounds for {c!r}: {(lo_v, hi_v)}")

        self.lo: np.ndarray = np.array(
            [self.bounds[c][0] for c in self.cols], dtype=np.float64
        )
        self.hi: np.ndarray = np.array(
            [self.bounds[c][1] for c in self.cols], dtype=np.float64
        )
        self.span: np.ndarray = self.hi - self.lo

    def _bounds_for(
        self, cols: Sequence[str] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if cols is None:
            return self.lo, self.span
        cols_t = tuple(cols)
        lo = np.array([self.bounds[c][0] for c in cols_t], dtype=np.float64)
        hi = np.array([self.bounds[c][1] for c in cols_t], dtype=np.float64)
        return lo, hi - lo

    def transform(
        self,
        X: np.ndarray | pd.DataFrame,
        cols: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Scale ``X`` linearly using fixed ``(lo, hi)`` bounds without clipping."""
        target_cols = self.cols if cols is None else tuple(cols)
        if isinstance(X, pd.DataFrame):
            missing = [c for c in target_cols if c not in X.columns]
            if missing:
                raise KeyError(f"DataFrame missing columns: {missing}")
            arr = X[list(target_cols)].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim not in (1, 2):
                raise ValueError(f"X must be 1-D or 2-D, got shape {arr.shape}")
            if arr.shape[-1] != len(target_cols):
                raise ValueError(
                    f"X last dim {arr.shape[-1]} != expected {len(target_cols)}"
                )
        lo, span = self._bounds_for(target_cols)
        return (arr - lo) / span

    def inverse_transform(
        self,
        U: np.ndarray,
        cols: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Map scaled ``U`` back to physical units."""
        target_cols = self.cols if cols is None else tuple(cols)
        arr = np.asarray(U, dtype=np.float64)
        if arr.ndim not in (1, 2):
            raise ValueError(f"U must be 1-D or 2-D, got shape {arr.shape}")
        if arr.shape[-1] != len(target_cols):
            raise ValueError(
                f"U last dim {arr.shape[-1]} != expected {len(target_cols)}"
            )
        lo, span = self._bounds_for(target_cols)
        return lo + arr * span

    def transform_blocks(
        self,
        X_design: np.ndarray,
        X_calib: np.ndarray,
        X_fuel: np.ndarray,
        X_cat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Scale design, calibration, and fuel blocks and concatenate (with optional ``X_cat``)."""
        parts = [self.transform(X_design, cols=DESIGN_COLS)]
        if X_cat is not None:
            parts.append(np.asarray(X_cat, dtype=np.float64))
        parts.append(self.transform(X_calib, cols=CALIB_COLS))
        parts.append(self.transform(X_fuel, cols=FUEL_COLS))
        return np.concatenate(parts, axis=-1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize bounds and column order to a JSON-compatible dictionary."""
        return {
            "cols": list(self.cols),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InputScaler":
        """Reconstruct an ``InputScaler`` from ``to_dict()`` output."""
        bounds = {k: (float(v[0]), float(v[1])) for k, v in data["bounds"].items()}
        return cls(bounds=bounds, cols=data["cols"])

    def save(self, path: str | Path) -> Path:
        """Save scaler configuration to a UTF-8 JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "InputScaler":
        """Load an ``InputScaler`` from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class TargetScaler:
    """Per-speed standardization of residual curves ``R = Y - mu``.

    Parameters
    ----------
    std_floor:
        Minimum standard deviation per speed to prevent division by zero.
    """

    def __init__(self, std_floor: float = 1e-6) -> None:
        if not (np.isfinite(std_floor) and std_floor > 0.0):
            raise ValueError(f"std_floor must be finite and > 0, got {std_floor}")
        self.std_floor: float = float(std_floor)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.n_obs_: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.mean_ is not None and self.std_ is not None

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("TargetScaler must be fitted before transform/save")
        assert self.mean_ is not None and self.std_ is not None
        return self.mean_, self.std_

    def fit(
        self,
        R: np.ndarray,
        mask: np.ndarray | None = None,
        w: np.ndarray | None = None,
    ) -> "TargetScaler":
        """Fit per-speed mean and std on training residuals, ignoring masked points.

        Parameters
        ----------
        R:
            Residual array of shape ``(N, S)``.
        mask:
            Boolean mask of shape ``(N, S)``. ``True`` marks valid observations;
            values where ``mask`` is ``False`` (including ``NaN`` or ``inf``) are ignored.
        w:
            Optional non-negative weights: ``None`` (uniform), ``(N,)`` row weights,
            ``(S,)`` speed weights, or ``(N, S)`` element weights.
        """
        R_arr = np.asarray(R, dtype=np.float64)
        if R_arr.ndim != 2 or R_arr.shape[0] < 1 or R_arr.shape[1] < 1:
            raise ValueError(f"R must be non-empty 2-D (N, S), got {R_arr.shape}")
        n, s = R_arr.shape

        if mask is None:
            m = np.isfinite(R_arr)
        else:
            m = np.asarray(mask, dtype=bool)
            if m.shape != (n, s):
                raise ValueError(f"mask shape {m.shape} != R shape {(n, s)}")

        if m.any() and not np.isfinite(R_arr[m]).all():
            raise ValueError("R contains non-finite values where mask is True")

        speed_w = np.ones(s, dtype=np.float64)
        if w is None:
            w_mat = m.astype(np.float64)
        else:
            w_arr = np.asarray(w, dtype=np.float64)
            if not (np.isfinite(w_arr).all() and (w_arr >= 0.0).all()):
                raise ValueError("weights w must be finite and non-negative")
            if w_arr.shape == (n, s):
                w_mat = np.where(m, w_arr, 0.0)
            elif w_arr.ndim == 1 and w_arr.shape[0] == n and n != s:
                w_mat = np.where(m, w_arr[:, None], 0.0)
            elif w_arr.ndim == 1 and w_arr.shape[0] == s and s != n:
                speed_w = w_arr.copy()
                w_mat = np.where(m, w_arr[None, :], 0.0)
            elif w_arr.ndim == 1 and w_arr.shape[0] == n and n == s:
                if s <= RPM_GRID.size and np.allclose(w_arr, rpm_weights(RPM_GRID[:s])):
                    speed_w = w_arr.copy()
                    w_mat = np.where(m, w_arr[None, :], 0.0)
                else:
                    w_mat = np.where(m, w_arr[:, None], 0.0)
            else:
                raise ValueError(
                    f"incompatible weight shape {w_arr.shape} for R shape {(n, s)}"
                )

        n_obs = m.sum(axis=0).astype(np.int64)
        w_sum = w_mat.sum(axis=0)
        has_obs = (n_obs > 0) & (w_sum > 0.0)

        safe_R = np.where(m, R_arr, 0.0)
        denom = np.where(has_obs, w_sum, 1.0)
        mean = np.where(has_obs, (w_mat * safe_R).sum(axis=0) / denom, 0.0)

        diff = np.where(m, safe_R - mean[None, :], 0.0)
        var = np.where(has_obs, (w_mat * (diff ** 2)).sum(axis=0) / denom, 1.0)
        std = np.where(has_obs, np.maximum(np.sqrt(var), self.std_floor), 1.0)

        self.mean_ = mean
        self.std_ = std
        self.weights_ = speed_w
        self.n_obs_ = n_obs
        return self

    def transform(
        self, R: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Standardize ``R`` per speed; masked entries remain ``NaN``."""
        mean, std = self._require_fitted()
        R_arr = np.asarray(R, dtype=np.float64)
        if R_arr.ndim not in (1, 2) or R_arr.shape[-1] != mean.size:
            raise ValueError(
                f"R must have last dim {mean.size}, got shape {R_arr.shape}"
            )
        Z = (R_arr - mean) / std
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if m.shape != R_arr.shape:
                raise ValueError(f"mask shape {m.shape} != R shape {R_arr.shape}")
            Z = np.where(m, Z, np.nan)
        return Z

    def inverse_transform(
        self, Z: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Unscale standardized ``Z`` back to physical residual units."""
        mean, std = self._require_fitted()
        Z_arr = np.asarray(Z, dtype=np.float64)
        if Z_arr.ndim not in (1, 2) or Z_arr.shape[-1] != mean.size:
            raise ValueError(
                f"Z must have last dim {mean.size}, got shape {Z_arr.shape}"
            )
        R = mean + Z_arr * std
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if m.shape != Z_arr.shape:
                raise ValueError(f"mask shape {m.shape} != Z shape {Z_arr.shape}")
            R = np.where(m, R, np.nan)
        return R

    def inverse_transform_var(
        self, Z_var: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Unscale standardized predictive variance ``Z_var * std^2``."""
        _, std = self._require_fitted()
        var_arr = np.asarray(Z_var, dtype=np.float64)
        if var_arr.ndim not in (1, 2) or var_arr.shape[-1] != std.size:
            raise ValueError(
                f"Z_var must have last dim {std.size}, got shape {var_arr.shape}"
            )
        out = var_arr * (std ** 2)
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if m.shape != var_arr.shape:
                raise ValueError(
                    f"mask shape {m.shape} != Z_var shape {var_arr.shape}"
                )
            out = np.where(m, out, np.nan)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted parameters to a JSON-compatible dictionary."""
        mean, std = self._require_fitted()
        assert self.weights_ is not None and self.n_obs_ is not None
        return {
            "std_floor": self.std_floor,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "weights": self.weights_.tolist(),
            "n_obs": self.n_obs_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TargetScaler":
        """Reconstruct a fitted ``TargetScaler`` from ``to_dict()`` output."""
        obj = cls(std_floor=float(data["std_floor"]))
        obj.mean_ = np.asarray(data["mean"], dtype=np.float64)
        obj.std_ = np.asarray(data["std"], dtype=np.float64)
        obj.weights_ = np.asarray(data["weights"], dtype=np.float64)
        obj.n_obs_ = np.asarray(data["n_obs"], dtype=np.int64)
        return obj

    def save(self, path: str | Path) -> Path:
        """Save fitted scaler to a UTF-8 JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "TargetScaler":
        """Load a fitted ``TargetScaler`` from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def fit_target_scalers(
    residuals: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    w: np.ndarray | None = None,
    std_floor: float = 1e-6,
) -> dict[str, TargetScaler]:
    """Fit one ``TargetScaler`` per target key in ``residuals``."""
    return {
        k: TargetScaler(std_floor=std_floor).fit(residuals[k], masks[k], w=w)
        for k in residuals
    }


def save_target_scalers(
    scalers: dict[str, TargetScaler], path: str | Path
) -> Path:
    """Save a dictionary of ``TargetScaler`` objects to a single JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.to_dict() for k, v in scalers.items()}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_target_scalers(path: str | Path) -> dict[str, TargetScaler]:
    """Load a dictionary of ``TargetScaler`` objects from JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: TargetScaler.from_dict(v) for k, v in payload.items()}
