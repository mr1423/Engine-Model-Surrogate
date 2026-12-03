"""Grouped conformal intervals, support region and validation flags (PLAN section 7.7).

Calibrate on out-of-fold predictions only (folds grouped by ``group_id``). Scores
are ``|y - mean| / sqrt(total variance)`` per point, one quantile per fuel and rpm
weight band, every ``group_id`` carrying equal weight. For a fuel without its own
holdout data the E85 quantile applies to its total variance
``var_base + var_delta``, which is the ``sqrt(1 + var_delta / var_base)`` scaling.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import Delaunay
from scipy.stats import norm

from src.surrogate import contracts as c
from src.surrogate.normalize import InputScaler

BASE_FUEL = "E85"
_Q_FLOOR = 1e-3


def weighted_quantile(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    """Smallest value whose cumulative weight fraction reaches ``level`` (clipped to 1)."""
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    idx = int(np.searchsorted(cum, min(level, 1.0) * cum[-1] - 1e-12 * cum[-1]))
    return float(values[order][min(idx, values.size - 1)])


class ConformalCalibrator:
    def __init__(self, alpha: float = c.CONFORMAL_ALPHA, rpm: np.ndarray = c.RPM_GRID) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.rpm = np.asarray(rpm, np.float64)
        self.q: dict[str, list[float]] = {}  # fuel -> one quantile per RPM_WEIGHT_BANDS entry

    def _quantile(self, score: np.ndarray, mask: np.ndarray, groups: np.ndarray) -> float | None:
        rows, _ = np.nonzero(mask)
        if rows.size == 0:
            return None
        _, inverse = np.unique(groups[rows], return_inverse=True)
        inverse = inverse.reshape(-1)
        weight = 1.0 / np.bincount(inverse)[inverse]
        n_groups = int(inverse.max()) + 1
        level = (1.0 - self.alpha) * (1.0 + 1.0 / n_groups)
        return max(weighted_quantile(score[mask], weight, level), _Q_FLOOR)

    def fit(self, y: np.ndarray, mean: np.ndarray, var: np.ndarray, mask: np.ndarray,
            groups: np.ndarray, fuels: np.ndarray) -> "ConformalCalibrator":
        mask = np.asarray(mask, bool)
        groups, fuels = np.asarray(groups).astype(str), np.asarray(fuels).astype(str)
        if not (np.isfinite(var[mask]).all() and (var[mask] > 0).all()):
            raise ValueError("var must be finite and > 0 on observed points")
        score = np.where(mask, np.abs(np.where(mask, y, 0.0) - mean) / np.sqrt(np.where(mask, var, 1.0)), 0.0)
        self.q = {}
        for fuel in np.unique(fuels):
            fm = mask & (fuels == fuel)[:, None]
            pooled = self._quantile(score, fm, groups)
            if pooled is None:
                continue
            per_band = []
            for lo, hi, _ in c.RPM_WEIGHT_BANDS:
                q = self._quantile(score, fm & c.band_mask(lo, hi, self.rpm)[None, :], groups)
                per_band.append(pooled if q is None else q)
            self.q[str(fuel)] = per_band
        if BASE_FUEL not in self.q:
            raise ValueError(f"no {BASE_FUEL} calibration points")
        return self

    def per_speed(self, fuel: str) -> np.ndarray:
        """(R,) quantile for ``fuel``, falling back to E85."""
        if not self.q:
            raise RuntimeError("ConformalCalibrator is not fitted")
        bands = self.q.get(fuel, self.q[BASE_FUEL])
        out = np.empty(self.rpm.size)
        for (lo, hi, _), q in zip(c.RPM_WEIGHT_BANDS, bands):
            out[c.band_mask(lo, hi, self.rpm)] = q
        return out

    def interval(self, mean: np.ndarray, var: np.ndarray, fuels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fuels = np.asarray(fuels).astype(str)
        q = np.stack([self.per_speed(f) for f in fuels]) if fuels.size else np.empty_like(mean)
        half = q * np.sqrt(var)
        return mean - half, mean + half

    def flat_quantiles(self) -> dict[str, float]:
        """``{"E85:7000-10500": q, ...}`` for the manifest."""
        return {f"{fuel}:{lo:.0f}-{hi:.0f}": q for fuel, bands in self.q.items()
                for (lo, hi, _), q in zip(c.RPM_WEIGHT_BANDS, bands)}

    def to_dict(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "rpm": self.rpm.tolist(), "q": self.q}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConformalCalibrator":
        obj = cls(d["alpha"], np.asarray(d["rpm"]))
        obj.q = {k: [float(x) for x in v] for k, v in d["q"].items()}
        return obj


class SupportModel:
    """Supported design region from the 5 mm training rows.

    Mahalanobis distance over scaled ``[X_design, X_cat]``, without
    ``fidelity_25`` (a model switch) and without design columns whose support is a
    single value (``L_PRI``; the box check covers it). Columns constant in the
    training rows are checked for equality instead.
    """

    # Variance floor in scaled units (sd 0.1 of the input bounds). A smaller value lets one
    # group that alone varies a column blow up the leave-one-group-out d99.
    RIDGE = 1e-2

    def __init__(self) -> None:
        self.scaler = InputScaler()
        names = c.DESIGN_COLS + c.CAT_COLS
        self.candidate = np.array([i for i, n in enumerate(names)
                                   if n != "fidelity_25"
                                   and not (n in c.SUPPORT_5MM and c.SUPPORT_5MM[n][0] == c.SUPPORT_5MM[n][1])])
        self.cols: np.ndarray | None = None
        self.const_cols: np.ndarray | None = None
        self.const_vals: np.ndarray | None = None
        self.center: np.ndarray | None = None
        self.precision: np.ndarray | None = None
        self.d99: float = math.nan
        self.hull_points: np.ndarray | None = None
        self._hull: Delaunay | None = None

    def _matrix(self, X_design: np.ndarray, X_cat: np.ndarray) -> np.ndarray:
        return np.concatenate([self.scaler.transform(X_design, cols=c.DESIGN_COLS),
                               np.asarray(X_cat, np.float64)], axis=1)

    def _moments(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cov = np.atleast_2d(np.cov(X, rowvar=False)) + self.RIDGE * np.eye(X.shape[1])
        return X.mean(0), np.linalg.inv(cov)

    @staticmethod
    def _distance(X: np.ndarray, center: np.ndarray, precision: np.ndarray) -> np.ndarray:
        d = X - center
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, precision, d), 0.0))

    def _hull_xy(self, X_design: np.ndarray) -> np.ndarray:
        i, j = c.DESIGN_COLS.index("PLEN_VOL"), c.DESIGN_COLS.index("L_RUN")
        return self.scaler.transform(X_design, cols=c.DESIGN_COLS)[:, [i, j]]

    def fit(self, X_design: np.ndarray, X_cat: np.ndarray, groups: np.ndarray) -> "SupportModel":
        full = self._matrix(X_design, X_cat)
        groups = np.asarray(groups).astype(str)
        if np.unique(groups).size < 3:
            raise ValueError("need at least 3 groups")
        varied = np.ptp(full[:, self.candidate], axis=0) > 1e-12
        self.cols, self.const_cols = self.candidate[varied], self.candidate[~varied]
        self.const_vals = full[0, self.const_cols]
        X = full[:, self.cols]
        loo = np.empty(len(X))
        for g in np.unique(groups):
            held = groups == g
            loo[held] = self._distance(X[held], *self._moments(X[~held]))
        self.d99 = float(np.percentile(loo, 99))
        self.center, self.precision = self._moments(X)
        self.hull_points = np.unique(self._hull_xy(X_design), axis=0)
        self._hull = self._triangulate(self.hull_points)
        return self

    @staticmethod
    def _triangulate(points: np.ndarray) -> Delaunay | None:
        """None when the points are collinear (possible in a training fold)."""
        if len(points) < 3 or np.linalg.matrix_rank(points - points[0], tol=1e-9) < 2:
            return None
        return Delaunay(points)

    def _inside_hull(self, xy: np.ndarray) -> np.ndarray:
        if self._hull is not None:
            return self._hull.find_simplex(xy, tol=1e-9) >= 0
        # Degenerate hull: the supported set is the segment between the extreme points.
        p0 = self.hull_points[0]
        direction = self.hull_points[-1] - p0
        norm2 = float(direction @ direction)
        s = np.clip((xy - p0) @ direction / norm2, 0.0, 1.0) if norm2 > 0 else np.zeros(len(xy))
        return np.linalg.norm(xy - p0 - s[:, None] * direction, axis=1) <= 1e-6

    def mahalanobis(self, X_design: np.ndarray, X_cat: np.ndarray) -> np.ndarray:
        if self.center is None:
            raise RuntimeError("SupportModel is not fitted")
        return self._distance(self._matrix(X_design, X_cat)[:, self.cols], self.center, self.precision)

    def extrapolated(self, X_design: np.ndarray, X_cat: np.ndarray, X_calib: np.ndarray,
                     fuels: np.ndarray, rc6_calib_range: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """``(mahalanobis_d, extrapolated)``. ``rc6_calib_range`` is (2, 7); None flags every non-E85 row."""
        d = self.mahalanobis(X_design, X_cat)
        X_design = np.asarray(X_design, np.float64)
        out = d > self.d99
        full = self._matrix(X_design, X_cat)
        out |= (np.abs(full[:, self.const_cols] - self.const_vals) > 1e-9).any(axis=1)
        for i, name in enumerate(c.DESIGN_COLS):
            lo, hi = c.SUPPORT_5MM[name]
            out |= (X_design[:, i] < lo - 1e-6) | (X_design[:, i] > hi + 1e-6)
        out |= ~self._inside_hull(self._hull_xy(X_design))
        alt = np.asarray(fuels).astype(str) != BASE_FUEL
        if rc6_calib_range is None:
            out |= alt
        else:
            lo, hi = np.asarray(rc6_calib_range)
            X_calib = np.asarray(X_calib, np.float64)
            out |= alt & ~((X_calib >= lo - 1e-6) & (X_calib <= hi + 1e-6)).all(axis=1)
        return d, out

    def to_dict(self) -> dict[str, Any]:
        assert self.cols is not None
        return {"cols": self.cols.tolist(), "const_cols": self.const_cols.tolist(),
                "const_vals": self.const_vals.tolist(), "center": self.center.tolist(),
                "precision": self.precision.tolist(), "d99": self.d99, "hull_points": self.hull_points.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SupportModel":
        obj = cls()
        obj.cols = np.array(d["cols"], dtype=np.int64)
        obj.const_cols = np.array(d["const_cols"], dtype=np.int64)
        obj.const_vals = np.array(d["const_vals"], dtype=np.float64)
        obj.center, obj.precision = np.array(d["center"]), np.array(d["precision"])
        obj.d99 = float(d["d99"])
        obj.hull_points = np.array(d["hull_points"])
        obj._hull = cls._triangulate(obj.hull_points)
        return obj


def fuel_validated(fuels: np.ndarray, passed_gate1: tuple[str, ...] = (BASE_FUEL,)) -> np.ndarray:
    """(N,) bool. A fuel counts only after its Gate 1 has passed (E10 not yet)."""
    return np.isin(np.asarray(fuels).astype(str), passed_gate1)


def pcp_exceedance_probability(mean: np.ndarray, var: np.ndarray, limit: float = c.PCP_LIMIT_BAR) -> np.ndarray:
    """(N,) largest per-speed probability that PCP reaches ``limit``."""
    return norm.sf((limit - mean) / np.sqrt(np.maximum(var, 1e-12))).max(axis=1)
