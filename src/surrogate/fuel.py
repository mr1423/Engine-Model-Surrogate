"""Fuel transfer head for E10 (PLAN section 7.3).

``y_E10(g, c) = y_E85(g, c) + Delta(x_fuel, c, rpm)`` with
``Delta = (prior_E10 - prior_E85) + GP residual``. The GP is fitted on paired
E10 - E85 differences (RC6) and has **no design inputs**.

Assumptions:
- Calibration inputs that never vary in the paired data are dropped from the GP;
  the GP range check uses the varied ones only. ``calibration_in_range`` (used for
  the ``extrapolated`` flag) is strict over all seven.
- No E10 airflow data exists: airflow Delta is the prior difference with a
  standard deviation of half its magnitude.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.surrogate import contracts as c
from src.surrogate.gp import _DTYPE, _LOG_LS, _LOG_VAR, _ExactGP, _gamma_logp, matern52
from src.surrogate.normalize import InputScaler

GP_TARGETS: tuple[str, ...] = ("torque_nm", "pcp_bar")
LAMBDA_TOL = 0.02          # RC6 lambda is a curve mean of an AFR schedule
CALIB_TOL = 1e-6
OUT_OF_RANGE_INFLATE = 4.0
AIR_REL_SD = 0.5
_FUEL_TOL = np.array([1e-3, LAMBDA_TOL, 1e-2, 1e-2])  # FUEL_COLS order


class _PointGP(_ExactGP):
    """Zero-mean ARD Matern-5/2 GP over (calibration, fuel, rpm) points."""

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> "_PointGP":
        self.data = {"x": x, "y": y, "noise_scale": torch.ones_like(y)}
        self.params = {
            "log_ls": torch.full((x.shape[1],), math.log(0.5), dtype=_DTYPE, device=x.device),
            "log_var": torch.zeros((), dtype=_DTYPE, device=x.device),
            "log_noise": torch.tensor(math.log(1e-2), dtype=_DTYPE, device=x.device),
        }
        self._optimize()
        return self

    @property
    def outputscale(self) -> float:
        return float(torch.exp(self.params["log_var"].clamp(*_LOG_VAR)))

    def _kernel(self, a, b):
        ls = torch.exp(self.params["log_ls"].clamp(*_LOG_LS))
        return torch.exp(self.params["log_var"].clamp(*_LOG_VAR)) * matern52(a["x"], b["x"], ls)

    def _kernel_diag(self, a):
        return torch.exp(self.params["log_var"].clamp(*_LOG_VAR)).expand(a["x"].shape[0])

    def _mean(self, a):
        return torch.zeros(a["x"].shape[0], dtype=_DTYPE, device=a["x"].device)

    def _log_prior(self):
        return (_gamma_logp(self.params["log_ls"].clamp(*_LOG_LS))
                - 0.5 * (self.params["log_var"] ** 2) / 4.0
                - 0.5 * ((self.params["log_noise"] - math.log(1e-2)) ** 2) / 4.0)

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._posterior({"x": x})


class FuelTransfer:
    """E10 minus E85 difference model. CPU, float64."""

    def __init__(self, cfg: c.TrainConfig = c.TrainConfig()) -> None:
        self.cfg = cfg
        self.scaler = InputScaler()
        self.gps: dict[str, _PointGP] = {}
        self.scale: dict[str, float] = {}
        self.calib_range: np.ndarray | None = None  # (2, 7) physical
        self.fuel_range: np.ndarray | None = None   # (2, 4) physical
        self.rpm_range: tuple[float, float] = c.PHYSICS_BAND
        self.active: np.ndarray | None = None       # varied columns of [calib, fuel]

    def _features(self, X_calib: np.ndarray, X_fuel: np.ndarray, rpm: np.ndarray) -> np.ndarray:
        """(N, R, n_active + 1) scaled point features."""
        assert self.active is not None
        base = np.concatenate([self.scaler.transform(X_calib, cols=c.CALIB_COLS),
                               self.scaler.transform(X_fuel, cols=c.FUEL_COLS)], axis=1)[:, self.active]
        r = (rpm - c.RPM_GRID[0]) / (c.RPM_GRID[-1] - c.RPM_GRID[0])
        n = len(base)
        return np.concatenate([np.repeat(base[:, None, :], rpm.size, axis=1),
                               np.broadcast_to(r[None, :, None], (n, rpm.size, 1))], axis=2)

    def fit(self, X_calib: np.ndarray, X_fuel: np.ndarray, resid: dict[str, np.ndarray],
            mask: dict[str, np.ndarray], rpm: np.ndarray = c.RPM_GRID) -> "FuelTransfer":
        """Fit on P pairs.

        ``X_calib`` (P, 7) shared calibration; ``X_fuel`` (P, 4) descriptors of the E10
        member; ``resid[t]`` (P, R) = (y_E10 - y_E85) - (prior_E10 - prior_E85);
        ``mask[t]`` True where both members are observed.
        """
        X_calib, X_fuel = np.asarray(X_calib, np.float64), np.asarray(X_fuel, np.float64)
        rpm = np.asarray(rpm, np.float64)
        if len(X_calib) < 2:
            raise ValueError("need at least 2 fuel pairs")
        self.calib_range = np.stack([X_calib.min(0), X_calib.max(0)])
        self.fuel_range = np.stack([X_fuel.min(0), X_fuel.max(0)])
        raw = np.concatenate([X_calib, X_fuel], axis=1)
        self.active = np.flatnonzero(np.ptp(raw, axis=0) > 1e-9)
        feats = self._features(X_calib, X_fuel, rpm)
        observed = np.zeros(rpm.size, dtype=bool)
        for t in GP_TARGETS:
            m = np.asarray(mask[t], dtype=bool)
            y = np.asarray(resid[t], np.float64)[m]
            if y.size < 3 or not np.isfinite(y).all():
                raise ValueError(f"need at least 3 finite paired points for {t}")
            observed |= m.any(axis=0)
            self.scale[t] = max(float(np.sqrt(np.mean(y**2))), 1e-3)
            torch.manual_seed(self.cfg.seed)
            self.gps[t] = _PointGP(self.cfg).fit(torch.tensor(feats[m], dtype=_DTYPE),
                                                 torch.tensor(y / self.scale[t], dtype=_DTYPE))
        self.rpm_range = (float(rpm[observed].min()), float(rpm[observed].max()))
        return self

    def calibration_in_range(self, X_calib: np.ndarray) -> np.ndarray:
        """(N,) True when all seven calibration inputs lie in the paired-data range."""
        assert self.calib_range is not None
        lo, hi = self.calib_range
        X = np.asarray(X_calib, np.float64)
        return ((X >= lo - CALIB_TOL) & (X <= hi + CALIB_TOL)).all(axis=1)

    def _gp_in_range(self, X_calib: np.ndarray, X_fuel: np.ndarray, rpm: np.ndarray) -> np.ndarray:
        assert self.calib_range is not None and self.fuel_range is not None and self.active is not None
        raw = np.concatenate([X_calib, X_fuel], axis=1)
        lo = np.concatenate([self.calib_range[0] - CALIB_TOL, self.fuel_range[0] - _FUEL_TOL])
        hi = np.concatenate([self.calib_range[1] + CALIB_TOL, self.fuel_range[1] + _FUEL_TOL])
        # Dropped (never varied) calibration columns do not revert the GP; fuel descriptors always count.
        check = np.union1d(self.active, np.arange(len(c.CALIB_COLS), raw.shape[1]))
        rows = ((raw >= lo) & (raw <= hi))[:, check].all(axis=1)
        speeds = (rpm >= self.rpm_range[0]) & (rpm <= self.rpm_range[1])
        return rows[:, None] & speeds[None, :]

    def predict(self, X_calib: np.ndarray, X_fuel: np.ndarray, prior_diff: dict[str, np.ndarray],
                rpm: np.ndarray = c.RPM_GRID) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
        """Delta mean and variance per prior target (N, R), plus the GP in-range mask (N, R).

        ``prior_diff[t]`` = prior(E10) - prior(E85) at the same design and calibration.
        Outside the paired range the mean reverts to ``prior_diff`` with inflated variance.
        """
        if not self.gps:
            raise RuntimeError("FuelTransfer is not fitted")
        X_calib, X_fuel = np.asarray(X_calib, np.float64), np.asarray(X_fuel, np.float64)
        rpm = np.asarray(rpm, np.float64)
        inside = self._gp_in_range(X_calib, X_fuel, rpm)
        feats = self._features(X_calib, X_fuel, rpm)
        mean: dict[str, np.ndarray] = {}
        var: dict[str, np.ndarray] = {}
        for t, gp in self.gps.items():
            far = OUT_OF_RANGE_INFLATE * (gp.outputscale + gp.noise_variance) * self.scale[t] ** 2
            d = np.array(prior_diff[t], dtype=np.float64)
            v = np.full(d.shape, far)
            if inside.any():
                m, s2 = gp.predict(torch.tensor(feats[inside], dtype=_DTYPE))
                d[inside] += m.numpy() * self.scale[t]
                v[inside] = (s2.numpy() + gp.noise_variance) * self.scale[t] ** 2
            mean[t], var[t] = d, v
        air = np.array(prior_diff["air_kgh"], dtype=np.float64)
        mean["air_kgh"], var["air_kgh"] = air, (AIR_REL_SD * air) ** 2
        return mean, var, inside

    def state(self) -> dict[str, Any]:
        assert self.calib_range is not None and self.fuel_range is not None and self.active is not None
        return {"gps": {t: g.state() for t, g in self.gps.items()}, "scale": dict(self.scale),
                "calib_range": self.calib_range.tolist(), "fuel_range": self.fuel_range.tolist(),
                "rpm_range": list(self.rpm_range), "active": self.active.tolist()}

    @classmethod
    def from_state(cls, s: dict[str, Any], cfg: c.TrainConfig = c.TrainConfig()) -> "FuelTransfer":
        obj = cls(cfg)
        obj.scale = dict(s["scale"])
        obj.calib_range = np.array(s["calib_range"])
        obj.fuel_range = np.array(s["fuel_range"])
        obj.rpm_range = (float(s["rpm_range"][0]), float(s["rpm_range"][1]))
        obj.active = np.array(s["active"], dtype=np.int64)
        for t, gs in s["gps"].items():
            gp = _PointGP(cfg)
            gp.load_state(gs, torch.device("cpu"))
            obj.gps[t] = gp
        return obj


def leave_one_calibration_out(X_calib: np.ndarray, X_fuel: np.ndarray, resid: dict[str, np.ndarray],
                              mask: dict[str, np.ndarray], cfg: c.TrainConfig = c.TrainConfig(),
                              rpm: np.ndarray = c.RPM_GRID) -> dict[str, float]:
    """RMSE of the held-out paired residual per GP target (the only E10 metric, PLAN section 8).

    A held-out calibration at the edge of the range reverts to the prior difference.
    """
    X_calib = np.asarray(X_calib, np.float64)
    _, group = np.unique(np.round(X_calib, 6), axis=0, return_inverse=True)
    group = group.reshape(-1)
    errors: dict[str, list[np.ndarray]] = {t: [] for t in GP_TARGETS}
    for g in range(group.max() + 1):
        tr, te = group != g, group == g
        model = FuelTransfer(cfg).fit(X_calib[tr], X_fuel[tr], {t: resid[t][tr] for t in GP_TARGETS},
                                      {t: mask[t][tr] for t in GP_TARGETS}, rpm)
        zero = {t: np.zeros((int(te.sum()), rpm.size)) for t in c.PRIOR_TARGETS}
        pred, _, _ = model.predict(X_calib[te], X_fuel[te], zero, rpm)
        for t in GP_TARGETS:
            errors[t].append((pred[t] - resid[t][te])[mask[t][te]])
    return {t: float(np.sqrt(np.mean(np.concatenate(e) ** 2))) for t, e in errors.items()}
