"""Multi-fidelity GP per SVD mode (PLAN section 7.2).

``z_5(g, c) = rho_k * f25_k(c) + delta_k(g, c, s)`` for mode ``k``.

- ``f25_k``: GP on calibration inputs only, 25 mm rows, with a per-geometry mean
  offset (zero-centred) that is never transferred.
- ``delta_k``: GP on 5 mm rows, ARD Matern-5/2 over design (+ selected features)
  times Matern-5/2 over calibration times a coregionalization matrix over the
  slices {A, B} x {h40}.

All inputs are expected scaled to about [0, 1]. Everything is float64. The
uncertainty of ``f25`` enters the 5 mm fit as ``rho_prior^2 var25`` and the
prediction as ``rho^2 var25`` (diagonal approximation); the uncertainty of
``rho`` itself is ignored.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.surrogate import contracts as c
from src.surrogate.basis import CurveBasis

N_SLICES = 4  # plenum_B * 2 + h40
_DTYPE = torch.float64
_LOG_LS = (math.log(0.02), math.log(50.0))
_LOG_VAR = (math.log(1e-6), math.log(1e3))


def slice_index(X_cat: np.ndarray) -> np.ndarray:
    """Slice id per row from ``CAT_COLS``: ``2 * plenum_B + h40``."""
    X_cat = np.asarray(X_cat)
    return (2 * np.rint(X_cat[:, 0]) + np.rint(X_cat[:, 1])).astype(np.int64)


def matern52(x1: torch.Tensor, x2: torch.Tensor, ls: torch.Tensor) -> torch.Tensor:
    """ARD Matern-5/2 correlation, (N1, N2)."""
    a, b = x1 / ls, x2 / ls
    d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2.0 * a @ b.T
    r = torch.sqrt(d2.clamp_min(1e-20))
    return (1.0 + math.sqrt(5.0) * r + (5.0 / 3.0) * r**2) * torch.exp(-math.sqrt(5.0) * r)


def safe_cholesky(K: torch.Tensor, jitter: tuple[float, float]) -> torch.Tensor:
    """Cholesky with jitter escalated by 10x from ``jitter[0]`` to ``jitter[1]``."""
    eye = torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
    scale = K.diagonal().mean().detach().clamp_min(1.0)
    j = jitter[0]
    while True:
        L, info = torch.linalg.cholesky_ex(K + j * scale * eye)
        if int(info) == 0:
            return L
        if j >= jitter[1]:
            raise FloatingPointError(f"Cholesky failed at maximum jitter {jitter[1]}")
        j = min(j * 10.0, jitter[1])


def _gamma_logp(log_x: torch.Tensor, a: float = 3.0, b: float = 3.0) -> torch.Tensor:
    return ((a - 1.0) * log_x - b * torch.exp(log_x)).sum()


class _ExactGP:
    """Shared exact-GP machinery: MAP fit with L-BFGS and cached posterior."""

    def __init__(self, cfg: c.TrainConfig) -> None:
        self.cfg = cfg
        self.params: dict[str, torch.Tensor] = {}
        self.data: dict[str, torch.Tensor] = {}
        self._chol: torch.Tensor | None = None
        self._alpha: torch.Tensor | None = None

    # Subclass hooks ---------------------------------------------------------
    def _kernel(self, a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def _kernel_diag(self, a: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def _mean(self, a: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def _log_prior(self) -> torch.Tensor:
        raise NotImplementedError

    def _noise(self, a: dict[str, torch.Tensor]) -> torch.Tensor:
        """Observation noise variance per training row."""
        var = torch.exp(self.params["log_noise"].clamp(*_LOG_VAR)) + self.cfg.gp_noise_floor
        return var * a["noise_scale"]

    # Fit / predict ----------------------------------------------------------
    def _train_cov(self) -> torch.Tensor:
        return self._kernel(self.data, self.data) + torch.diag(self._noise(self.data))

    def _neg_log_posterior(self) -> torch.Tensor:
        L = safe_cholesky(self._train_cov(), self.cfg.gp_jitter)
        r = (self.data["y"] - self._mean(self.data))[:, None]
        alpha = torch.cholesky_solve(r, L)
        mll = -0.5 * (r * alpha).sum() - torch.log(L.diagonal()).sum()
        return -(mll + self._log_prior()) / r.shape[0]

    def _optimize(self) -> None:
        for p in self.params.values():
            p.requires_grad_(True)
        opt = torch.optim.LBFGS(list(self.params.values()), lr=1.0, max_iter=self.cfg.gp_iters,
                                tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = self._neg_log_posterior()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite GP objective")
            loss.backward()
            return loss

        opt.step(closure)
        for p in self.params.values():
            p.requires_grad_(False)
        self._cache()

    def _cache(self) -> None:
        with torch.no_grad():
            self._chol = safe_cholesky(self._train_cov(), self.cfg.gp_jitter)
            r = (self.data["y"] - self._mean(self.data))[:, None]
            self._alpha = torch.cholesky_solve(r, self._chol)

    def _posterior(self, q: dict[str, torch.Tensor], batch: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
        """Latent posterior mean and variance at the query rows."""
        if self._chol is None or self._alpha is None:
            raise RuntimeError("GP is not fitted")
        n = next(iter(q.values())).shape[0]
        means, variances = [], []
        with torch.no_grad():
            for i in range(0, n, batch):
                part = {k: v[i:i + batch] for k, v in q.items()}
                Ks = self._kernel(part, self.data)
                means.append(self._mean(part) + (Ks @ self._alpha)[:, 0])
                v = torch.linalg.solve_triangular(self._chol, Ks.T, upper=False)
                variances.append((self._kernel_diag(part) - (v**2).sum(0)).clamp_min(1e-12))
        if not means:
            empty = torch.empty(0, dtype=_DTYPE)
            return empty, empty
        return torch.cat(means), torch.cat(variances)

    @property
    def noise_variance(self) -> float:
        return float(torch.exp(self.params["log_noise"].clamp(*_LOG_VAR)) + self.cfg.gp_noise_floor)

    def state(self) -> dict[str, Any]:
        return {"params": {k: v.detach().cpu() for k, v in self.params.items()},
                "data": {k: v.cpu() for k, v in self.data.items()}}

    def load_state(self, state: dict[str, Any], device: torch.device) -> None:
        self.params = {k: v.to(device) for k, v in state["params"].items()}
        self.data = {k: v.to(device) for k, v in state["data"].items()}
        self._cache()


class LowFidelityGP(_ExactGP):
    """``f25(c)`` with zero-centred per-geometry offsets (not transferred)."""

    def fit(self, calib: torch.Tensor, y: torch.Tensor, geom: torch.Tensor,
            noise_scale: torch.Tensor) -> "LowFidelityGP":
        n_geom = int(geom.max()) + 1
        self.data = {"calib": calib, "y": y, "geom": geom, "noise_scale": noise_scale}
        kw = {"dtype": _DTYPE, "device": calib.device}
        self.params = {
            "log_ls": torch.zeros(calib.shape[1], **kw),
            "log_var": torch.zeros((), **kw),
            "log_noise": torch.tensor(math.log(1e-2), **kw),
            "mean": y.mean().clone(),
            "offset": torch.zeros(n_geom, **kw),
        }
        self._optimize()
        return self

    def _var(self) -> torch.Tensor:
        return torch.exp(self.params["log_var"].clamp(*_LOG_VAR))

    def _kernel(self, a, b):
        ls = torch.exp(self.params["log_ls"].clamp(*_LOG_LS))
        return self._var() * matern52(a["calib"], b["calib"], ls)

    def _kernel_diag(self, a):
        return self._var().expand(a["calib"].shape[0])

    def _mean(self, a):
        base = self.params["mean"].expand(a["calib"].shape[0])
        if "geom" not in a:  # transfer: shared calibration response only
            return base
        off = self.params["offset"]
        return base + (off - off.mean())[a["geom"]]

    def _log_prior(self):
        return (_gamma_logp(self.params["log_ls"].clamp(*_LOG_LS))
                - 0.5 * (self.params["offset"] ** 2).sum()
                - 0.5 * (self.params["log_var"] ** 2).sum() / 4.0
                - 0.5 * ((self.params["log_noise"] - math.log(1e-2)) ** 2).sum() / 9.0)

    def predict(self, calib: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._posterior({"calib": calib})


class DeltaGP(_ExactGP):
    """5 mm GP with mean ``c0 + rho * f25(c)``."""

    def fit(self, design: torch.Tensor, calib: torch.Tensor, slices: torch.Tensor, y: torch.Tensor,
            low_mean: torch.Tensor, low_var: torch.Tensor, noise_scale: torch.Tensor) -> "DeltaGP":
        self.data = {"design": design, "calib": calib, "slice": slices, "y": y,
                     "low_mean": low_mean, "low_var": low_var, "noise_scale": noise_scale}
        kw = {"dtype": _DTYPE, "device": design.device}
        self.params = {
            "log_ls_d": torch.zeros(design.shape[1], **kw),
            "log_ls_c": torch.zeros(calib.shape[1], **kw),
            "W": torch.full((N_SLICES, 2), 0.0, **kw),
            "log_v": torch.full((N_SLICES,), math.log(0.2), **kw),
            "log_noise": torch.tensor(math.log(1e-2), **kw),
            "mean": torch.zeros((), **kw),
            "rho": torch.tensor(self.cfg.rho_prior_mean, **kw),
        }
        self.params["W"][:, 0] = 0.8  # start with strongly correlated slices
        self._optimize()
        return self

    def coregionalization(self) -> torch.Tensor:
        W = self.params["W"]
        return W @ W.T + torch.diag(torch.exp(self.params["log_v"].clamp(*_LOG_VAR)))

    @property
    def rho(self) -> float:
        return float(self.params["rho"])

    def _kernel(self, a, b):
        ls_d = torch.exp(self.params["log_ls_d"].clamp(*_LOG_LS))
        ls_c = torch.exp(self.params["log_ls_c"].clamp(*_LOG_LS))
        B = self.coregionalization()
        return (B[a["slice"]][:, b["slice"]] * matern52(a["design"], b["design"], ls_d)
                * matern52(a["calib"], b["calib"], ls_c))

    def _kernel_diag(self, a):
        return self.coregionalization().diagonal()[a["slice"]]

    def _mean(self, a):
        return self.params["mean"] + self.params["rho"] * a["low_mean"]

    def _noise(self, a):
        # Prior-mean rho, not the fitted one: otherwise the likelihood shrinks rho to 0 to shed noise.
        return super()._noise(a) + self.cfg.rho_prior_mean ** 2 * a["low_var"]

    def _log_prior(self):
        rho = (self.params["rho"] - self.cfg.rho_prior_mean) / self.cfg.rho_prior_sd
        return (_gamma_logp(self.params["log_ls_d"].clamp(*_LOG_LS))
                + _gamma_logp(self.params["log_ls_c"].clamp(*_LOG_LS))
                - 0.5 * rho**2
                - 0.5 * (self.params["W"] ** 2).sum()
                - 0.5 * ((self.params["log_v"] - math.log(0.2)) ** 2).sum() / 4.0
                - 0.5 * ((self.params["log_noise"] - math.log(1e-2)) ** 2) / 9.0)

    def predict(self, design: torch.Tensor, calib: torch.Tensor, slices: torch.Tensor,
                low_mean: torch.Tensor, low_var: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, var = self._posterior({"design": design, "calib": calib, "slice": slices, "low_mean": low_mean})
        return mean, var + self.params["rho"] ** 2 * low_var


class MultiFidelityGP:
    """One target: ``K`` independent two-level GPs on SVD coefficients."""

    def __init__(self, cfg: c.TrainConfig = c.TrainConfig(), device: str | torch.device = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.low: list[LowFidelityGP | None] = []
        self.delta: list[DeltaGP] = []
        self.scale: np.ndarray | None = None  # (K,) coefficient std shared by both fidelities

    def _t(self, x: np.ndarray, dtype: torch.dtype = _DTYPE) -> torch.Tensor:
        return torch.as_tensor(np.array(x), dtype=dtype, device=self.device)

    def fit(self, *, calib25: np.ndarray, coeff25: np.ndarray, geom25: np.ndarray,
            design5: np.ndarray, calib5: np.ndarray, slice5: np.ndarray, coeff5: np.ndarray,
            noise25: np.ndarray | None = None, noise5: np.ndarray | None = None) -> "MultiFidelityGP":
        """``coeff*`` are (N, K); ``noise*`` are relative noise variances (N, K), default 1.

        ``geom25`` holds integer geometry ids 0..G-1 for the 25 mm rows.
        """
        coeff25, coeff5 = np.asarray(coeff25, np.float64), np.asarray(coeff5, np.float64)
        if coeff25.ndim != 2 or coeff5.ndim != 2 or coeff25.shape[1] != coeff5.shape[1]:
            raise ValueError("coeff25 and coeff5 must be (N, K) with the same K")
        if len(coeff5) < 2 or len(coeff25) == 1:
            raise ValueError("need at least 2 rows at 5 mm, and 0 or at least 2 at 25 mm")
        for name, arr in (("calib25", calib25), ("coeff25", coeff25), ("design5", design5),
                          ("calib5", calib5), ("coeff5", coeff5)):
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} has non-finite values")
        noise25 = np.ones_like(coeff25) if noise25 is None else np.asarray(noise25, np.float64)
        noise5 = np.ones_like(coeff5) if noise5 is None else np.asarray(noise5, np.float64)
        scale = np.concatenate([coeff25, coeff5]).std(axis=0)
        self.scale = np.where(scale > 1e-12, scale, 1.0)
        torch.manual_seed(self.cfg.seed)
        has_low = len(coeff25) > 0  # a fold may hold out every 25 mm geometry
        c25, g25 = self._t(calib25), self._t(geom25, torch.int64)
        d5, c5, s5 = self._t(design5), self._t(calib5), self._t(slice5, torch.int64)
        self.low, self.delta = [], []
        for k in range(coeff5.shape[1]):
            low = None
            if has_low:
                low = LowFidelityGP(self.cfg).fit(c25, self._t(coeff25[:, k] / self.scale[k]), g25,
                                                  self._t(noise25[:, k]))
            m, v = self._low_predict(low, c5)
            delta = DeltaGP(self.cfg).fit(d5, c5, s5, self._t(coeff5[:, k] / self.scale[k]), m, v,
                                          self._t(noise5[:, k]))
            self.low.append(low)
            self.delta.append(delta)
        return self

    @staticmethod
    def _low_predict(low: LowFidelityGP | None, calib: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Without 25 mm data: zero mean and variance to the 5 mm GP."""
        if low is None:
            zero = torch.zeros(calib.shape[0], dtype=calib.dtype, device=calib.device)
            return zero, zero.clone()
        return low.predict(calib)

    def predict(self, design: np.ndarray, calib: np.ndarray, slices: np.ndarray,
                fidelity_25: np.ndarray) -> dict[str, np.ndarray]:
        """Coefficient predictions, each (N, K): ``mean``, ``var`` (latent), ``noise``.

        Rows with ``fidelity_25`` set return the transferred 25 mm response.
        """
        if self.scale is None:
            raise RuntimeError("MultiFidelityGP is not fitted")
        n, k = len(design), len(self.delta)
        is25 = np.asarray(fidelity_25).astype(bool)
        d, cal, s = self._t(design), self._t(calib), self._t(slices, torch.int64)
        out = {key: np.zeros((n, k)) for key in ("mean", "var", "noise")}
        for i, (low, delta) in enumerate(zip(self.low, self.delta)):
            if low is None and is25.any():
                raise ValueError("25 mm prediction requested from a model fitted without 25 mm rows")
            m25, v25 = self._low_predict(low, cal)
            m5, v5 = delta.predict(d, cal, s, m25, v25)
            sc = self.scale[i]
            out["mean"][:, i] = np.where(is25, m25.cpu().numpy(), m5.cpu().numpy()) * sc
            out["var"][:, i] = np.where(is25, v25.cpu().numpy(), v5.cpu().numpy()) * sc**2
            out["noise"][:, i] = np.where(is25, 0.0 if low is None else low.noise_variance, delta.noise_variance) * sc**2
        return out

    @property
    def rho(self) -> list[float]:
        return [d.rho for d in self.delta]

    def mode_state(self, k: int) -> dict[str, Any]:
        """Serializable state of mode ``k`` (one file per mode)."""
        assert self.scale is not None
        low = self.low[k]
        return {"low": None if low is None else low.state(), "delta": self.delta[k].state(), "scale": float(self.scale[k])}

    @classmethod
    def from_mode_states(cls, states: list[dict[str, Any]], cfg: c.TrainConfig = c.TrainConfig(),
                         device: str | torch.device = "cpu") -> "MultiFidelityGP":
        obj = cls(cfg, device)
        obj.scale = np.array([s["scale"] for s in states], dtype=np.float64)
        for s in states:
            low, delta = None, DeltaGP(cfg)
            if s["low"] is not None:
                low = LowFidelityGP(cfg)
                low.load_state(s["low"], obj.device)
            delta.load_state(s["delta"], obj.device)
            obj.low.append(low)
            obj.delta.append(delta)
        return obj


def coefficient_noise_scale(basis: CurveBasis, mask: np.ndarray,
                            mult: np.ndarray | None = None) -> np.ndarray:
    """Relative noise variance (N, K) of each row's coefficients.

    Per-point noise ``mult`` (default 3x at >= 11,500 rpm) is projected through the
    masked ridge least squares of ``CurveBasis.transform``, relative to a fully
    observed curve. Rows with missing speeds get larger values.
    """
    mult = c.noise_multiplier() if mult is None else np.asarray(mult, np.float64)
    V, sw = basis.components_, basis.sqrt_w_
    if V is None or sw is None:
        raise RuntimeError("basis is not fitted")
    mask = np.asarray(mask, dtype=bool)

    def variance(m: np.ndarray) -> np.ndarray:
        m = m.astype(np.float64)
        G = np.einsum("kr,nr,jr->nkj", V, m, V) + basis.ridge * np.eye(V.shape[0])[None]
        mid = np.einsum("kr,nr,jr->nkj", V, m * (sw**2 * mult)[None, :], V)
        Gi = np.linalg.inv(G)
        return np.einsum("nkk->nk", Gi @ mid @ Gi)

    full = variance(np.ones((1, V.shape[1]), dtype=bool))
    return np.clip(variance(mask) / full, 0.1, 1e3)


def decode_prediction(basis: CurveBasis, pred: dict[str, np.ndarray], mean_z: np.ndarray,
                      std_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coefficient prediction -> residual curves: ``(mean, var_epistemic, var_aleatoric)``, each (N, R).

    ``mean_z``/``std_z`` are the per-speed target scaler. Aleatoric variance is
    mode noise plus truncation variance, times the high-rpm noise multiplier.
    """
    mean = mean_z + basis.inverse(pred["mean"]) * std_z
    epi = basis.inverse_var(pred["var"], truncation=False) * std_z**2
    ale = basis.inverse_var(pred["noise"], truncation=True) * c.noise_multiplier()[None, :] * std_z**2
    return mean, epi, ale
