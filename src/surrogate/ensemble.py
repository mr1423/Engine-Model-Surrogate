"""MLP ensemble challenger, fuel head and sanity gate (PLAN sections 7.4, 7.5).

The trunk never sees the row's real fuel: its fuel slot holds the E85 reference
descriptors, so the small fuel head is the only place fuel interacts. The head
output is zero for E85 rows by construction. The training loop is in ``train.py``.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import scoring
from src.surrogate import contracts as c
from src.surrogate.losses import LOGVAR_RANGE

FUEL_HIDDEN = 64
N_RPM_HARMONICS = 4


def _rpm_embedding(rpm: np.ndarray) -> torch.Tensor:
    u = (np.asarray(rpm, np.float64) - c.RPM_GRID[0]) / (c.RPM_GRID[-1] - c.RPM_GRID[0])
    cols = [u] + [f(math.pi * k * u) for k in range(1, N_RPM_HARMONICS + 1) for f in (np.sin, np.cos)]
    return torch.tensor(np.stack(cols, axis=1), dtype=torch.float32)


class SurrogateMLP(nn.Module):
    """One ensemble member (float32).

    Inputs: ``x_ctx`` (N, n_ctx) = scaled design, ``X_cat`` and features;
    ``x_calib`` (N, 7) scaled; ``x_fuel`` (N, 4) scaled; ``is_alt_fuel`` (N,) bool.
    Outputs are standardized residuals: ``z``, ``log_var``, ``aux`` each (N, 3, R)
    and ``coeff`` (N, 3, K).
    """

    def __init__(self, n_ctx: int, decode: np.ndarray, ref_fuel: np.ndarray,
                 cfg: c.TrainConfig = c.TrainConfig(), rpm: np.ndarray = c.RPM_GRID) -> None:
        super().__init__()
        decode_t = torch.as_tensor(np.asarray(decode), dtype=torch.float32)  # (T, K, R)
        n_t, k, r = decode_t.shape
        if n_t != len(c.PRIOR_TARGETS) or r != len(rpm):
            raise ValueError("decode must be (3, K, R)")
        self.shape = (n_t, k, r)
        self.register_buffer("decode", decode_t)
        self.register_buffer("ref_fuel", torch.as_tensor(np.asarray(ref_fuel), dtype=torch.float32).reshape(1, -1))
        self.register_buffer("rpm_emb", _rpm_embedding(rpm))
        width = cfg.hidden[0]
        n_cal = len(c.CALIB_COLS) + len(c.FUEL_COLS)
        self.ctx_in = nn.Linear(n_ctx, width)
        self.calib_in = nn.Linear(n_cal, width)  # "calibration trunk", frozen in early fine-tuning
        layers: list[nn.Module] = []
        prev = width
        for h in cfg.hidden[1:]:
            layers += [nn.Linear(prev, h), nn.SiLU()]
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.coeff_head = nn.Linear(prev, n_t * k)
        self.logvar_head = nn.Linear(prev, n_t * r)
        self.aux_head = nn.Linear(prev, len(c.AUX_TARGETS) * r)
        n_fuel_in = len(c.FUEL_COLS) + len(c.CALIB_COLS) + self.rpm_emb.shape[1]
        self.fuel_head = nn.Sequential(nn.Linear(n_fuel_in, FUEL_HIDDEN), nn.SiLU(),
                                       nn.Linear(FUEL_HIDDEN, FUEL_HIDDEN), nn.SiLU(),
                                       nn.Linear(FUEL_HIDDEN, n_t))
        nn.init.zeros_(self.fuel_head[-1].weight)
        nn.init.zeros_(self.fuel_head[-1].bias)

    def forward(self, x_ctx: torch.Tensor, x_calib: torch.Tensor, x_fuel: torch.Tensor,
                is_alt_fuel: torch.Tensor) -> dict[str, torch.Tensor]:
        n = x_ctx.shape[0]
        n_t, k, r = self.shape
        cal = torch.cat([x_calib, self.ref_fuel.expand(n, -1)], dim=1)
        h = self.trunk(torch.nn.functional.silu(self.ctx_in(x_ctx) + self.calib_in(cal)))
        coeff = self.coeff_head(h).view(n, n_t, k)
        z = torch.einsum("ntk,tkr->ntr", coeff, self.decode)
        per_row = torch.cat([x_fuel, x_calib], dim=1)[:, None, :].expand(n, r, -1)
        emb = self.rpm_emb[None, :, :].expand(n, -1, -1)
        delta = self.fuel_head(torch.cat([per_row, emb], dim=2)).transpose(1, 2)
        z = z + delta * is_alt_fuel.to(z.dtype)[:, None, None]
        return {"coeff": coeff, "z": z,
                "log_var": self.logvar_head(h).view(n, n_t, r).clamp(*LOGVAR_RANGE),
                "aux": self.aux_head(h).view(n, len(c.AUX_TARGETS), r)}


def set_calibration_trunk_frozen(model: SurrogateMLP, frozen: bool) -> None:
    for p in model.calib_in.parameters():
        p.requires_grad_(not frozen)


def build_ensemble(n_ctx: int, decode: np.ndarray, ref_fuel: np.ndarray,
                   cfg: c.TrainConfig = c.TrainConfig()) -> list[SurrogateMLP]:
    """``cfg.ensemble_size`` members with distinct, reproducible initialisations."""
    members = []
    for i in range(cfg.ensemble_size):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed + i)
            members.append(SurrogateMLP(n_ctx, decode, ref_fuel, cfg))
    return members


def row_weights(mesh_mm: np.ndarray, fuel: np.ndarray, cfg: c.TrainConfig = c.TrainConfig()) -> np.ndarray:
    """Pretraining weights: 5 mm rows 1; total 25 mm E85 = ratio x total 5 mm;
    total E10 = ``e10_weight_fraction`` x total 25 mm, never above 5 mm row weight."""
    mesh_mm, fuel = np.asarray(mesh_mm), np.asarray(fuel).astype(str)
    e10 = fuel == "E10"
    is5 = (mesh_mm == 5) & ~e10
    is25 = (mesh_mm == 25) & ~e10
    w = np.zeros(mesh_mm.shape, np.float64)
    w[is5] = 1.0
    total5 = float(is5.sum()) or 1.0
    if is25.any():
        w[is25] = cfg.weight_25mm_to_5mm * total5 / is25.sum()
    if e10.any():
        total25 = float(w[is25].sum()) or total5
        w[e10] = min(1.0, cfg.e10_weight_fraction * total25 / e10.sum())
    return w


def bootstrap_weights(group_ids: np.ndarray, seed: int) -> np.ndarray:
    """Per-row multiplicity from resampling whole ``group_id``s with replacement."""
    groups, inverse = np.unique(np.asarray(group_ids).astype(str), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.bincount(rng.integers(0, groups.size, groups.size), minlength=groups.size)
    return counts[inverse.reshape(-1)].astype(np.float64)


def aggregate_members(means: np.ndarray, ale_vars: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(M, ...)`` member means and variances -> ``(mean, var_epistemic, var_aleatoric)``."""
    means, ale_vars = np.asarray(means, np.float64), np.asarray(ale_vars, np.float64)
    return means.mean(0), means.var(0), ale_vars.mean(0)


def method_b_kw(power_kw: np.ndarray, rpm: np.ndarray = c.RPM_GRID) -> np.ndarray:
    """Method B (``method_b_raw``) per curve (N,); NaN speeds are skipped."""
    return np.array([scoring.score_curve(rpm, row)["method_b_raw"] for row in np.atleast_2d(power_kw)],
                    dtype=np.float64)


def disagreement(gp_power_kw: np.ndarray, mlp_power_kw: np.ndarray,
                 rpm: np.ndarray = c.RPM_GRID) -> tuple[np.ndarray, np.ndarray]:
    """``|MethodB(GP) - MethodB(MLP)|`` (N,) and the flag above ``DISAGREEMENT_KW``."""
    d = np.abs(method_b_kw(gp_power_kw, rpm) - method_b_kw(mlp_power_kw, rpm))
    return d, d > c.DISAGREEMENT_KW


class MethodBSanity:
    """LightGBM regressor for Method B directly from inputs (independent sanity check)."""

    PARAMS = {"objective": "huber", "alpha": 0.3, "learning_rate": 0.03, "num_leaves": 15,
              "min_data_in_leaf": 3, "lambda_l2": 0.1, "verbosity": -1, "deterministic": True,
              "force_row_wise": True, "num_threads": 4}

    def __init__(self, rounds: int = 1500) -> None:
        self.rounds = rounds
        self.booster = None

    @staticmethod
    def features(X_design: np.ndarray, X_cat: np.ndarray, X_calib: np.ndarray, X_fuel: np.ndarray) -> np.ndarray:
        return np.concatenate([X_design, X_cat, X_calib, X_fuel], axis=1).astype(np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None,
            seed: int = c.TrainConfig.seed) -> "MethodBSanity":
        """Rows with non-finite ``y`` are dropped. The caller passes training groups only."""
        import lightgbm as lgb

        y = np.asarray(y, np.float64)
        keep = np.isfinite(y)
        if keep.sum() < 10:
            raise ValueError("need at least 10 finite Method B targets")
        data = lgb.Dataset(X[keep], y[keep], weight=None if weight is None else weight[keep])
        self.booster = lgb.train({**self.PARAMS, "seed": seed}, data, num_boost_round=self.rounds)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("MethodBSanity is not fitted")
        return np.asarray(self.booster.predict(X), dtype=np.float64)

    def save(self, path: str | Path) -> Path:
        if self.booster is None:
            raise RuntimeError("MethodBSanity is not fitted")
        out = Path(path)
        out.write_text(self.booster.model_to_string(), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "MethodBSanity":
        import lightgbm as lgb

        obj = cls()
        obj.booster = lgb.Booster(model_str=Path(path).read_text(encoding="utf-8"))
        return obj
