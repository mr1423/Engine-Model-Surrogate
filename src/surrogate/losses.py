"""Training losses with physics penalties (PLAN section 7.6).

Masked targets may be NaN; they are replaced before any arithmetic so that no
NaN can reach a gradient. Penalties act on physical units (air kg/h, power kW).
"""
from __future__ import annotations

import math

import torch

from src.surrogate import contracts as c

LOGVAR_RANGE: tuple[float, float] = (-14.0, 10.0)


def masked_weighted_mean(values: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """sum(w * v) / sum(w) over masked points; a graph-connected zero if nothing is selected."""
    w = torch.where(mask, weight.expand_as(values), torch.zeros_like(values))
    v = torch.where(mask, values, torch.zeros_like(values))
    return (w * v).sum() / w.sum().clamp_min(torch.finfo(values.dtype).tiny)


def _fill(target: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, target, pred.detach())


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                 w: torch.Tensor, noise_mult: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted Gaussian NLL over (N, R). ``noise_mult`` scales variance (3x at high rpm)."""
    log_var = log_var.clamp(*LOGVAR_RANGE)
    if noise_mult is not None:
        log_var = log_var + torch.log(noise_mult)
    err = mean - _fill(target, mean, mask)
    nll = 0.5 * (log_var + err**2 * torch.exp(-log_var) + math.log(2.0 * math.pi))
    return masked_weighted_mean(nll, mask, w)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Auxiliary-head loss."""
    return masked_weighted_mean((pred - _fill(target, pred, mask)) ** 2, mask, w)


def slope_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Squared error of first differences along rpm, only where both neighbours are observed."""
    t = _fill(target, pred, mask)
    err = (torch.diff(pred, dim=-1) - torch.diff(t, dim=-1)) ** 2
    both = mask[..., 1:] & mask[..., :-1]
    w_full = w.expand_as(pred)
    return masked_weighted_mean(err, both, 0.5 * (w_full[..., 1:] + w_full[..., :-1]))


def choke_loss(air_kgh: torch.Tensor, m_dot_choke_kgh: float | torch.Tensor = c.M_DOT_CHOKE_KGH) -> torch.Tensor:
    """Mean squared excess above ``CHOKE_FRACTION * m_dot_choke``."""
    return torch.relu(air_kgh - c.CHOKE_FRACTION * m_dot_choke_kgh).pow(2).mean()


def power_from_torque(torque_nm: torch.Tensor, rpm: torch.Tensor) -> torch.Tensor:
    """P_kW = torque * 2 pi rpm / 60000."""
    return torque_nm * rpm * (2.0 * math.pi / 60000.0)


def eta_loss(power_kw: torch.Tensor, air_kgh: torch.Tensor, rpm: torch.Tensor, row_mask: torch.Tensor,
             afr: float | torch.Tensor = c.AFR_E85, lhv: float | torch.Tensor = c.LHV_E85_J_PER_KG) -> torch.Tensor:
    """Brake-efficiency band penalty, 7,000 to 12,000 rpm, on the rows in ``row_mask`` (5 mm E85)."""
    fuel_kgs = air_kgh.clamp_min(1.0) / 3600.0 / afr
    eta = power_kw * 1000.0 / (fuel_kgs * lhv)
    lo, hi = c.ETA_BRAKE_BAND
    pen = torch.relu(lo - eta) ** 2 + torch.relu(eta - hi) ** 2
    band = (rpm >= c.PHYSICS_BAND[0]) & (rpm <= c.PHYSICS_BAND[1])
    mask = row_mask[:, None] & band[None, :]
    return masked_weighted_mean(pen, mask, torch.ones_like(pen))


def positivity_loss(air_kgh: torch.Tensor, pcp_bar: torch.Tensor) -> torch.Tensor:
    return torch.relu(-air_kgh).pow(2).mean() + torch.relu(-pcp_bar).pow(2).mean()


def total_loss(terms: dict[str, torch.Tensor], cfg: c.TrainConfig = c.TrainConfig()) -> torch.Tensor:
    """``nll + 0.1 aux + 0.1 slope + 10 choke + 1 eta + positivity``. Missing terms count as zero.

    Raises ``FloatingPointError`` if any term is non-finite (PLAN 7.8: abort, never skip).
    """
    weights = {"nll": 1.0, "aux": cfg.lambda_aux, "slope": cfg.lambda_slope,
               "choke": cfg.lambda_choke, "eta": cfg.lambda_eta, "positivity": 1.0}
    if unknown := set(terms) - set(weights):
        raise KeyError(f"unknown loss terms {sorted(unknown)}")
    if "nll" not in terms:
        raise KeyError("nll term is required")
    for name, value in terms.items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"non-finite loss term {name!r}")
    return sum(weights[n] * v for n, v in terms.items())
