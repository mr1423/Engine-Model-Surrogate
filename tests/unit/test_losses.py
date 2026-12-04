"""Unit tests for ``src.surrogate.losses`` (TASKS.md T-13, PLAN section 7.6)."""
from __future__ import annotations

import math

import pytest
import torch

from src.surrogate import contracts as C
from src.surrogate.losses import (
    choke_loss,
    eta_loss,
    gaussian_nll,
    masked_mse,
    positivity_loss,
    power_from_torque,
    slope_loss,
    total_loss,
)


def test_power_from_torque_identity() -> None:
    torque = torch.tensor([[20.0, 25.0], [30.0, 35.0]], dtype=torch.float64)
    rpm = torch.tensor([[7000.0, 10000.0], [7000.0, 10000.0]], dtype=torch.float64)
    expected = torque * 2.0 * math.pi * rpm / 60000.0
    assert torch.allclose(power_from_torque(torque, rpm), expected, atol=1e-9, rtol=0.0)


def test_physics_losses_zero_inside_bounds_and_positive_outside() -> None:
    # Choke loss: <= CHOKE_FRACTION * M_DOT_CHOKE_KGH -> 0, above -> > 0
    air_ok = torch.full((2, 4), 0.9 * C.CHOKE_FRACTION * C.M_DOT_CHOKE_KGH, dtype=torch.float64)
    assert float(choke_loss(air_ok)) == 0.0
    air_over = torch.full((2, 4), C.M_DOT_CHOKE_KGH + 5.0, dtype=torch.float64)
    assert float(choke_loss(air_over)) > 0.0

    # Positivity loss: >= 0 -> 0, negative -> > 0
    pcp_ok = torch.full((2, 4), 50.0, dtype=torch.float64)
    assert float(positivity_loss(air_ok, pcp_ok)) == 0.0
    assert float(positivity_loss(torch.tensor([[-1.0]], dtype=torch.float64), pcp_ok[:1, :1])) > 0.0
    assert float(positivity_loss(air_ok[:1, :1], torch.tensor([[-0.5]], dtype=torch.float64))) > 0.0

    # Eta loss: inside ETA_BRAKE_BAND (0.24..0.39) in 7000..12000 rpm -> 0
    rpm = torch.tensor(C.RPM_GRID, dtype=torch.float64)
    air = torch.full((2, C.N_RPM), 120.0, dtype=torch.float64)
    fuel_kgs = air / 3600.0 / C.AFR_E85
    # Choose power_kw giving eta = 0.30 everywhere
    power_ok = 0.30 * fuel_kgs * C.LHV_E85_J_PER_KG / 1000.0
    row_mask = torch.tensor([True, True], dtype=torch.bool)
    assert float(eta_loss(power_ok, air, rpm, row_mask)) == 0.0

    # Outside band (eta = 0.15 < 0.24) -> > 0
    power_low = 0.15 * fuel_kgs * C.LHV_E85_J_PER_KG / 1000.0
    assert float(eta_loss(power_low, air, rpm, row_mask)) > 0.0

    # Outside band but row_mask is all False -> 0
    assert float(eta_loss(power_low, air, rpm, torch.tensor([False, False]))) == 0.0


def test_masked_losses_nan_safe_and_finite_gradients() -> None:
    mean = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64, requires_grad=True)
    log_var = torch.zeros_like(mean, requires_grad=True)
    target = torch.tensor([[1.1, float("nan"), 2.9], [4.2, 5.0, float("inf")]], dtype=torch.float64)
    mask = torch.tensor([[True, False, True], [True, True, False]], dtype=torch.bool)
    w = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float64)
    noise_mult = torch.tensor([1.0, 1.0, 3.0], dtype=torch.float64)

    nll = gaussian_nll(mean, log_var, target, mask, w, noise_mult=noise_mult)
    mse = masked_mse(mean, target, mask, w)
    slp = slope_loss(mean, target, mask, w)
    loss = total_loss({"nll": nll, "aux": mse, "slope": slp})

    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(mean.grad).all()
    assert torch.isfinite(log_var.grad).all()


def test_total_loss_aborts_on_non_finite() -> None:
    with pytest.raises(FloatingPointError):
        total_loss({"nll": torch.tensor(float("nan"), dtype=torch.float64)})
    with pytest.raises(KeyError):
        total_loss({"aux": torch.tensor(1.0, dtype=torch.float64)})
