"""Shared contract for the surrogate (PLAN.md sections 2 to 5, 7).

Frozen after T-03. Changes go through Claude and are recorded in TASKS.md.
Everything here is constants, pure helpers and dataclasses: no I/O, no torch.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Speed grid and weights (PLAN section 5)
# ---------------------------------------------------------------------------
RPM_GRID: np.ndarray = np.arange(4000, 13501, 250, dtype=np.float64)  # 39 speeds
N_RPM: int = RPM_GRID.size
assert N_RPM == 39

# (lo, hi, weight), inclusive bounds, ordered and covering the grid exactly once.
RPM_WEIGHT_BANDS: tuple[tuple[float, float, float], ...] = (
    (4000.0, 6750.0, 0.12),
    (7000.0, 10500.0, 1.0),
    (10750.0, 12000.0, 0.5),
    (12250.0, 13500.0, 0.12),
)

GATE1_BAND: tuple[float, float] = (7000.0, 10500.0)
GATE1_RMSE_KW: float = 0.15
HIGH_BAND_REPORT: tuple[float, float] = (10750.0, 12500.0)
PHYSICS_BAND: tuple[float, float] = (7000.0, 12000.0)  # eta band, disagreement, conformal score

HIGH_RPM_NOISE_THRESHOLD: float = 11500.0
HIGH_RPM_NOISE_MULTIPLIER: float = 3.0


def rpm_weights(rpm: np.ndarray = RPM_GRID) -> np.ndarray:
    """Loss / SVD weight per speed. Raises if a speed falls outside every band."""
    rpm = np.asarray(rpm, dtype=np.float64)
    w = np.full(rpm.shape, np.nan)
    for lo, hi, wt in RPM_WEIGHT_BANDS:
        w[(rpm >= lo) & (rpm <= hi)] = wt
    if np.isnan(w).any():
        raise ValueError(f"speeds outside weight bands: {rpm[np.isnan(w)].tolist()}")
    return w


def noise_multiplier(rpm: np.ndarray = RPM_GRID) -> np.ndarray:
    """Observation-noise variance multiplier (3x at >= 11,500 rpm). Separate from weights."""
    rpm = np.asarray(rpm, dtype=np.float64)
    return np.where(rpm >= HIGH_RPM_NOISE_THRESHOLD, HIGH_RPM_NOISE_MULTIPLIER, 1.0)


def band_mask(lo: float, hi: float, rpm: np.ndarray = RPM_GRID) -> np.ndarray:
    rpm = np.asarray(rpm, dtype=np.float64)
    return (rpm >= lo) & (rpm <= hi)


# ---------------------------------------------------------------------------
# Columns (source: data/ovc26_curves_wide.parquet)
# ---------------------------------------------------------------------------
DESIGN_COLS: tuple[str, ...] = ("L_RUN", "D_RUN", "PLEN_VOL", "L_PRI", "L_TAP")
DESIGN_UNITS: dict[str, str] = {
    "L_RUN": "mm", "D_RUN": "mm", "PLEN_VOL": "L", "L_PRI": "mm", "L_TAP": "mm",
}
# Parquet stores PLEN_VOL in mm^3; X_design carries litres.
PLEN_VOL_MM3_PER_L: float = 1.0e6

CAT_COLS: tuple[str, ...] = ("plenum_B", "h40", "fidelity_25")
CALIB_COLS: tuple[str, ...] = ("s_fric", "bdur_mult", "ca50", "cf_fwd", "cf_rev", "w_open", "K_INTAKE")

# Model target name -> wide-parquet curve column.
PRIOR_TARGETS: tuple[str, ...] = ("torque_nm", "air_kgh", "pcp_bar")
AUX_TARGETS: tuple[str, ...] = ("volef1", "volef2", "pmep_bar")
TARGET_SOURCE: dict[str, str] = {
    "torque_nm": "TORQSI",
    "air_kgh": "AIRKGH",
    "pcp_bar": "PMAX_MAX",
    "volef1": "VOLEF1",
    "volef2": "VOLEF2",
    "pmep_bar": "PMEPSI",
}
ALL_TARGETS: tuple[str, ...] = PRIOR_TARGETS + AUX_TARGETS

FUEL_COLS: tuple[str, ...] = ("ethanol_mass_frac", "lambda", "lhv_mj_per_kg", "stoich_afr")

FEATURE_NAMES: tuple[str, ...] = (
    "I_int", "f_H", "N_H", "N_QW3", "N_QW4", "dL_end",
    "phi_entry", "phi_bell", "m_dot_choke", "N_exh_scav", "pi_plen",
)

FIDELITIES: tuple[int, int] = (25, 5)  # low, high (mm)
TRUTH_MESH_MM: int = 5

# Source paths (read-only). Loaders (data.py) own the reading; these only fix where.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_WIDE: Path = PROJECT_ROOT / "data" / "ovc26_curves_wide.parquet"
ENGINE_MODEL_ROOT: Path = Path(r"M:\Documents\Engine Model")
RC6_RESULTS_CSV: Path = (ENGINE_MODEL_ROOT / "Results" / "Calibration steps"
                         / "2026-11-30 RC6 Knock model check on IFR03 D1 (Douaud-Eyzat, E85 and E10), "
                           "OVC26-lock RC1-D base, 25 mm mesh" / "RC6 all cases.csv")
RC6_VARIANTS_CSV: Path = (ENGINE_MODEL_ROOT / "2 Calibration steps"
                          / "2026-11-30 RC6 Knock model check on IFR03 D1 (Douaud-Eyzat, E85 and E10), "
                            "OVC26-lock RC1-D base, 25 mm mesh" / "RC6 study variants.csv")
FUELS_CONFIG: Path = PROJECT_ROOT / "config" / "fuels.json"

# ---------------------------------------------------------------------------
# Identifiers (PLAN section 2)
# ---------------------------------------------------------------------------
ID_COLS: tuple[str, ...] = (
    "curve_id", "geom_id", "group_id", "dataset", "mesh_mm", "plenum_variant", "calib_bound", "fuel",
)
# Fuel is deliberately NOT in geom_id / group_id: a held-out design is held out for both fuels.
GEOM_ID_COLS: tuple[str, ...] = ("L_RUN", "D_RUN", "PLEN_VOL", "L_PRI", "L_TAP", "plenum_variant")
GROUP_ID_COLS: tuple[str, ...] = ("L_RUN", "D_RUN", "PLEN_VOL", "L_PRI", "L_TAP")


def _id_hash(df: pd.DataFrame, cols: tuple[str, ...], prefix: str) -> pd.Series:
    """Deterministic id from rounded values. Numbers rounded to 3 dp so float noise cannot split a design."""
    def key(row: pd.Series) -> str:
        parts = []
        for c in cols:
            v = row[c]
            parts.append(f"{c}={float(v):.3f}" if isinstance(v, (int, float, np.number)) else f"{c}={v}")
        return prefix + hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"missing id columns: {missing}")
    return df.apply(key, axis=1)


def make_geom_id(df: pd.DataFrame) -> pd.Series:
    """Geometry incl. plenum topology. Use on the wide parquet (PLEN_VOL in mm^3) or any frame with GEOM_ID_COLS."""
    return _id_hash(df, GEOM_ID_COLS, "g_")


def make_group_id(df: pd.DataFrame) -> pd.Series:
    """Geometry without plenum topology: 1J and 5J share it. All splits group on this."""
    return _id_hash(df, GROUP_ID_COLS, "grp_")


# ---------------------------------------------------------------------------
# Input scaling bounds (PLAN section 4). Fixed, never fitted on data.
# Design: covers Layer 2 ranges and the observed 5 mm support with margin.
# Calibration: RC4B/RC4C LHS ranges (observed min/max rounded outward).
# These are SCALING bounds, not feasibility masks (those belong to 05, Milestone 2).
# ---------------------------------------------------------------------------
INPUT_BOUNDS: dict[str, tuple[float, float]] = {
    "L_RUN": (180.0, 330.0),
    "D_RUN": (40.0, 60.0),
    "PLEN_VOL": (0.8, 3.2),
    "L_PRI": (200.0, 300.0),
    "L_TAP": (20.0, 80.0),
    "s_fric": (-0.6, 1.0),
    "bdur_mult": (1.0, 1.35),
    "ca50": (6.0, 14.0),
    "cf_fwd": (0.6, 1.0),
    "cf_rev": (0.6, 1.0),
    "w_open": (1.0, 2.0),
    "K_INTAKE": (0.0, 2.5),
    # Fuel descriptors (PLAN section 3). Span E0..E100 at rich-to-stoich full load.
    "ethanol_mass_frac": (0.0, 1.0),
    "lambda": (0.75, 1.05),
    "lhv_mj_per_kg": (26.0, 44.0),
    "stoich_afr": (8.9, 14.8),
}

# Observed 5 mm training support (train_eligible, 3 Dec 2026). Used for the extrapolation flag.
SUPPORT_5MM: dict[str, tuple[float, float]] = {
    "L_RUN": (215.0, 295.0),
    "D_RUN": (45.0, 56.0),
    "PLEN_VOL": (0.8, 2.6),
    "L_PRI": (230.0, 230.0),  # 270 exists at one geometry only: treated as unsupported
    "L_TAP": (27.0, 65.0),
}

# ---------------------------------------------------------------------------
# Physical constants and bounds (PLAN sections 6, 7.5)
# ---------------------------------------------------------------------------
GAMMA_AIR: float = 1.4
R_AIR: float = 287.0          # J/(kg K)
P_AMB_PA: float = 97850.0     # OVC26 dry
T_AMB_K: float = 293.15
CD_THR: float = 0.92
D_THR_MM: float = 19.0
D_STUB_MM: float = 38.8
END_CORRECTION_FACTOR: float = 0.30  # dL_end = 0.30 * D_STUB
VD_CM3: float = 399.0
N_CYL: int = 2


def choke_mass_flow_kgh(cd: float = CD_THR, d_mm: float = D_THR_MM,
                        p0: float = P_AMB_PA, t0: float = T_AMB_K) -> float:
    """Isentropic sonic choke flow through the restrictor, kg/h."""
    g = GAMMA_AIR
    area = math.pi * (d_mm / 1000.0) ** 2 / 4.0
    flux = math.sqrt(g / (R_AIR * t0)) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
    return cd * area * p0 * flux * 3600.0


M_DOT_CHOKE_KGH: float = choke_mass_flow_kgh()  # 216.9115 kg/h (matches tests/e2e/conftest.py)
CHOKE_FRACTION: float = 0.995

# ---------------------------------------------------------------------------
# Fuels (PLAN sections 1.2, 3, 7.3). Physical descriptors, not categories.
# E85: WAVE built-in E85.fue (0.85 ethanol + 0.15 indolene by mass). Stoich 9.7879 is
#   WAVE's own value (AFR / LAMBDA on all train_eligible rows, zero spread). The .fue has
#   no LHV field: 0.85 * 26.8 + 0.15 * 43.19 = 29.26 MJ/kg, with indolene 43.19 backed out
#   of the E10 LHV below. eta check on 5 mm data, 7-12k rpm: [0.268, 0.345], 0 % outside band;
#   25 mm: 1.6 % below 0.24, so L_eta applies to 5 mm E85 predictions only.
# E10: Engine Model 4 ECU tuning simulations/Fuels/E10.fue (EN228, 0.1059 ethanol by mass).
#   LHV 41.45 MJ/kg and stoich ~14.0 from project docs (11 and 13 Nov 2026 give 14.01 and
#   13.96; 14.0 used, 0.4 % uncertainty). RC6 AFR schedule 11.908 to 12.189 (speed dependent).
# ---------------------------------------------------------------------------
FUELS: dict[str, dict[str, Any]] = {
    "E85": {"ethanol_mass_frac": 0.85, "lhv_mj_per_kg": 29.26, "stoich_afr": 9.7879,
            "afr_nominal": 8.5, "wave_fuel": "E85.fue (built-in)", "validated": True},
    "E10": {"ethanol_mass_frac": 0.1059, "lhv_mj_per_kg": 41.45, "stoich_afr": 14.0,
            "afr_nominal": 12.189, "wave_fuel": "E10.fue (project)", "validated": False},
}
FUEL_NAMES: tuple[str, ...] = tuple(FUELS)

AFR_E85: float = FUELS["E85"]["afr_nominal"]
LHV_E85_J_PER_KG: float = FUELS["E85"]["lhv_mj_per_kg"] * 1e6
ETA_BRAKE_BAND: tuple[float, float] = (0.24, 0.39)


def fuel_descriptors(fuel: str, afr: float | np.ndarray, fuels: dict[str, dict[str, Any]] = FUELS) -> np.ndarray:
    """X_fuel rows for one fuel.

    Parameters
    ----------
    fuel : name in ``fuels``.
    afr : scalar or 1-D array of air-fuel ratios (one per curve; use the curve mean for a schedule).
    fuels : descriptor table, default ``FUELS``.

    Returns
    -------
    (N, 4) float64 array with columns ``FUEL_COLS``.
    """
    if fuel not in fuels:
        raise KeyError(f"unknown fuel {fuel!r}; known: {sorted(fuels)}")
    afr_arr = np.atleast_1d(np.asarray(afr, dtype=np.float64))
    if afr_arr.ndim != 1:
        raise ValueError("afr must be scalar or 1-D")
    if not (np.isfinite(afr_arr).all() and (afr_arr > 0).all()):
        raise ValueError("afr must be finite and > 0")
    p = fuels[fuel]
    n = afr_arr.size
    out = np.empty((n, len(FUEL_COLS)), dtype=np.float64)
    out[:, 0] = p["ethanol_mass_frac"]
    out[:, 1] = afr_arr / p["stoich_afr"]
    out[:, 2] = p["lhv_mj_per_kg"]
    out[:, 3] = p["stoich_afr"]
    return out

PCP_LIMIT_BAR: float = 75.0
PCP_RISK_PROB: float = 0.05
DISAGREEMENT_KW: float = 0.12

SVD_K: int = 8
SVD_MIN_ENERGY: float = 0.9996
CONFORMAL_ALPHA: float = 0.05
COVERAGE_TARGET: tuple[float, float] = (0.92, 0.98)


def brake_efficiency(power_kw: np.ndarray, air_kgh: np.ndarray, afr: float | np.ndarray = AFR_E85,
                     lhv: float | np.ndarray = LHV_E85_J_PER_KG) -> np.ndarray:
    """eta = P / (m_fuel * LHV), m_fuel = air / AFR. ``lhv`` in J/kg; pass the curve's own fuel values."""
    fuel_kgs = np.asarray(air_kgh, dtype=np.float64) / 3600.0 / afr
    return np.asarray(power_kw, dtype=np.float64) * 1000.0 / (fuel_kgs * lhv)


# ---------------------------------------------------------------------------
# Dataclasses (PLAN section 3)
# ---------------------------------------------------------------------------
@dataclass
class CurveSet:
    """N curves on RPM_GRID. Arrays float64; masked targets are NaN.

    ``mask[t]`` is per target: RC6 has torque and PCP but no airflow, and covers 7-12k rpm only.
    A target absent for a whole source is all-False in its mask, never imputed.
    """
    ids: pd.DataFrame                  # ID_COLS
    X_design: np.ndarray               # (N, 5) DESIGN_COLS, PLEN_VOL in litres
    X_cat: np.ndarray                  # (N, 3) CAT_COLS in {0, 1}
    X_calib: np.ndarray                # (N, 7) CALIB_COLS
    X_fuel: np.ndarray                 # (N, 4) FUEL_COLS
    Y: dict[str, np.ndarray]           # ALL_TARGETS -> (N, R)
    mask: dict[str, np.ndarray]        # ALL_TARGETS -> (N, R) bool, True = converged, simulated, present
    rpm: np.ndarray = field(default_factory=lambda: RPM_GRID.copy())

    def __len__(self) -> int:
        return int(self.X_design.shape[0])

    def validate(self) -> None:
        n, r = len(self), self.rpm.size
        if missing := set(ID_COLS) - set(self.ids.columns):
            raise ValueError(f"ids missing {sorted(missing)}")
        if len(self.ids) != n:
            raise ValueError("ids length != N")
        if not set(self.ids["fuel"]) <= set(FUEL_NAMES):
            raise ValueError(f"unknown fuels {set(self.ids['fuel']) - set(FUEL_NAMES)}")
        for name, arr, cols in (("X_design", self.X_design, len(DESIGN_COLS)),
                                ("X_cat", self.X_cat, len(CAT_COLS)),
                                ("X_calib", self.X_calib, len(CALIB_COLS)),
                                ("X_fuel", self.X_fuel, len(FUEL_COLS))):
            if arr.shape != (n, cols):
                raise ValueError(f"{name} shape {arr.shape} != {(n, cols)}")
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} has non-finite values")
        if not np.isin(self.X_cat, (0.0, 1.0)).all():
            raise ValueError("X_cat must be 0/1")
        if not np.array_equal(self.X_cat[:, 2] == 1.0, self.ids["mesh_mm"].to_numpy() == 25):
            raise ValueError("fidelity_25 flag disagrees with ids.mesh_mm")
        if missing := set(ALL_TARGETS) - set(self.Y):
            raise ValueError(f"Y missing {sorted(missing)}")
        if set(self.mask) != set(self.Y):
            raise ValueError("mask keys must equal Y keys")
        for t, arr in self.Y.items():
            m = self.mask[t]
            if arr.shape != (n, r) or m.shape != (n, r) or m.dtype != bool:
                raise ValueError(f"Y/mask[{t}] must be (N, R), mask bool")
            if not np.isfinite(arr[m]).all():
                raise ValueError(f"Y[{t}] non-finite where mask is True")
            if not np.isnan(arr[~m]).all():
                raise ValueError(f"Y[{t}] must be NaN where mask is False")

    def subset(self, idx: np.ndarray) -> "CurveSet":
        idx = np.asarray(idx)
        return CurveSet(
            ids=self.ids.iloc[idx].reset_index(drop=True),
            X_design=self.X_design[idx], X_cat=self.X_cat[idx], X_calib=self.X_calib[idx],
            X_fuel=self.X_fuel[idx],
            Y={k: v[idx] for k, v in self.Y.items()},
            mask={k: v[idx] for k, v in self.mask.items()},
            rpm=self.rpm.copy(),
        )


@dataclass(frozen=True)
class Fold:
    """Row indices into one CurveSet. Held groups are absent from train at both fidelities."""
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    held_groups: tuple[str, ...]


@dataclass
class Prediction:
    """Per-target curves (N, R). Power is derived from torque, never predicted directly."""
    mean: dict[str, np.ndarray]
    var_epistemic: dict[str, np.ndarray]
    var_aleatoric: dict[str, np.ndarray]
    power_kw: np.ndarray               # brake_power_kw(mean["torque_nm"], rpm)
    power_var_kw: np.ndarray           # total predictive variance of power
    pi_lower_kw: np.ndarray | None     # None when full_uq=False
    pi_upper_kw: np.ndarray | None
    mahalanobis_d: np.ndarray          # (N,)
    extrapolated: np.ndarray           # (N,) bool
    p_pcp_ge_75bar: np.ndarray | None  # (N,)
    fuel_validated: np.ndarray         # (N,) bool: False for any fuel without a passed Gate 1 (E10 for now)
    extra: dict[str, Any] = field(default_factory=dict)  # gp_* / mlp_* / lgbm_* columns for the CLI


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 20261203
    svd_k: int = SVD_K
    # Multi-fidelity GP (PLAN 7.2)
    rho_prior_mean: float = 1.0
    rho_prior_sd: float = 0.25
    gp_jitter: tuple[float, float] = (1e-6, 1e-3)
    gp_noise_floor: float = 1e-6
    gp_iters: int = 300
    gp_lr: float = 0.05
    # MLP ensemble (PLAN 7.3)
    ensemble_size: int = 5
    hidden: tuple[int, ...] = (192, 192, 192, 192)
    activation: str = "SiLU"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 3000
    patience: int = 200
    grad_clip: float = 1.0
    weight_25mm_to_5mm: float = 1.0   # total 25 mm weight / total 5 mm weight in pretraining
    e10_weight_fraction: float = 0.1  # total E10 weight as a fraction of total 25 mm weight
    finetune_frozen_fraction: float = 0.5
    # Loss weights (PLAN 7.5)
    lambda_aux: float = 0.1
    lambda_slope: float = 0.1
    lambda_choke: float = 10.0
    lambda_eta: float = 1.0
    # Uncertainty (PLAN 7.6)
    conformal_alpha: float = CONFORMAL_ALPHA
    conformal_folds: int = 5
    inner_val_fraction: float = 0.2
