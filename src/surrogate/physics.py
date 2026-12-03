"""Nondimensional physics features and zero-parameter analytical prior (PLAN section 6).

Nothing here is fitted to data: constants are textbook values (Heywood, Blair,
Engelman, Idelchik). Input frames use the data-file units: lengths and diameters
in mm, ``PLEN_VOL`` in mm^3, ``P_AMB`` in bar, ``T_AMB`` in K. Fuel is read from
descriptor columns, a ``fuel`` column or ``AFR``; absent means E85.
All row operations are independent (no cross-row statistics).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.scoring import brake_power_kw
from src.surrogate import contracts as c

REQUIRED_COLS: tuple[str, ...] = ("L_RUN", "D_RUN", "PLEN_VOL", "L_PRI")
DEFAULTS: dict[str, float] = {
    "L_TAP": 65.0, "BELL_R": 0.25, "CD_THR": c.CD_THR,
    "P_AMB": c.P_AMB_PA / 1e5, "T_AMB": c.T_AMB_K,
}

IN_PORT_L_MM = 88.0
EX_PORT_L_MM = 92.0
VD_CYL_M3 = c.VD_CM3 / c.N_CYL * 1e-6
VD_M3 = c.VD_CM3 * 1e-6
COMPRESSION_RATIO = 11.5
V_CYL_EFF_M3 = VD_CYL_M3 * (0.5 + 1.0 / (COMPRESSION_RATIO - 1.0))  # Engelman mean cylinder volume
ENGELMAN_K = 2.1
A_EXH = 550.0            # m/s, mean exhaust sound speed
EXH_TUNING_DEG = 120.0   # crank angle available for the reflected wave
ETA_INDICATED = 0.38
PLEN_VOL_MIN_MM3 = 1.0e4  # smaller values almost certainly mean litres were passed


def _column(df: pd.DataFrame, name: str) -> np.ndarray:
    """Column as float array, filled from DEFAULTS where absent or NaN."""
    if name not in df.columns:
        if name not in DEFAULTS:
            raise ValueError(f"missing required column {name!r}")
        return np.full(len(df), DEFAULTS[name], dtype=np.float64)
    arr = df[name].to_numpy(dtype=np.float64, copy=True)
    if name in DEFAULTS:
        arr[np.isnan(arr)] = DEFAULTS[name]
    return arr


def _geometry(df: pd.DataFrame) -> dict[str, np.ndarray]:
    g = {name: _column(df, name) for name in (*REQUIRED_COLS, *DEFAULTS)}
    for name, arr in g.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} has non-finite values")
        if name == "BELL_R":
            if (arr < 0).any():
                raise ValueError("BELL_R must be >= 0")
        elif name == "L_TAP":
            if (arr < 0).any():
                raise ValueError("L_TAP must be >= 0")
        elif (arr <= 0).any():
            raise ValueError(f"{name} must be > 0")
    if (g["PLEN_VOL"] < PLEN_VOL_MIN_MM3).any():
        raise ValueError("PLEN_VOL must be in mm^3 (got a value below 1e4)")
    return g


def fuel_properties(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-row ``ethanol``, ``lhv`` (J/kg) and ``afr`` from descriptors, fuel name or AFR."""
    n = len(df)
    if all(col in df.columns for col in c.FUEL_COLS):
        ethanol = df["ethanol_mass_frac"].to_numpy(np.float64)
        lhv = df["lhv_mj_per_kg"].to_numpy(np.float64) * 1e6
        afr = df["lambda"].to_numpy(np.float64) * df["stoich_afr"].to_numpy(np.float64)
    else:
        names = df["fuel"].astype(str).to_numpy() if "fuel" in df.columns else np.full(n, "E85")
        if unknown := set(names) - set(c.FUELS):
            raise ValueError(f"unknown fuels {sorted(unknown)}")
        ethanol = np.array([c.FUELS[f]["ethanol_mass_frac"] for f in names], dtype=np.float64)
        lhv = np.array([c.FUELS[f]["lhv_mj_per_kg"] * 1e6 for f in names], dtype=np.float64)
        afr = np.array([c.FUELS[f]["afr_nominal"] for f in names], dtype=np.float64)
        if "AFR" in df.columns:
            given = df["AFR"].to_numpy(np.float64)
            afr = np.where(np.isfinite(given), given, afr)
    for name, arr in (("ethanol", ethanol), ("lhv", lhv), ("afr", afr)):
        if not np.isfinite(arr).all() or (arr < 0).any() or (name != "ethanol" and (arr == 0).any()):
            raise ValueError(f"invalid fuel {name}")
    return {"ethanol": ethanol, "lhv": lhv, "afr": afr}


def compute_physics_features(df_geom: pd.DataFrame) -> pd.DataFrame:
    """Return one column per ``contracts.FEATURE_NAMES``, indexed like ``df_geom``.

    Units: ``I_int`` 1/m, ``f_H`` Hz, ``N_*`` rpm, ``dL_end`` mm, ``m_dot_choke``
    kg/s, ``phi_*`` and ``pi_plen`` dimensionless.
    """
    g = _geometry(df_geom)
    d_run = g["D_RUN"] * 1e-3
    d_stub = c.D_STUB_MM * 1e-3
    l_tap = np.minimum(g["L_TAP"], g["L_RUN"]) * 1e-3
    l_cone = g["L_RUN"] * 1e-3 - l_tap
    l_port = IN_PORT_L_MM * 1e-3
    dl_end = c.END_CORRECTION_FACTOR * d_stub
    v_plen = g["PLEN_VOL"] * 1e-9

    # Acoustic inertance: integral of dx / A over bellmouth end, taper, dwell and port.
    i_int = (4.0 / np.pi) * (
        dl_end / d_run**2 + l_cone / (d_run * d_stub) + (l_tap + l_port) / d_stub**2
    )

    a_int = np.sqrt(c.GAMMA_AIR * c.R_AIR * g["T_AMB"])
    f_h = a_int / (2.0 * np.pi) * np.sqrt((1.0 / V_CYL_EFF_M3 + 1.0 / v_plen) / i_int)
    n_h = 60.0 * f_h / ENGELMAN_K

    l_tract = g["L_RUN"] * 1e-3 + l_port + dl_end
    n_qw3 = 30.0 * a_int / (3.0 * l_tract)
    n_qw4 = 30.0 * a_int / (4.0 * l_tract)

    phi_entry = (50.0 / g["D_RUN"]) ** 4
    k_entry = 0.03 + 0.47 * np.exp(-12.0 * g["BELL_R"])  # Idelchik rounded inlet
    phi_bell = k_entry * phi_entry

    area = np.pi * (c.D_THR_MM * 1e-3) ** 2 / 4.0
    gm = c.GAMMA_AIR
    flux = np.sqrt(gm / (c.R_AIR * g["T_AMB"])) * (2.0 / (gm + 1.0)) ** ((gm + 1.0) / (2.0 * (gm - 1.0)))
    m_choke = g["CD_THR"] * area * g["P_AMB"] * 1e5 * flux

    n_exh = EXH_TUNING_DEG * A_EXH / (12.0 * (g["L_PRI"] + EX_PORT_L_MM) * 1e-3)
    pi_plen = VD_CYL_M3 / v_plen

    values = {
        "I_int": i_int, "f_H": f_h, "N_H": n_h, "N_QW3": n_qw3, "N_QW4": n_qw4,
        "dL_end": np.full(len(df_geom), dl_end * 1e3), "phi_entry": phi_entry,
        "phi_bell": phi_bell, "m_dot_choke": m_choke, "N_exh_scav": n_exh, "pi_plen": pi_plen,
    }
    return pd.DataFrame({k: values[k] for k in c.FEATURE_NAMES}, index=df_geom.index)


def _bump(rpm: np.ndarray, centre: np.ndarray, rel_width: float) -> np.ndarray:
    """Gaussian resonance term, shape (N, R)."""
    centre = centre[:, None]
    return np.exp(-0.5 * ((rpm[None, :] - centre) / (rel_width * centre)) ** 2)


def compute_analytical_prior(df_geom: pd.DataFrame, rpm_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Prior curves ``torque_nm``, ``air_kgh``, ``pcp_bar``, ``power_kw``, each (N, R).

    Volumetric efficiency from Helmholtz, quarter-wave and exhaust resonance terms
    with entry loss and high-speed roll-off; airflow soft-limited below the choke
    flow; torque from fuel energy minus Chen-Flynn style friction. Power follows
    from torque by identity.
    """
    rpm = np.asarray(rpm_grid, dtype=np.float64)
    if rpm.ndim != 1:
        raise ValueError("rpm_grid must be 1-D")
    if not np.isfinite(rpm).all() or (rpm < 0).any():
        raise ValueError("rpm_grid must be finite and non-negative")
    f = compute_physics_features(df_geom)
    g = _geometry(df_geom)
    fuel = fuel_properties(df_geom)
    col = {k: f[k].to_numpy(np.float64) for k in f.columns}
    kn = rpm[None, :] / 1000.0

    ve = (
        0.78
        + 0.12 * _bump(rpm, col["N_H"], 0.30)
        + 0.14 * _bump(rpm, col["N_QW3"], 0.13)
        + 0.08 * _bump(rpm, col["N_QW4"], 0.10)
        + 0.03 * _bump(rpm, col["N_exh_scav"], 0.20)
    )
    ve = ve / (1.0 + col["phi_bell"][:, None] * 1.2 * (kn / 10.0) ** 2)      # entry loss
    ve = ve / (1.0 + 0.30 * col["phi_entry"][:, None] * (kn / 12.5) ** 4)    # runner friction and Mach
    ve = ve / (1.0 + (kn / 15.0) ** 8)                                       # valve flow limit
    ve = ve * (1.0 - 0.10 * col["pi_plen"] / (1.0 + col["pi_plen"]))[:, None]  # plenum drawdown
    ve = ve * (1.0 + 0.04 * (fuel["ethanol"] - c.FUELS["E85"]["ethanol_mass_frac"]))[:, None]  # charge cooling

    rho = g["P_AMB"] * 1e5 / (c.R_AIR * g["T_AMB"])
    demand = ve * rho[:, None] * VD_M3 * rpm[None, :] / 120.0                # kg/s
    limit = (c.CHOKE_FRACTION * col["m_dot_choke"])[:, None]
    air = demand / (1.0 + (demand / limit) ** 6) ** (1.0 / 6.0)

    # Per cycle work: air per cycle -> fuel energy -> indicated MEP.
    air_per_cycle = ve * rho[:, None] * VD_M3
    choke_ratio = np.divide(air, demand, out=np.ones_like(air), where=demand > 0)
    energy = (fuel["lhv"] / fuel["afr"])[:, None]
    imep = ETA_INDICATED * air_per_cycle * choke_ratio * energy / VD_M3      # Pa
    fmep = (0.9 + 0.08 * kn + 0.006 * kn**2) * 1e5
    torque = (imep - fmep) * VD_M3 / (4.0 * np.pi)
    pcp = 8.0 + 3.8 * imep / 1e5

    return {
        "torque_nm": torque,
        "air_kgh": air * 3600.0,
        "pcp_bar": pcp,
        "power_kw": np.asarray(brake_power_kw(torque, rpm[None, :])),
    }
