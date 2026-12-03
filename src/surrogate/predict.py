"""Trained surrogate: persistence and inference (PLAN sections 7 and 10).

Inference always runs on the CPU, so results are reproducible and never compete
with WAVE for the GPU.

Choices (see PLAN "T-10 notes"):
- ``L_PRI`` is pinned to its single supported value inside every model input and
  the prior; the raw value still drives the ``extrapolated`` flag.
- H40 is an additive per-speed correction (paired LS2 minus its twin, > 10k rpm).
- Targets are centred per speed and divided by one scalar per target.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.scoring import brake_power_kw
from src.surrogate import conformal as cf
from src.surrogate import contracts as c
from src.surrogate import ensemble as en
from src.surrogate import gp, physics
from src.surrogate.basis import CurveBasis
from src.surrogate.fuel import AIR_REL_SD, FuelTransfer
from src.surrogate.normalize import InputScaler

PHI_GP: tuple[str, ...] = ("I_int", "N_H", "N_QW3", "pi_plen")
L_PRI_PINNED: float = c.SUPPORT_5MM["L_PRI"][0]
ALT_FUEL_SPLIT = 0.5  # ethanol mass fraction below this is the E10 family
MLP_FILE = "mlp_member_{}.pt"
GP_FILE = "gp_mode_{}.pt"
LGBM_FILE = "lgbm_method_b.txt"
STATE_FILE = "surrogate_state.pt"
MANIFEST_FILE = "model_manifest.json"


def pinned_design(X_design: np.ndarray) -> np.ndarray:
    X = np.array(X_design, dtype=np.float64)
    X[:, c.DESIGN_COLS.index("L_PRI")] = L_PRI_PINNED
    return X


def geometry_frame(X_design: np.ndarray, X_fuel: np.ndarray, ambient: np.ndarray | None = None) -> pd.DataFrame:
    """Frame in data-file units (``PLEN_VOL`` mm^3) for ``physics``."""
    X = pinned_design(X_design)
    df = pd.DataFrame({n: X[:, i] for i, n in enumerate(c.DESIGN_COLS)})
    df["PLEN_VOL"] = df["PLEN_VOL"] * c.PLEN_VOL_MM3_PER_L
    for i, n in enumerate(c.FUEL_COLS):
        df[n] = np.asarray(X_fuel)[:, i]
    if ambient is not None:
        df["P_AMB"], df["T_AMB"] = ambient[:, 0], ambient[:, 1]
    return df


def e85_fuel(n: int) -> np.ndarray:
    return np.repeat(c.fuel_descriptors("E85", c.AFR_E85), n, axis=0)


def priors(X_design: np.ndarray, X_fuel: np.ndarray, ambient: np.ndarray | None = None) -> dict[str, np.ndarray]:
    if len(X_design) == 0:
        return {t: np.empty((0, c.N_RPM)) for t in c.PRIOR_TARGETS}
    p = physics.compute_analytical_prior(geometry_frame(X_design, X_fuel, ambient), c.RPM_GRID)
    return {t: p[t] for t in c.PRIOR_TARGETS}


def is_alt_fuel(X_fuel: np.ndarray) -> np.ndarray:
    return np.asarray(X_fuel)[:, 0] < ALT_FUEL_SPLIT


def fuel_names(X_fuel: np.ndarray) -> np.ndarray:
    return np.where(is_alt_fuel(X_fuel), "E10", "E85")


def raw_features(X_design: np.ndarray, X_fuel: np.ndarray) -> np.ndarray:
    f = physics.compute_physics_features(geometry_frame(X_design, X_fuel))
    return f[list(c.FEATURE_NAMES)].to_numpy(np.float64)


class Surrogate:
    """All fitted parts. ``parts`` holds plain objects built by ``train``."""

    def __init__(self, *, cfg: c.TrainConfig, bases: dict[str, CurveBasis], target_mean: dict[str, np.ndarray],
                 target_std: dict[str, float], phi_range: np.ndarray, gps: dict[str, gp.MultiFidelityGP],
                 members: list[en.SurrogateMLP], lgbm: en.MethodBSanity, fuel: FuelTransfer | None,
                 support: cf.SupportModel, calibrator: cf.ConformalCalibrator | None,
                 h40: dict[str, Any], info: dict[str, Any]) -> None:
        self.cfg, self.bases, self.target_mean, self.target_std = cfg, bases, target_mean, target_std
        self.phi_range, self.gps, self.members, self.lgbm = phi_range, gps, members, lgbm
        self.fuel, self.support, self.calibrator, self.h40, self.info = fuel, support, calibrator, h40, info
        self.scaler = InputScaler()

    # ----- inputs -----------------------------------------------------------
    def _phi(self, X_design: np.ndarray, X_fuel: np.ndarray) -> np.ndarray:
        lo, hi = self.phi_range
        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
        return np.where(hi - lo > 1e-9, (raw_features(X_design, X_fuel) - lo) / span, 0.0)

    def gp_design(self, X_design: np.ndarray) -> np.ndarray:
        X = pinned_design(X_design)
        phi = self._phi(X, e85_fuel(len(X)))
        return np.concatenate([self.scaler.transform(X, cols=c.DESIGN_COLS),
                               phi[:, [c.FEATURE_NAMES.index(n) for n in PHI_GP]]], axis=1)

    def mlp_inputs(self, X_design, X_cat, X_calib, X_fuel) -> tuple[torch.Tensor, ...]:
        X = pinned_design(X_design)
        ctx = np.concatenate([self.scaler.transform(X, cols=c.DESIGN_COLS), np.asarray(X_cat, np.float64),
                              self._phi(X, e85_fuel(len(X)))], axis=1)
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        return (t(ctx), t(self.scaler.transform(X_calib, cols=c.CALIB_COLS)),
                t(self.scaler.transform(X_fuel, cols=c.FUEL_COLS)), torch.tensor(is_alt_fuel(X_fuel)))

    # ----- model parts ------------------------------------------------------
    def gp_curves(self, X_design, X_cat, X_calib) -> tuple[dict, dict, dict]:
        """E85 residual curves per prior target: mean, epistemic var, aleatoric var (physical units)."""
        d = self.gp_design(X_design)
        cal = self.scaler.transform(X_calib, cols=c.CALIB_COLS)
        slices = gp.slice_index(np.column_stack([X_cat[:, 0], np.zeros(len(X_cat))]))
        mean, epi, ale = {}, {}, {}
        for t in c.PRIOR_TARGETS:
            p = self.gps[t].predict(d, cal, slices, X_cat[:, 2])
            std = np.full(c.N_RPM, self.target_std[t])
            mean[t], epi[t], ale[t] = gp.decode_prediction(self.bases[t], p, self.target_mean[t], std)
        return mean, epi, ale

    def predict_gp(self, X_design, X_cat, X_calib, X_fuel, ambient=None):
        """Physical GP curves (prior + residual + H40 + fuel delta): mean, epi, ale per prior target."""
        n = len(X_design)
        base_prior = priors(X_design, e85_fuel(n), ambient)
        mean, epi, ale = self.gp_curves(X_design, X_cat, X_calib)
        h40 = X_cat[:, 1] > 0.5
        for t in c.PRIOR_TARGETS:
            mean[t] = mean[t] + base_prior[t]
            mean[t][h40] += np.asarray(self.h40["mean"][t])
            epi[t][h40] += np.asarray(self.h40["var"][t])
        alt = is_alt_fuel(X_fuel)
        if alt.any():
            own = priors(X_design[alt], X_fuel[alt], None if ambient is None else ambient[alt])
            diff = {t: own[t] - base_prior[t][alt] for t in c.PRIOR_TARGETS}
            if self.fuel is not None:
                dm, dv, _ = self.fuel.predict(X_calib[alt], X_fuel[alt], diff)
            else:  # no fuel pairs in this training set
                dm, dv = diff, {t: (AIR_REL_SD * diff[t]) ** 2 + 1.0 for t in c.PRIOR_TARGETS}
            for t in c.PRIOR_TARGETS:
                mean[t][alt] += dm[t]
                epi[t][alt] += dv[t]
        p_amb = np.full(n, c.P_AMB_PA / 1e5) if ambient is None else ambient[:, 0]
        t_amb = np.full(n, c.T_AMB_K) if ambient is None else ambient[:, 1]
        cap = c.CHOKE_FRACTION * np.array([c.choke_mass_flow_kgh(p0=p * 1e5, t0=tt) for p, tt in zip(p_amb, t_amb)])
        mean["air_kgh"] = np.clip(mean["air_kgh"], 1.0, cap[:, None])
        mean["pcp_bar"] = np.maximum(mean["pcp_bar"], 1.0)
        return mean, epi, ale

    def predict_mlp(self, X_design, X_cat, X_calib, X_fuel, ambient=None):
        """Ensemble: physical mean, epistemic and aleatoric variance per prior target, and aux means."""
        n = len(X_design)
        own = priors(X_design, X_fuel, ambient)
        inputs = self.mlp_inputs(X_design, X_cat, X_calib, X_fuel)
        zs, lvs, auxs = [], [], []
        with torch.no_grad():
            for m in self.members:
                m.eval()
                out = m(*inputs)
                zs.append(out["z"].double().numpy())
                lvs.append(np.exp(out["log_var"].double().numpy()))
                auxs.append(out["aux"].double().numpy())
        zm, ze, za = en.aggregate_members(np.stack(zs), np.stack(lvs))
        aux = np.stack(auxs).mean(0)
        h40 = X_cat[:, 1] > 0.5
        mean, epi, ale = {}, {}, {}
        mult = c.noise_multiplier()[None, :]
        for i, t in enumerate(c.PRIOR_TARGETS):
            s = self.target_std[t]
            mean[t] = own[t] + self.target_mean[t] + s * zm[:, i]
            mean[t][h40] += np.asarray(self.h40["mean"][t])
            epi[t], ale[t] = ze[:, i] * s**2, za[:, i] * s**2 * mult
        for i, t in enumerate(c.AUX_TARGETS):
            mean[t] = self.target_mean[t] + self.target_std[t] * aux[:, i]
        assert n == len(mean["torque_nm"])
        return mean, epi, ale

    # ----- public -----------------------------------------------------------
    def predict(self, X_design, X_cat, X_calib, X_fuel, *, full_uq: bool = True,
                ambient: np.ndarray | None = None) -> c.Prediction:
        """``ambient`` optional (N, 2): ``P_AMB`` bar, ``T_AMB`` K (default OVC26)."""
        arrays = [np.asarray(a, np.float64) for a in (X_design, X_cat, X_calib, X_fuel)]
        X_design, X_cat, X_calib, X_fuel = arrays
        if any(a.ndim != 2 or len(a) != len(X_design) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("inputs must be finite 2-D arrays with equal row counts")
        n, r = len(X_design), c.N_RPM
        if n == 0:
            e2, e1 = np.empty((0, r)), np.empty(0)
            keys = {t: e2 for t in c.ALL_TARGETS}
            extra = {k: e2 for k in ("mlp_power_kw", "mlp_aleatoric_var_kw", "mlp_epistemic_var_kw")}
            extra.update({k: e1 for k in ("lgbm_method_b_kw", "disagreement_kw")})
            extra["disagreement_flag"] = e1.astype(bool)
            return c.Prediction(keys, keys, keys, e2, e2, e2, e2, e1, e1.astype(bool), e1, e1.astype(bool), extra)
        fuels = fuel_names(X_fuel)
        mean, epi, ale = self.predict_gp(X_design, X_cat, X_calib, X_fuel, ambient)
        m_mean, m_epi, m_ale = self.predict_mlp(X_design, X_cat, X_calib, X_fuel, ambient)
        for t in c.AUX_TARGETS:
            mean[t], epi[t], ale[t] = m_mean[t], np.zeros((n, r)), np.zeros((n, r))
        to_kw = c.RPM_GRID * 2.0 * np.pi / 60000.0
        power = brake_power_kw(mean["torque_nm"], c.RPM_GRID[None, :])
        power_var = (epi["torque_nm"] + ale["torque_nm"]) * to_kw**2
        mlp_power = brake_power_kw(m_mean["torque_nm"], c.RPM_GRID[None, :])
        d, extrapolated = self.support.extrapolated(
            X_design, X_cat, X_calib, fuels, None if self.fuel is None else self.fuel.calib_range)
        lo = hi = pcp = None
        if full_uq:
            if self.calibrator is not None:
                lo, hi = self.calibrator.interval(power, power_var, fuels)
            else:
                half = 1.96 * np.sqrt(power_var)
                lo, hi = power - half, power + half
            pcp = cf.pcp_exceedance_probability(mean["pcp_bar"], epi["pcp_bar"] + ale["pcp_bar"])
        lgbm = self.lgbm.predict(en.MethodBSanity.features(X_design, X_cat, X_calib, X_fuel))
        dis, flag = en.disagreement(power, mlp_power)
        extra = {"mlp_power_kw": mlp_power, "mlp_aleatoric_var_kw": m_ale["torque_nm"] * to_kw**2,
                 "mlp_epistemic_var_kw": m_epi["torque_nm"] * to_kw**2, "lgbm_method_b_kw": lgbm,
                 "disagreement_kw": dis, "disagreement_flag": flag}
        return c.Prediction(mean, epi, ale, power, power_var, lo, hi, d, extrapolated, pcp,
                            cf.fuel_validated(fuels), extra)

    # ----- persistence ------------------------------------------------------
    def save(self, models_dir: str | Path) -> Path:
        out = Path(models_dir)
        out.mkdir(parents=True, exist_ok=True)
        k = self.cfg.svd_k
        gp_files = [GP_FILE.format(i) for i in range(k)]
        for i, name in enumerate(gp_files):
            torch.save({t: self.gps[t].mode_state(i) for t in c.PRIOR_TARGETS}, out / name)
        mlp_files = [MLP_FILE.format(i) for i in range(len(self.members))]
        for m, name in zip(self.members, mlp_files):
            torch.save({k_: v.cpu() for k_, v in m.state_dict().items()}, out / name)
        self.lgbm.save(out / LGBM_FILE)
        torch.save({
            "bases": {t: b.to_dict() for t, b in self.bases.items()},
            "target_mean": {t: v.tolist() for t, v in self.target_mean.items()},
            "target_std": dict(self.target_std), "phi_range": self.phi_range.tolist(),
            "fuel": None if self.fuel is None else self.fuel.state(),
            "support": self.support.to_dict(),
            "calibrator": None if self.calibrator is None else self.calibrator.to_dict(),
            "h40": self.h40, "cfg": {k_: getattr(self.cfg, k_) for k_ in self.cfg.__dataclass_fields__},
            "info": self.info,
        }, out / STATE_FILE)
        q = None if self.calibrator is None else self.calibrator.q[cf.BASE_FUEL]
        manifest = {
            "svd_k": k,
            "svd_explained_variance_cum": float(self.bases["torque_nm"].energy_cum_[-1]),
            "svd_explained_variance_by_target": {t: float(self.bases[t].energy_cum_[-1]) for t in c.PRIOR_TARGETS},
            "rpm_grid": [int(x) for x in c.RPM_GRID],
            "coregionalized_slices": ["1J/A upper", "1J/A lower", "5J/B upper", "5J/B lower",
                                      "h40 (additive correction above 10000 rpm)"],
            "cokriging_fidelities": list(c.FIDELITIES), "cokriging_rho": self.gps["torque_nm"].rho,
            "ensemble_size": len(self.members), "mlp_hidden_layers": list(self.cfg.hidden),
            "mlp_activation": self.cfg.activation,
            "high_rpm_noise_threshold": int(c.HIGH_RPM_NOISE_THRESHOLD),
            "high_rpm_noise_multiplier": c.HIGH_RPM_NOISE_MULTIPLIER,
            "conformal_alpha": self.cfg.conformal_alpha,
            "conformal_quantiles": [1.96] * len(c.RPM_WEIGHT_BANDS) if q is None else q,
            "conformal_calibrated": q is not None,
            "mahalanobis_d99": self.support.d99, "disagreement_threshold_kw": c.DISAGREEMENT_KW,
            "gp_mode_files": gp_files, "mlp_ensemble_files": mlp_files, "lgbm_file": LGBM_FILE,
            "state_file": STATE_FILE, **self.info,
        }
        path = out / MANIFEST_FILE
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, models_dir: str | Path) -> "Surrogate":
        root = Path(models_dir)
        if not (root / MANIFEST_FILE).is_file():
            raise FileNotFoundError(f"no trained model in {root}")
        manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
        s = torch.load(root / manifest["state_file"], weights_only=True)
        raw = dict(s["cfg"])
        raw["hidden"], raw["gp_jitter"] = tuple(raw["hidden"]), tuple(raw["gp_jitter"])
        cfg = c.TrainConfig(**raw)
        bases = {t: CurveBasis.from_dict(d) for t, d in s["bases"].items()}
        states = [torch.load(root / f, weights_only=True) for f in manifest["gp_mode_files"]]
        gps = {t: gp.MultiFidelityGP.from_mode_states([m[t] for m in states], cfg) for t in c.PRIOR_TARGETS}
        members = []
        for f in manifest["mlp_ensemble_files"]:
            sd = torch.load(root / f, weights_only=True)
            net = en.SurrogateMLP(sd["ctx_in.weight"].shape[1], sd["decode"].numpy(), sd["ref_fuel"].numpy(), cfg)
            net.load_state_dict(sd)
            members.append(net.eval())
        return cls(cfg=cfg, bases=bases, target_mean={t: np.array(v) for t, v in s["target_mean"].items()},
                   target_std=dict(s["target_std"]), phi_range=np.array(s["phi_range"]), gps=gps, members=members,
                   lgbm=en.MethodBSanity.load(root / manifest["lgbm_file"]),
                   fuel=None if s["fuel"] is None else FuelTransfer.from_state(s["fuel"], cfg),
                   support=cf.SupportModel.from_dict(s["support"]),
                   calibrator=None if s["calibrator"] is None else cf.ConformalCalibrator.from_dict(s["calibrator"]),
                   h40=s["h40"], info=s["info"])
