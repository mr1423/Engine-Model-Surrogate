"""Training of the surrogate (PLAN sections 7 and 7.8).

Everything is fitted on the rows passed in: basis, scalers, GPs, ensemble,
LightGBM, fuel head, support and (cross-fitted over ``group_id``) conformal
quantiles. Held-out groups of a ``Fold`` never enter any of them.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
from pathlib import Path

import numpy as np
import torch

from src.scoring import brake_power_kw
from src.surrogate import conformal as cf
from src.surrogate import contracts as c
from src.surrogate import ensemble as en
from src.surrogate import gp, losses
from src.surrogate.basis import CurveBasis
from src.surrogate.data import concat_curvesets, pair_fuel_rows
from src.surrogate.fuel import GP_TARGETS, FuelTransfer
from src.surrogate.predict import (L_PRI_PINNED, Surrogate, e85_fuel, pinned_design, priors, raw_features)
from src.surrogate.splits import grouped_kfold

log = logging.getLogger(__name__)
MIN_POINTS_25MM = 5
MIN_METHOD_B_POINTS = 12
CPU_THREADS = 4  # more threads thrash badly when WAVE pools share the host (16 threads: 15x slower)


def set_determinism(seed: int) -> None:
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def row_roles(cs: c.CurveSet) -> dict[str, np.ndarray]:
    """Boolean row masks by role."""
    ds = cs.ids["dataset"].to_numpy().astype(str)
    fuel = cs.ids["fuel"].to_numpy().astype(str)
    mesh = cs.ids["mesh_mm"].to_numpy()
    h40 = cs.X_cat[:, 1] > 0.5
    pri = np.abs(cs.X_design[:, c.DESIGN_COLS.index("L_PRI")] - L_PRI_PINNED) < 1e-6
    rc6 = ds == "RC6"
    base = ~h40 & pri & ~rc6 & (fuel == "E85")
    return {"five": base & (mesh == 5), "low": base & (mesh == 25), "h40": h40 & pri, "rc6": rc6 & pri}


def map_coefficients(basis: CurveBasis, z: np.ndarray, mask: np.ndarray,
                     prior_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MAP coefficients and posterior variances (N, K) for partly observed curves.

    Plain least squares is unusable on 25 mm curves with fewer points than modes.
    """
    V, sw = basis.components_, basis.sqrt_w_
    seen = mask.astype(np.float64)
    precision = seen / np.maximum(basis.resid_var_, 1e-4)[None, :] / sw[None, :] ** 2
    G = np.einsum("kr,nr,jr->nkj", V, precision, V) + np.diag(1.0 / prior_var)[None]
    rhs = (precision * np.where(mask, z, 0.0) * sw[None, :]) @ V.T
    cov = np.linalg.inv(G)
    return np.einsum("nkj,nj->nk", cov, rhs), np.einsum("nkk->nk", cov)


def fit_targets(cs: c.CurveSet, prior: dict[str, np.ndarray], five: np.ndarray,
                cfg: c.TrainConfig) -> tuple[dict, dict, dict]:
    """Per-speed mean, scalar std and basis, from the 5 mm training rows only."""
    mean, std, bases = {}, {}, {}
    for t in c.ALL_TARGETS:
        m = cs.mask[t] & five[:, None]
        r = np.where(m, cs.Y[t] - prior.get(t, 0.0), 0.0)
        count = m.sum(0)
        if not count.any():
            raise ValueError(f"no 5 mm observations of {t}")
        mu = r.sum(0) / np.maximum(count, 1)
        mu = np.interp(c.RPM_GRID, c.RPM_GRID[count > 0], mu[count > 0])
        s = float(np.sqrt(np.mean((r - mu)[m] ** 2))) or 1.0
        mean[t], std[t] = mu, s
        if t in c.PRIOR_TARGETS:
            z = (r - mu) / s
            bases[t] = CurveBasis(k=cfg.svd_k).fit(np.where(m, z, np.nan)[five], m[five], c.rpm_weights())
    return mean, std, bases


def fit_gps(sur: Surrogate, cs: c.CurveSet, prior: dict, roles: dict, cfg: c.TrainConfig,
            device: str) -> dict[str, gp.MultiFidelityGP]:
    out = {}
    design = sur.gp_design(cs.X_design)
    calib = sur.scaler.transform(cs.X_calib, cols=c.CALIB_COLS)
    slices = gp.slice_index(cs.X_cat)
    for t in c.PRIOR_TARGETS:
        b = sur.bases[t]
        m = cs.mask[t]
        z = np.where(m, (cs.Y[t] - prior[t] - sur.target_mean[t]) / sur.target_std[t], np.nan)
        i5 = np.flatnonzero(roles["five"] & m.any(1))
        i25 = np.flatnonzero(roles["low"] & (m.sum(1) >= MIN_POINTS_25MM))
        prior_var = np.maximum(b.transform(z[i5], m[i5]).var(0), 1e-6)
        coef, var = {}, {}
        for key, idx in (("5", i5), ("25", i25)):
            coef[key], var[key] = map_coefficients(b, z[idx], m[idx], prior_var)
        ref = np.median(var["5"], axis=0)
        noise = {k: np.clip(v / ref, 1.0, 1e3) for k, v in var.items()}
        _, g25 = np.unique(cs.ids["geom_id"].to_numpy().astype(str)[i25], return_inverse=True)
        log.info("GP %s: %d rows at 5 mm, %d at 25 mm", t, i5.size, i25.size)
        model = gp.MultiFidelityGP(cfg, device).fit(
            calib25=calib[i25], coeff25=coef["25"], geom25=g25.reshape(-1), design5=design[i5],
            calib5=calib[i5], slice5=slices[i5], coeff5=coef["5"], noise25=noise["25"], noise5=noise["5"])
        # Inference runs on the CPU.
        out[t] = gp.MultiFidelityGP.from_mode_states([model.mode_state(k) for k in range(cfg.svd_k)], cfg, "cpu")
    return out


def fit_h40(cs: c.CurveSet, roles: dict) -> dict:
    """Per-speed mean and variance of (H40 - twin) above 10,000 rpm; zero below."""
    twins = np.flatnonzero(roles["five"])
    pairs = []
    for i in np.flatnonzero(roles["h40"]):
        same = (cs.ids["geom_id"].to_numpy()[twins] == cs.ids["geom_id"].iloc[i]) & \
               np.isclose(cs.X_calib[twins], cs.X_calib[i], atol=1e-6).all(1)
        if same.any():
            pairs.append((i, twins[same][0]))
    out = {"mean": {}, "var": {}, "n_pairs": len(pairs)}
    for t in c.PRIOR_TARGETS:
        mean, var = np.zeros(c.N_RPM), np.zeros(c.N_RPM)
        if pairs:
            a, b = np.array(pairs).T
            m = cs.mask[t][a] & cs.mask[t][b]
            d = np.where(m, cs.Y[t][a] - cs.Y[t][b], 0.0)
            count = m.sum(0)
            hi = c.RPM_GRID > 10000
            have = (count > 0) & hi
            if have.any():
                mu = d.sum(0) / np.maximum(count, 1)
                vv = np.where(m, (d - mu) ** 2, 0.0).sum(0) / np.maximum(count, 1)
                mean[hi] = np.interp(c.RPM_GRID[hi], c.RPM_GRID[have], mu[have])
                var[hi] = np.interp(c.RPM_GRID[hi], c.RPM_GRID[have], vv[have])
        out["mean"][t], out["var"][t] = mean.tolist(), var.tolist()
    return out


def fit_fuel(cs: c.CurveSet, roles: dict, cfg: c.TrainConfig) -> FuelTransfer | None:
    idx = np.flatnonzero(roles["rc6"])
    if idx.size == 0:
        return None
    sub = cs.subset(idx)
    pairs = pair_fuel_rows(sub)
    if len(pairs) < 2:
        return None
    a, b = pairs[:, 0], pairs[:, 1]
    pa, pb = priors(sub.X_design[a], sub.X_fuel[a]), priors(sub.X_design[b], sub.X_fuel[b])
    mask = {t: sub.mask[t][a] & sub.mask[t][b] for t in GP_TARGETS}
    resid = {t: np.where(mask[t], (sub.Y[t][b] - sub.Y[t][a]) - (pb[t] - pa[t]), 0.0) for t in GP_TARGETS}
    return FuelTransfer(cfg).fit(sub.X_calib[b], sub.X_fuel[b], resid, mask)


def _member_loss(net, batch: dict, weight: torch.Tensor, cfg: c.TrainConfig) -> torch.Tensor:
    out = net(*batch["x"])
    rpm, noise = batch["rpm"], batch["noise"]
    nll, slope = 0.0, 0.0
    for i in range(len(c.PRIOR_TARGETS)):
        m = batch["mask"][:, i]
        nll = nll + losses.gaussian_nll(out["z"][:, i], out["log_var"][:, i], batch["z"][:, i], m, weight, noise)
        slope = slope + losses.slope_loss(out["z"][:, i], batch["z"][:, i], m, weight)
    aux = sum(losses.masked_mse(out["aux"][:, i], batch["aux"][:, i], batch["aux_mask"][:, i], weight)
              for i in range(len(c.AUX_TARGETS)))
    phys = batch["offset"] + batch["std"] * out["z"]
    torque, air, pcp = phys[:, 0], phys[:, 1], phys[:, 2]
    eta = losses.eta_loss(losses.power_from_torque(torque, rpm), air, rpm, batch["eta_rows"])
    # Penalties are normalised to the same order as the NLL.
    return losses.total_loss({
        "nll": nll / len(c.PRIOR_TARGETS), "slope": slope / len(c.PRIOR_TARGETS), "aux": aux / len(c.AUX_TARGETS),
        "choke": losses.choke_loss(air) / 100.0, "eta": eta * 1000.0,
        "positivity": losses.positivity_loss(air, pcp) / 100.0}, cfg)


def _train_phase(net, batch, train_w, val_w, cfg, epochs: int, lr: float, freeze_until: int) -> None:
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best, best_state, stale = float("inf"), copy.deepcopy(net.state_dict()), 0
    for epoch in range(epochs):
        en.set_calibration_trunk_frozen(net, epoch < freeze_until)
        net.train()
        opt.zero_grad(set_to_none=True)
        loss = _member_loss(net, batch, train_w, cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if epoch % 5 == 0 or epoch == epochs - 1:
            net.eval()
            with torch.no_grad():
                v = float(_member_loss(net, batch, val_w, cfg))
            if v < best - 1e-5:
                best, best_state, stale = v, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 5
            if stale >= cfg.patience and epoch >= freeze_until:
                break
    net.load_state_dict(best_state)
    en.set_calibration_trunk_frozen(net, False)


def fit_ensemble(sur: Surrogate, cs: c.CurveSet, prior: dict, roles: dict, cfg: c.TrainConfig,
                 device: str) -> list[en.SurrogateMLP]:
    use = np.flatnonzero(roles["five"] | roles["low"] | roles["rc6"])
    sub = cs.subset(use)
    own = priors(sub.X_design, sub.X_fuel)
    t32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
    z = np.stack([np.where(sub.mask[t], (sub.Y[t] - own[t] - sur.target_mean[t]) / sur.target_std[t], 0.0)
                  for t in c.PRIOR_TARGETS], axis=1)
    mask = np.stack([sub.mask[t] for t in c.PRIOR_TARGETS], axis=1)
    aux = np.stack([np.where(sub.mask[t], (sub.Y[t] - sur.target_mean[t]) / sur.target_std[t], 0.0)
                    for t in c.AUX_TARGETS], axis=1)
    aux_mask = np.stack([sub.mask[t] for t in c.AUX_TARGETS], axis=1)
    offset = np.stack([own[t] + sur.target_mean[t] for t in c.PRIOR_TARGETS], axis=1)
    std = np.array([sur.target_std[t] for t in c.PRIOR_TARGETS])[None, :, None]
    five = roles["five"][use]
    fuel = sub.ids["fuel"].to_numpy().astype(str)
    inputs = tuple(x.to(device) for x in sur.mlp_inputs(sub.X_design, sub.X_cat, sub.X_calib, sub.X_fuel))
    batch = {"x": inputs, "z": t32(z), "mask": torch.tensor(mask, device=device), "aux": t32(aux),
             "aux_mask": torch.tensor(aux_mask, device=device), "offset": t32(offset), "std": t32(std),
             "rpm": t32(c.RPM_GRID), "noise": t32(c.noise_multiplier()),
             "eta_rows": torch.tensor(five, device=device)}
    groups = sub.ids["group_id"].to_numpy().astype(str)
    decode = np.stack([sur.bases[t].decode_matrix for t in c.PRIOR_TARGETS])
    ref = sur.scaler.transform(e85_fuel(1), cols=c.FUEL_COLS)
    members = en.build_ensemble(inputs[0].shape[1], decode, ref, cfg)
    base_w = en.row_weights(sub.ids["mesh_mm"].to_numpy(), fuel, cfg)
    g5 = np.unique(groups[five])
    speed_w = c.rpm_weights()
    for i, net in enumerate(members):
        rng = np.random.default_rng(cfg.seed + 1000 + i)
        n_val = max(1, int(round(cfg.inner_val_fraction * g5.size)))
        val_groups = rng.choice(g5, n_val, replace=False)
        held = np.isin(groups, val_groups)
        boot = en.bootstrap_weights(groups, cfg.seed + i)
        val_w = t32(np.where(held & five, 1.0, 0.0)[:, None] * speed_w[None, :])
        net.to(device)
        for phase, rows, epochs, lr, freeze in (
                ("pretrain", ~held, cfg.max_epochs, cfg.lr, 0),
                ("finetune", ~held & five, max(cfg.max_epochs // 3, 1), cfg.lr / 3,
                 int(cfg.finetune_frozen_fraction * max(cfg.max_epochs // 3, 1)))):
            w = np.where(rows, base_w * boot, 0.0)
            if not w.any():
                w = np.where(rows, base_w, 0.0)
            torch.manual_seed(cfg.seed + i)
            _train_phase(net, batch, t32(w[:, None] * speed_w[None, :]), val_w, cfg, epochs, lr, freeze)
            log.info("member %d %s done", i, phase)
        net.to("cpu").eval()
    return members


def fit_lgbm(cs: c.CurveSet, roles: dict, cfg: c.TrainConfig) -> en.MethodBSanity:
    idx = np.flatnonzero(roles["five"])
    power = np.where(cs.mask["torque_nm"][idx],
                     brake_power_kw(np.nan_to_num(cs.Y["torque_nm"][idx]), c.RPM_GRID[None, :]), np.nan)
    y = en.method_b_kw(power)
    y[(cs.mask["torque_nm"][idx] & c.band_mask(*c.PHYSICS_BAND)[None]).sum(1) < MIN_METHOD_B_POINTS] = np.nan
    X = en.MethodBSanity.features(cs.X_design[idx], cs.X_cat[idx], cs.X_calib[idx], cs.X_fuel[idx])
    return en.MethodBSanity().fit(X, y, seed=cfg.seed)


def _fit_core(cs: c.CurveSet, cfg: c.TrainConfig, device: str) -> tuple[Surrogate, dict, dict]:
    """Basis, scalers, GPs, H40, fuel head and support (no ensemble, LightGBM or conformal)."""
    roles = row_roles(cs)
    prior = priors(cs.X_design, e85_fuel(len(cs)))
    mean, std, bases = fit_targets(cs, prior, roles["five"], cfg)
    feats = raw_features(pinned_design(cs.X_design[roles["five"]]), e85_fuel(int(roles["five"].sum())))
    support_rows = roles["five"] | roles["h40"]
    # Raw L_PRI (incl. the unsupported rows) does not enter the distance; the box check covers it.
    support = cf.SupportModel().fit(cs.X_design[support_rows], cs.X_cat[support_rows],
                                    cs.ids["group_id"].to_numpy()[support_rows])
    sur = Surrogate(cfg=cfg, bases=bases, target_mean=mean, target_std=std,
                    phi_range=np.stack([feats.min(0), feats.max(0)]), gps={}, members=[], lgbm=None,
                    fuel=fit_fuel(cs, roles, cfg), support=support, calibrator=None,
                    h40=fit_h40(cs, roles), info={})
    sur.gps = fit_gps(sur, cs, prior, roles, cfg, device)
    return sur, roles, prior


def fit_conformal(cs: c.CurveSet, cfg: c.TrainConfig, device: str) -> cf.ConformalCalibrator | None:
    """Quantiles from grouped out-of-fold GP power predictions on the 5 mm rows."""
    if cfg.conformal_folds < 2:
        return None
    five = np.flatnonzero(row_roles(cs)["five"])
    k = min(cfg.conformal_folds, cs.ids["group_id"].iloc[five].nunique())
    y = brake_power_kw(np.nan_to_num(cs.Y["torque_nm"]), c.RPM_GRID[None, :])
    mean, var = np.zeros_like(y), np.ones_like(y)
    scored = np.zeros(len(cs), dtype=bool)
    for fold in grouped_kfold(cs.subset(five), k, cfg.seed):
        held = set(fold.held_groups)
        train = np.flatnonzero(~cs.ids["group_id"].isin(held).to_numpy())
        test = five[fold.val_idx]
        sur, _, _ = _fit_core(cs.subset(train), cfg, device)
        m, e, a = sur.predict_gp(cs.X_design[test], cs.X_cat[test], cs.X_calib[test], cs.X_fuel[test])
        to_kw = c.RPM_GRID * 2.0 * np.pi / 60000.0
        mean[test] = brake_power_kw(m["torque_nm"], c.RPM_GRID[None, :])
        var[test] = (e["torque_nm"] + a["torque_nm"]) * to_kw**2
        scored[test] = True
        log.info("conformal %s done", fold.name)
    return cf.ConformalCalibrator(cfg.conformal_alpha).fit(
        y[scored], mean[scored], var[scored], cs.mask["torque_nm"][scored],
        cs.ids["group_id"].to_numpy()[scored], cs.ids["fuel"].to_numpy()[scored])


def fit(cs: c.CurveSet, cfg: c.TrainConfig = c.TrainConfig(), device: str = "cpu") -> Surrogate:
    """Fit a complete surrogate on every row of ``cs`` (E85, 25 mm, H40 and RC6 rows may be mixed)."""
    cs.validate()
    torch.set_num_threads(min(CPU_THREADS, torch.get_num_threads()))
    set_determinism(cfg.seed)
    sur, roles, prior = _fit_core(cs, cfg, device)
    sur.members = fit_ensemble(sur, cs, prior, roles, cfg, device)
    sur.lgbm = fit_lgbm(cs, roles, cfg)
    sur.calibrator = fit_conformal(cs, cfg, device)
    used = roles["five"] | roles["low"] | roles["h40"] | roles["rc6"]
    sur.info = {"n_train_curves": int(used.sum()), "n_rows_by_role": {k: int(v.sum()) for k, v in roles.items()},
                "n_h40_pairs": sur.h40["n_pairs"], "fuel_head_fitted": sur.fuel is not None,
                "seed": cfg.seed, "train_device": str(device)}
    return sur


def fit_fold(cs: c.CurveSet, fold: c.Fold, cfg: c.TrainConfig = c.TrainConfig(), device: str = "cpu") -> Surrogate:
    """Surrogate trained on ``fold.train_idx`` only; held groups are removed from every row type."""
    train = cs.subset(fold.train_idx)
    if leaked := set(train.ids["group_id"]) & set(fold.held_groups):
        raise ValueError(f"held groups present in training rows: {sorted(leaked)}")
    return fit(train, cfg, device)


def fit_all(cs: c.CurveSet, h40: c.CurveSet | None, rc6: c.CurveSet | None, cfg: c.TrainConfig = c.TrainConfig(),
            device: str = "cpu", out_dir: str | Path = "models", **overrides) -> Path:
    """Fit on all data and write the artifacts; returns the manifest path."""
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)
    full = concat_curvesets([x for x in (cs, h40, rc6) if x is not None and len(x)])
    return fit(full, cfg, device).save(out_dir)
