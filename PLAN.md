# PLAN.md: Engine-Model-Surrogate, Milestone 1

Status: APPROVED (3 Dec 2026, T-02, revision 2: dual fuel). Gemini: leave notes under `## Gemini Notes`, do not rewrite sections.

Spec sources: `TEST_INFRA.md` §3.2 (CLI and artifact contracts) and `M:\Documents\Engine Model\.agents\teamwork\teamwork_orchestrator_1\PROJECT.md`. Where this file differs, this file wins.

## 0. Decisions (user, 3 Dec 2026)
| # | Decision |
|---|---|
| D1 | Design screening first. Calibration inference later. |
| D2 | Gate 1 stays 0.15 kW (7,000 to 10,500 rpm, held-out geometries). Applied per fuel, only where that fuel has 5 mm validation data. A failed gate blocks export. Thresholds are never tuned on test data. |
| D3 | Exploit picks only inside the supported region (design **and** fuel). Outside it: `EXTRAPOLATED`, Boundary/Explore slots only. |
| D4 | No edits under `M:\Documents\Engine Model`, no live WAVE runs in this milestone. The E10 anchor sweep (§1.3) is specified and its configs built, not run. |
| D5 | Calibration inputs are continuous model inputs. Upper and lower calibrations are set **per fuel**. |
| D6 | Two-stage screening, <= 60 s on GPU for 500k candidates per fuel mode, <= 15 min on CPU. |
| D7 | Predict all 39 speeds; rpm loss weights with non-zero floors (§5). |
| D8 | Surrogate supports E85 and E10. Screening fuel mode: `e85`, `e10` or `both`. |

## 1. Data and operating regime

### 1.1 Common lock
Full load, OVC26: dry 0.9785 bar / 293.15 K, Cd 0.92, burn 1.00, RC1-D walls, manual cams. Speeds: `RPM_GRID` = 4,000 to 13,500 by 250 (39).

### 1.2 Fuel data on disk (checked 3 Dec 2026, read-only)
| Source | Fuel | Mesh | Geometry | Calibrations | Speeds | Outputs | Status |
|---|---|---|---|---|---|---|---|
| `data\` (RC5B, LS1A/B, LS3) | E85, AFR 8.5 | 5 mm | 46 (26 groups) | 9 | 4,000 to 13,500 | all | train |
| `data\` (RC4B, RC4C IFR03) | E85, AFR 8.5 | 25 mm | 2 | 500 | 4,000 to 13,500 | all | train |
| RC6 (`Results\Calibration steps\2026-11-30 RC6 ...`) | E85 and E10 paired | 25 mm | 1 (D1: 235 mm, 50 mm, 1.25 L) | CA50 8/11/14 x BDUR 1.00/1.30 | 7,000 to 12,000 (15) | power, torque, PCP, knock; **no airflow** | PROVISIONAL |
| RC6B (`2 Calibration steps\...RC6B...`) | E85 and E10 | 25 mm | D1 | knock constants | 7,000 to 12,000 | as RC6 | results CSV not found |
| STOCK in RC4B/RC4C | E10 | 25 mm | stock engine | | | | excluded: other engine |
| DT27 dyno rig, RC0E | E10 | | dyno rig / pre-OVC26 | | | | excluded: other hardware or lock |

E10 is `E10.fue` (pump petrol, RON 95; stoich 13.96, LHV 41.45 MJ/kg) with an AFR schedule of 11.908 to 12.189. E85 is WAVE's built-in `E85.fue` (stoich ~9.765, LHV 29.2 MJ/kg derived from composition) at AFR 8.5.

**Inventory check (T-17, 3 Dec 2026, measured; see `docs/context/repo-map.md` §5):**
- Raw WAVE output in `2 Calibration steps\` is 49.7 GB over 34,801 files (33.9 GB `.wvd`). The pipeline reads only the ingested parquet (3.2 MB), the long CSV (16.3 MB) and two RC6 CSVs (0.02 MB). Streaming is not needed, and the 8 GB VRAM is not a data constraint. The "~90 GB" figure is not reproduced.
- Train-eligible speed coverage is sparse: 5 mm median 35 of 39 converged (7 of 231 curves complete); 25 mm median 10 of 39 (range 1 to 21). Masking (§5, §7.6) and iterative low-rank completion (§7.1) are required.
- Geometry count holds: 46 train-eligible geometries, 26 groups. The two 25 mm geometries are among the 46.
- Whole Engine Model tree (3 Dec 2026, user request): 79,210 files, 107.7 GB (`2 Calibration steps` 50.4 GB, `1 2027 car design steps` 41.4 GB). Across all fuel-tagged simulation tables: 427 E85 and 7 E10 geometries (raw, unreconciled); 10 E85 geometries have the full 39-speed grid. The tree has no mesh field, so 5 mm vs 25 mm cannot be read from it. See `docs/context/repo-map.md` §5.5.

**Conclusion:** zero 5 mm E10 curves exist, and the only E10 data is 6 paired curves at one geometry, 25 mm, provisional. An E10 prediction is therefore an E85 prediction plus a learned fuel difference (§7.3), and every E10 output is tagged `fuel_validated=False` until the anchor sweep (§1.3) passes Gate 1 for E10.

### 1.3 E10 anchor sweep (minimal; specified now, run later on user approval)
- 5 mm, OVC26 lock, `E10.fue`, the RC6 AFR schedule.
- Geometries: reuse LS3 geometries so every E10 curve has an exact E85 twin: `L_RUN` {215, 255, 295} x `D_RUN` {50, 56} at plenum A, plus `L_RUN` {235, 275} x `D_RUN` 52 at plenum B. 8 geometries.
- Calibrations: E10 upper and lower (§4.2). 16 curves x 39 speeds = 624 cases.
- Validation holdout: 2 further LS3 geometries (`L_RUN` 235 x `D_RUN` 54 at A; 255 x 50 at B), upper and lower: 4 curves, 156 cases. Never used for training.
- Total 780 cases. Configs written by Milestone 1 task T-16; runs are a user decision (D4).

## 2. Identifiers (leakage control)
- `geom_id` = hash of (`L_RUN`, `D_RUN`, `PLEN_VOL`, `L_PRI`, `L_TAP`, `plenum_variant`). `group_id` = same without `plenum_variant`. Functions in `contracts.py`.
- Fuel is **not** part of either id: E85 and E10 curves of one design share `group_id`, so a held-out design is held out for both fuels.
- Every split groups by `group_id` and removes all rows of a held group from training at both fidelities and both fuels.

## 3. Tensor contracts (`src\surrogate\contracts.py`)
float64 numpy at boundaries. N curves, R = 39.

| Name | Shape | Content |
|---|---|---|
| `X_design` | (N, 5) | `L_RUN` mm, `D_RUN` mm, `PLEN_VOL` L, `L_PRI` mm, `L_TAP` mm |
| `X_cat` | (N, 3) | `plenum_B`, `h40`, `fidelity_25` in {0, 1} |
| `X_calib` | (N, 7) | `s_fric`, `bdur_mult`, `ca50`, `cf_fwd`, `cf_rev`, `w_open`, `K_INTAKE` |
| `X_fuel` | (N, 4) | `ethanol_mass_frac`, `lambda` (AFR / stoich), `lhv_mj_per_kg`, `stoich_afr` |
| `phi` | (N, F) | physics features (fuel-aware where relevant) |
| `Y[t]`, `mask` | (N, R) | targets `torque_nm`, `air_kgh`, `pcp_bar`; aux `volef1`, `volef2`, `pmep_bar`; NaN where masked. Per-target masks (RC6 has no airflow). |
| `mu[t]` | (N, R) | analytical prior |

Fuel enters as physical descriptors, not a one-hot, so the prior uses them directly (fuel energy per kg air = LHV / AFR) and a later blend (e.g. E30) is an input rather than a new category. `contracts.FUELS` holds the descriptor rows for `E85` and `E10`.

Power is never a model output: `power_kw = scoring.brake_power_kw(torque_nm, rpm)`.

## 4. Normalization and calibration bounds

### 4.1 Normalization (`normalize.py`)
- Inputs: min-max to [0, 1] on fixed bounds in `contracts.INPUT_BOUNDS` (now including fuel descriptors). No fitting on data.
- Targets: residual `r = y - mu`, per-speed standardization fitted on training-fold rows only, std floored. JSON save/load.

### 4.2 Per-fuel calibration bounds (`config\fuels.json`)
```json
{"E85": {"descriptors": {...}, "calib": {"upper": {"ca50": ..., "bdur_mult": ..., ...}, "lower": {...}}},
 "E10": {"descriptors": {...}, "calib": {"upper": {...}, "lower": {...}}, "status": "provisional"}}
```
- E85 upper/lower: the existing LS1/LS3 bound calibrations (read from data).
- E10: `ca50` and `bdur_mult` from RC6 knock results (knock-limited CA50; slower burn); other inputs as E85. Derived in T-15 and flagged provisional until you confirm.
- Screening and validation read bounds only from this file.

## 5. Rpm weights and gated bands
| Band (rpm) | Loss weight | Gate |
|---|---:|---|
| 4,000 to 6,750 | 0.12 | reported |
| 7,000 to 10,500 | 1.0 | Gate 1 <= 0.15 kW, per validated fuel |
| 10,750 to 12,000 | 0.5 | reported |
| 12,250 to 13,500 | 0.12 | reported |

Noise variance 3x at >= 11,500 rpm, separate from weights. For RC6 E10 data (7,000 to 12,000 only) missing speeds are masked, not imputed.

## 6. Physics prior and features (`physics.py`, CLI `02_features.py`)
- `compute_physics_features(df)`, `compute_analytical_prior(df, rpm)` per `TEST_INFRA.md` §3.2 item 4. `df` may carry fuel descriptor columns; absent means E85 (keeps the test contract).
- Features: `I_int`, `f_H`, `N_H`, `N_QW3`, `N_QW4`, `dL_end` (0.30 D_STUB), `phi_entry = (50/D_RUN)^4`, `phi_bell`, `m_dot_choke`, `N_exh_scav`, `pi_plen`.
- Prior: VE from Helmholtz and quarter-wave terms, air capped at choke flow (216.91 kg/h), indicated torque from `air / AFR * LHV * eta_i`, FMEP subtracted, PCP from torque. Fuel changes the prior only through descriptors.

## 7. Surrogate model (`src\surrogate\`)

### 7.1 Basis
Per target, weighted masked SVD of standardized residuals (training rows only, iterative low-rank completion). K = 8 for torque (energy > 0.9996).

### 7.2 Primary: multi-fidelity GP per mode (E85 base)
`z_5(g, c) = rho_k * f25_k(c) + delta_k(g, c, s)`
- `f25_k(c)`: GP on calibration inputs **only**, fit on 25 mm curves. Per-geometry mean offset for the two 25 mm geometries, not transferred. Teaches calibration sensitivity, cannot bias geometry.
- `delta_k`: GP on 5 mm. ARD Matern-5/2 over design and selected `phi`, times Matern over calibration, times coregionalization over slices {A, B} x {h40}.
- `rho_k` prior N(1, 0.25^2). float64, jitter 1e-6 to 1e-3, Gamma lengthscale priors.

### 7.3 Fuel transfer head (E10)
`y_E10(g, c, rpm) = y_E85(g, c_E10, rpm) + Delta_fuel(x_fuel, c_E10, rpm)`
- `y_E85` is the base model evaluated at the E10 calibration.
- `Delta_fuel`: GP on paired differences (E10 minus E85 at identical geometry, calibration and speed). Inputs: calibration, fuel descriptors and rpm; **no design inputs** while only one E10 geometry exists, so it cannot invent geometry-specific fuel effects. Prior mean: the change in the analytical prior between fuels.
- Uncertainty: its GP variance is added to base variance; outside the RC6 calibration and speed range it reverts to the prior mean with inflated variance.
- When the anchor sweep exists, design inputs are added to `Delta_fuel` and Gate 1 is run for E10.
- E10 airflow: no E10 airflow data yet, so airflow `Delta_fuel` is the prior difference only, flagged.

### 7.4 Challenger: 5-member MLP ensemble
- Input: [`X_design`, `X_cat`, `X_calib`, `X_fuel`, `phi`]. 4 x 192 SiLU; outputs SVD coefficient mean, log variance, aux heads.
- Phase 1 pretrain on all rows; 25 mm total weight = 5 mm total weight; E10 rows weighted up to 10 % of the 25 mm weight. Phase 2 fine-tune on 5 mm only with the calibration trunk frozen for the first half.
- A separate small fuel head (2 x 64) on [`X_fuel`, `X_calib`, rpm embedding] mirrors §7.3 and is the only place fuel interacts.

### 7.5 Sanity gate
Grouped LightGBM on Method B; disagreement flag at `|GP - MLP| > 0.12 kW` (7,000 to 12,000 rpm).

### 7.6 Loss (MLP; GP uses likelihood, penalties as checks)
`L = L_nll + 0.1 L_aux + 0.1 L_slope + 10 L_choke + 1 L_eta`
- `L_nll`: weighted Gaussian NLL, masked points excluded.
- `L_slope`: first differences along rpm where both neighbours exist.
- `L_choke`: `relu(air - 0.995 * m_dot_choke)^2`.
- `L_eta`: band [0.24, 0.39] on `eta = P / (air / AFR * LHV)` with the fuel's own LHV and AFR; 5 mm E85 only (1.6 % of 25 mm truth falls below 0.24; E10 has no airflow data).
- Positivity on air and PCP.

### 7.7 Uncertainty and support
- Split-conformal cross-fitted over `group_id`, per fuel; E10 uses E85 quantiles scaled by `sqrt(1 + var_Delta / var_base)` until E10 holdout data exists.
- `extrapolated` = Mahalanobis `d > d99` OR design outside 5 mm support OR (fuel = E10 AND calibration outside the RC6 range).
- `fuel_validated` (per row): True for E85; False for E10 until E10 Gate 1 passes.

### 7.8 Training stability
`hw_guard.assert_gpu_safe` before device choice; fixed seeds; deterministic algorithms; AdamW, cosine lr, clip 1.0, grouped early stopping (patience 200); abort on any non-finite loss.

**T-10 notes (choices where the sections above were silent or are deviated from):**
- `L_PRI` is pinned to 230 mm in model inputs and prior; rows with another value are excluded from training.
- H40 is a per-speed additive correction above 10,000 rpm fitted on LS2 minus twin pairs, not a coregionalized GP slice (deviation from §7.2).
- Targets are centred per speed with one scalar std; mean, std and basis come from 5 mm rows. Sparse curves get MAP coefficients; 25 mm rows with fewer than 5 points are dropped from the GP.
- RC6 rows are used by the fuel head and MLP, not the GP. `calib_bound` upper/lower is read from `config\fuels.json`. Inference runs on the CPU; training uses 4 CPU threads when on the CPU.
- A training fold may hold out every 25 mm geometry (5 mm GP then has no low-fidelity mean) or leave a collinear support hull (segment check instead).

## 8. Validation (`04_validate.py`)
- Outer grouped K-fold over `group_id`; everything refit inside each fold.
- Gates 1 to 5 and literature audit per `TEST_INFRA.md`. Results are reported **per fuel**: E85 gated; E10 reported as `not_validated` with the RC6 paired-difference cross-validation error (leave-one-calibration-out) as the only E10 metric until the anchor sweep exists.
- `all_active_gates_passed` covers active gates only; E10 gates become active once E10 5 mm holdout data exists.

## 9. Screening (Milestone 2; interfaces fixed now)
- `--fuel e85|e10|both` (config default `e85`). Passes per candidate: 2 (upper, lower) per fuel; 4 for `both`.
- Objective: worst case over calibrations; for `both`, worst case over fuels by default, or a weighted mean with `--fuel-weights e85=0.5,e10=0.5`.
- Stage 1: MLP ensemble only, batched BF16 on GPU (FP32 on CPU), batch 65,536. Budget: 500k x 4 = 2M rows at a few microseconds per row is well inside 60 s.
- Stage 2 pool = top 5,000 by worst-case mean, plus top 2,000 by ensemble spread, plus top 2,000 by Mahalanobis distance. Full GP, fuel head and conformal only on this pool, in float32/float64.
- Exploit (28) needs `extrapolated=False` and, for E10 or `both`, `fuel_validated=True`. Until the anchor sweep passes, E10 screening produces rankings and Boundary/Explore picks only, and says so in its output.

**T-18 notes (choices and deviations):**
- Candidates hold L_PRI 230, L_SEC 377, L_DIFF 122.5, INJ_X 24 mm; Sobol box slightly wider than the support and Layer 2 limits.
- PCP risk is annotated (`pcp_risk_flag`), not excluded from Exploit, blind or Pareto sets: in the 5 mm truth, lower calibration C230 exceeds 75 bar on all 31 of its curves (88 to 92 bar).
- The stage 2 pool also takes the top 5,000 supported candidates by worst-case mean.
- Only stage 1 may use the GPU; stage 2 runs on the CPU. Runnable WAVE configs are not written.

## 10. Layout and ownership
`src\NN_*.py` are thin CLIs. Logic in `src\surrogate\`.

```
config\fuels.json              claude   fuel descriptors + per-fuel calibration bounds
src\02_features.py             claude
src\03_train_models.py         claude
src\04_validate.py             gemini
src\surrogate\
  contracts.py                 claude   frozen; changes via Claude
  physics.py, basis.py, gp.py, fuel.py, ensemble.py, losses.py,
  conformal.py, train.py, predict.py                          claude
  data.py, splits.py, normalize.py, metrics.py, plots.py      gemini
src\wave_config_writer.py      gemini   anchor-sweep and shortlist configs
tests\unit\...                 gemini
models\                        written by 03 only
```

### Interfaces Gemini builds against
```python
load_curves(path=DATA_WIDE, *, mesh_mm=None, fuels=("E85",)) -> CurveSet  # train_eligible only
load_h40(path=DATA_WIDE) -> CurveSet
load_rc6(paths=RC6_PATHS) -> CurveSet   # E85 + E10 paired, 25 mm, masks for missing speeds/targets
pair_fuel_rows(cs: CurveSet) -> np.ndarray  # (P, 2) index pairs E85/E10 at identical geometry, calibration
grouped_kfold(cs, k, seed) -> list[Fold]   # by group_id across fidelities and fuels
leave_runner_out(cs, l_run) -> Fold; bore_extrapolation(cs, train_bores, test_bore) -> Fold
InputScaler(bounds=INPUT_BOUNDS); TargetScaler().fit(R, mask, w)
band_rmse, pairwise_methodb_rmse, coverage  # all accept a per-row fuel label and report per fuel
```

### Interfaces Claude provides
```python
physics.compute_physics_features(df); physics.compute_analytical_prior(df, rpm)
train.fit_fold(cs, fold, cfg, device) -> Surrogate
train.fit_all(cs, h40, rc6, cfg, device, out_dir) -> Path
Surrogate.load(models_dir); Surrogate.predict(X_design, X_cat, X_calib, X_fuel, *, full_uq=True) -> Prediction
# Prediction gains: fuel_validated (N,) bool
```

## Gemini Notes
(none)
