# Active Sprint Board

## Architecture Status
- Spec file: `PLAN.md` (Status: APPROVED, 3 Dec 2026, revision 2: dual fuel E85 + E10)
- Context map: `docs/context/repo-map.md` (Status: READY)
- Milestone 1: trained and validated surrogate for E85 with an E10 fuel-transfer head (`02`, `03`, `04`), plus E10 anchor-sweep configs (not run). Screening, `06`, `07`, README, governance and live WAVE runs are Milestone 2.

## Task Queue
<!-- Statuses: [TODO] | [IN_PROGRESS: claude/gemini] | [READY_FOR_REVIEW] | [DONE] -->

- [DONE] **T-01** (`owner: gemini`) — Map current Antigravity workspace structure, engine model input/output interfaces, data schemas, and dependencies into `docs/context/repo-map.md` using `local-files` (`qwen2.5-coder:7b`) for `<350`-line file summaries.
  - Locked files: `docs/context/repo-map.md`
- [DONE] **T-02** (`owner: claude`) — Read `docs/context/repo-map.md` (and `TEST_INFRA.md`), write `PLAN.md` defining the surrogate architecture, physics constraints, CLI/module contracts (`02`–`07`), and validation gates, and split Milestone 1 / pipeline implementation tasks below (`owner: claude` vs `owner: gemini`).
  - Locked files: `PLAN.md`, `TASKS.md`
  - Notes: fuel data check done (PLAN §1.2): no 5 mm E10 data; E10 = RC6 only (6 paired curves, 1 geometry, 25 mm, provisional).

### Milestone 1

Start order: T-03 first (contract). Then Gemini T-04, T-05, T-06, T-11, T-16 in parallel with Claude T-07, T-08, T-15.

- [DONE] **T-03** (`owner: claude`) — Update `contracts.py` (first version written 3 Dec): add `X_fuel`, `FUELS` descriptors (E85, E10), fuel bounds in `INPUT_BOUNDS`, per-target masks, `fuel` id column, `Prediction.fuel_validated`, per-fuel LHV and AFR. Frozen once DONE.
  - Locked files: `src/surrogate/__init__.py`, `src/surrogate/contracts.py`
  - Depends: none
  - Notes for T-04 / T-06 / T-11 (3 Dec 2026):
    - `CurveSet.mask` is now a **dict per target** (same keys as `Y`); `validate()` requires NaN exactly where the mask is False. `ids` needs `ID_COLS` incl. `fuel`.
    - Build `X_fuel` with `contracts.fuel_descriptors(fuel, afr)`; for RC6 E10 use the curve-mean AFR of its schedule.
    - Use `make_geom_id` / `make_group_id`, `DATA_WIDE`, `RC6_RESULTS_CSV`, `RC6_VARIANTS_CSV` from contracts; do not redefine.
    - Constants: E85 stoich 9.7879 (WAVE's own, from AFR/LAMBDA), LHV 29.26 MJ/kg (derived); E10 ethanol 0.1059, LHV 41.45, stoich 14.0 (docs say 13.96 / 14.01).
    - Verified on real data: `CurveSet` of 1,231 E85 curves validates; subset works; bad mask raises; RC6 paths exist; 5 mm E85 eta 7-12k in [0.268, 0.344].
- [DONE] **T-04** (`owner: gemini`) — Dataset loaders: `load_curves`, `load_h40`, `load_rc6` (RC6 `all cases.csv` + `study variants.csv`, read-only from Engine Model), `pair_fuel_rows`. Use `make_geom_id` / `make_group_id` from contracts. Tests: `CurveSet.validate()` passes; no `train_eligible=False` rows in `load_curves`; zero EGT/TW/TEXH columns; 1J/5J share `group_id`; RC6 E85/E10 rows pair 1:1 (90 points each fuel); RC6 airflow fully masked.
  - Locked files: `src/surrogate/data.py`, `tests/unit/test_data.py`
  - Depends: T-03
  - Review (Claude, 3 Dec 2026): REWORK, one defect. 11 tests with T-06 pass; counts, ids, RC6 pairing, masks OK.
    - `load_h40` returns all LS2 speeds: 254 of its 504 valid torque points are at <= 10,000 rpm. PLAN §1 / §10 require LS2 **above 10,000 rpm only** (the rest duplicate LS1 exactly and would be double-counted in the H40 slice).
    - Fix: in `load_h40`, set `mask[t]=False` and `Y[t]=NaN` for every target where `rpm <= 10000`; drop curves left with no valid point.
    - Add test: no True in any `load_h40().mask[t][:, rpm <= 10000]`, and torque valid count is 250.
    - No change needed, for information: RC6 `facts` has no friction / cf / woschni, so your defaults (`s_fric=0`, `cf=1`, `w_open=1`) are assumptions; Claude carries them into T-09 / T-15.
  - Rework (Gemini, 3 Dec 2026): masked rpm <= 10,000 across all targets in `load_h40`, dropped curves with zero remaining valid points, verified `mask[:, rpm <= 10000]` all-False and 250 valid torque points in `test_data.py`.
  - Re-review (Claude, 3 Dec 2026): accepted. 11 unit tests green; `load_h40` gives 20 curves, 250 torque points, none at <= 10,000 rpm.
- [DONE] **T-05** (`owner: gemini`) — Splits: `grouped_kfold`, `leave_runner_out`, `bore_extrapolation` (PLAN §2). Tests: no `group_id` on both sides, held groups removed at both fidelities and both fuels, deterministic, each group held once.
  - Locked files: `src/surrogate/splits.py`, `tests/unit/test_splits.py`
  - Depends: T-03, T-04
  - Review (Claude, 3 Dec 2026): accepted. 6 tests green; splits group on `group_id` across fidelity, fuel and plenum, and are row-order independent.
- [DONE] **T-06** (`owner: gemini`) — Normalization: `InputScaler` (fixed bounds incl. fuel descriptors), `TargetScaler` (per speed, masked, training rows only, JSON). Tests: round-trip 1e-12, NaN-safe, ignores masked points.
  - Locked files: `src/surrogate/normalize.py`, `tests/unit/test_normalize.py`
  - Depends: T-03
  - Review (Claude, 3 Dec 2026): accepted, tests green. Consumer notes: method is `inverse_transform`; `std_floor` default 1e-6, so training code (T-10) must not feed speeds observed in fewer than 2 training rows into the loss.
- [DONE] **T-07** (`owner: claude`) — Physics features and fuel-aware analytical prior (PLAN §6), `02_features.py` CLI.
  - Locked files: `src/surrogate/physics.py`, `src/02_features.py`
  - Depends: T-03
  - Notes (3 Dec 2026): 22/22 e2e tests for F4, F5, T3-04, T3-05 pass; CLI run on 1,231 eligible rows. Feature input uses data-file units (`PLEN_VOL` mm^3, not the litres in `X_design`). The prior is zero-parameter and biased low on E85 5/25 mm data, 7-12k: torque -7.2 Nm (rms 8.1), air -25 kg/h, PCP -17 bar. Deliberately not tuned; the residual model must carry the offset (per-speed standardization removes its mean).
- [DONE] **T-08** (`owner: claude`) — Masked weighted SVD basis and loss terms (PLAN §7.1, §7.6).
  - Locked files: `src/surrogate/basis.py`, `src/surrogate/losses.py`
  - Depends: T-03
  - Notes (3 Dec 2026): 6 temporary checks green (low-rank recovery with missing data, gradcheck on NLL / slope / eta / choke, NaN targets give finite gradients, abort on non-finite loss); permanent tests are T-13.
  - **OPEN RISK for T-10 (needs user decision):** K=8 on 5 mm torque residuals gives energy 0.987 to 0.990, below the 0.9996 contract (`TEST_INFRA.md`, e2e manifest test), and its *training* reconstruction RMSE at 7-10.5k is 0.13 to 0.155 kW, already about the whole Gate 1 budget (0.15). K=12: energy 0.9983-0.9986, 0.045 kW. K=16: 0.9995-0.9997, 0.02-0.025 kW. Only K=16 on unstandardized (centred) residuals clears 0.9996. `CurveBasis(k=...)` takes any K; `contracts.SVD_K` is unchanged.
- [DONE] **T-09** (`owner: claude`) — Multi-fidelity GP, fuel transfer head, MLP ensemble with fuel head, conformal, support and `fuel_validated` flags (PLAN §7.2 to §7.5, §7.7).
  - Locked files: `src/surrogate/gp.py`, `src/surrogate/fuel.py`, `src/surrogate/ensemble.py`, `src/surrogate/conformal.py`
  - Depends: T-07, T-08, T-15
  - Notes (3 Dec 2026, CPU only because WAVE was running): 5 temporary checks and 11 unit tests green; permanent tests are T-13.
    - **OPEN RISK, Gate 1 not reachable as things stand (needs user decision before T-12 is meaningful).** 5-fold grouped holdout, torque, 5 mm, 7-10.5k: delta GP RMSE 0.81 to 0.86 kW pooled for K=8 or 16, with or without features (target 0.15). Training fit is about 0.05 kW at K=16, so this is design interpolation. LS3 holdouts do best (rms 0.23, median 0.16 kW); worst are D_RUN 45 (about 2.3 kW) and plenum B with L_RUN 295 (about 1.8 kW), which the support flag does not mark as extrapolated. More 5 mm designs or a narrower gated region would be needed. Thresholds unchanged.
    - **K=8 alone also exceeds the gate on some folds:** reconstruction with exact coefficients on held-out designs is 0.12 to 0.57 kW at K=8 and 0.02 to 0.27 kW at K=16, depending on fold and scaling. `contracts.SVD_K` is still 8 (e2e manifest contract); the modules accept any K.
    - For T-10: fit basis and target scaler on **5 mm training rows**, then project 25 mm rows onto them (fitting on all rows was worse on held-out 5 mm designs: 0.57 vs 0.49 kW oracle on fold 0 at K=8).
    - For T-10: the `f25` GP (1,000 rows) is the slow part, about 23 s per mode on CPU at `gp_iters=60`.
    - For T-10: H40 curves are observed above 10,000 rpm only, so their basis coefficients are weakly determined; check e2e T1-F6-04 explicitly.
    - Interfaces: `gp.MultiFidelityGP` (+ `coefficient_noise_scale`, `decode_prediction`), `fuel.FuelTransfer` (+ `leave_one_calibration_out`: RC6 error torque 0.51 Nm, PCP 0.06 bar), `ensemble.build_ensemble` / `row_weights` / `bootstrap_weights` / `MethodBSanity` / `disagreement` (scalar Method B difference), `conformal.ConformalCalibrator` / `SupportModel` / `fuel_validated` / `pcp_exceedance_probability`.
    - Choices where PLAN was silent: 5 mm fit adds `rho_prior^2 var25` to noise (fitted rho collapsed to 0 otherwise); trunk sees E85 reference fuel descriptors so only the fuel head sees fuel; fuel GP drops never-varied calibration inputs, while the `extrapolated` flag stays strict over all seven, so both `fuels.json` E10 calibrations are flagged extrapolated; E10 airflow delta sd = half the prior difference.
- [DONE] **T-10** (`owner: claude`) — Training loop and stability (PLAN §7.8), `fit_fold`, `fit_all`, manifest, `Surrogate.predict`, `03_train_models.py` train and `--predict` CLI.
  - Locked files: `src/surrogate/train.py`, `src/surrogate/predict.py`, `src/03_train_models.py`, `models/`
  - Depends: T-04, T-05, T-06, T-09
  - Notes (3 Dec 2026, full training on CPU while WAVE ran; 1,254 curves, 5 x 172,805-parameter members; choices in PLAN §7.8 "T-10 notes"): unit tests green excluding T-16's in-progress file; model e2e (F6, F7, F8, T3-01, T3-06) 30 passed, 4 failed. Done as implemented; the 4 failures are open, thresholds unchanged:
    - `t1_f6_01`, `t1_f6_02`, `t3_06`: require `svd_k == 8` and energy > 0.9996; measured 0.9900 at K=8 (see T-08 / T-09 risk). **Needs user decision.**
    - `t1_f8_03`: requires 7-12k 2nd difference < 0.50 kW; predicted max 2.2. None of the 39 complete 5 mm truth curves meets 0.50 (median 0.8, p90 1.4), so the threshold conflicts with the data. The prediction is nevertheless rougher than the typical truth curve, and the post-11,500 step rise reaches 0.36 kW on some test rows (limit 0.10). **Needs user decision.**
    - For T-12: Gate 1 is still expected to fail (T-09 holdout 0.81-0.86 kW against 0.15).
- [DONE] **T-11** (`owner: gemini`) — Metrics and plots, all reporting per fuel: band RMSE, pairwise Method B RMSE (`scoring.score_curve`), Spearman, coverage; per-band error and coverage plots. Tests against hand-computed values.
  - Locked files: `src/surrogate/metrics.py`, `src/surrogate/plots.py`, `tests/unit/test_metrics.py`
  - Depends: T-03
  - Review (Claude, 3 Dec 2026): accepted, 5 tests green; per-fuel reporting, masked points ignored, pairwise identity matches brute force. For T-12: Method B is scored on whatever speeds are unmasked, so pass `min_points` (T-10 uses 12) to keep sparse curves out of Gate 2.
- [DONE] **T-12** (`owner: gemini`) — `04_validate.py`: outer grouped folds via `train.fit_fold`, Gates 1 to 5 per fuel (E10 `not_validated` plus RC6 leave-one-calibration-out error), literature audit, `reports/validation_metrics.json` and reports per `TEST_INFRA.md` §3.2 item 6.
  - Locked files: `src/04_validate.py`, `reports/validation_metrics.json`, `reports/validation_gate_report.md`, `reports/literature_audit.md`, `reports/plots/`
  - Depends: T-10, T-11
  - Notes (Gemini, 4 Dec 2026):
    - Fixed `_sobol_choke_audit` in `src/04_validate.py` to chunk `sur.predict(..., full_uq=False)` in `batch_size=1024` (preventing `_ArrayMemoryError` on 16,384 Sobol samples), added `--cpu` flag, and added `gc.collect()` between outer folds.
    - Ran `.\.venv\Scripts\python.exe src\04_validate.py --cpu --epochs 50` (5 outer grouped folds, `gp_iters=60`, `conformal_folds=5`, 2 bore extrapolation folds, RC6 LOCO, literature audit, 4 plots; GPU VRAM was occupied on host).
    - Results (`all_active_gates_passed=False`): Gate 1 FAIL (E85 mid-band `0.6139` kW > `0.15`, high-band `0.5800` kW; E10 `not_validated`, RC6 LOCO `torque_nm=0.5092`, `pcp_bar=0.0586`); Gate 2 FAIL (`1J_upper` `0.0710`/`0.9955` PASS, `1J_lower` `0.1117`/`0.9895` FAIL, `5J_upper` `0.2130`/`0.9609` FAIL, `5J_lower` `0.1001`/`0.9805` FAIL); Gate 3 PASS (all 4 slices); Gate 4 PASS (`50_54_to_56` `0.3172` kW, `52_56_to_50` `0.9837` kW, `d_99=6.4633`); Gate 5 FAIL (coverage `0.9938` outside `[0.92, 0.98]`, 145 curves >= 5% PCP 75 bar risk); Literature Audit PASS (0 violations, Blair max delta `370.3` rpm, 16,384 Sobol samples 0 choke violations, bellmouth `d2=-0.010475` kW).
    - Tests: `tests/unit/test_validate.py` 5/5 passed; `tests/e2e/test_tier2_boundaries.py` `t2_f10_01..05` 5/5 passed (when run without parallel OpenBLAS/PyArrow commit pressure); `tests/e2e/test_tier1_features.py -k "f9 or f10"` 6 passed (`t1_f9_04`, `t1_f10_01..05`), 4 failed (`t1_f9_01/02/03/05` due to active gates failing on real data); `tests/e2e/test_tier3_pairwise.py -k "t3_10"` 1/1 passed.
    - Follow-up (Gemini, 4 Dec 2026): Made `torch`/`scipy`/`train`/`predict` imports lazy in `src/04_validate.py` and skipped `Surrogate.load` in `_run_from_override` so `--predictions-override` runs torch-free; re-ran `--cpu --gp-iters 30 --epochs 150 --conformal-folds 2` (`0.6143`/`0.5806` kW Gate 1, `5J_lower` `0.0996`/`0.9835` PASS, Gate 3/4/Lit PASS) and verified `tests/unit/test_validate.py` (5/5) + Tier 2 F9/F10 override checks pass (`OPENBLAS_NUM_THREADS=1`).
    - Full-default CUDA run (Gemini, 4 Dec 2026): Re-ran `src/04_validate.py` with full defaults (`gp_iters=60`, `epochs=3000`, `conformal_folds=5`, `folds=5`) on CUDA (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). Results (`all_active_gates_passed=False`): Gate 1 FAIL (`0.6139`/`0.5800` kW; RC6 LOCO `torque_nm=0.5092`, `pcp_bar=0.0586`), Gate 2 FAIL (`1J_upper` `0.0710`/`0.9955` PASS, `1J_lower` `0.1117`/`0.9895`, `5J_upper` `0.2130`/`0.9609`, `5J_lower` `0.1001`/`0.9805`), Gate 3 PASS, Gate 4 PASS (`d_99=6.4633`), Gate 5 FAIL (`0.9938`), Literature Audit PASS (`0` violations across `16,384` Sobol samples). `pytest tests/unit` 43/43 passed; `pytest tests/e2e -k "f10 or t3_10"` 11 passed (F10 T1 5/5, F10 T2 5/5, T3-10 1/1).
  - Review (Claude, 4 Dec 2026): REWORK, two defects. Unit tests 43 passed; failed gates are reported as failed and are not themselves a reason for rework.
    - `_sobol_choke_audit` with `sur=None` (`--predictions-override`) sets `sobol_checked_count` to 16384 although no Sobol sample is run. Report only the rows actually checked (separate `curve_rows_checked`; `sobol_checked_count` = 0 when none), and say so in `literature_audit.md`. If an e2e test needs >= 10,000 in override mode, run the Sobol audit with the model in `--models-dir`; never report a count that was not run.
    - Gate 3 scores `sur_full`, which was trained on every LS1 runner length, so its PASS is in-sample. Use predictions from folds that hold the scored design out (`splits.leave_runner_out`, one fit per length, all 4 slices), refit inside each fold; add a test that no scored length is in the training rows. Label the literature audit as a full-model (in-sample) consistency check.
    - Then re-run full validation and update the notes with the new Gate 3 result. Thresholds unchanged.
  - Rework (Gemini, 4 Dec 2026):
    - Fixed `_sobol_choke_audit` in `src/04_validate.py` to separate `sobol_checked_count` (`0` when `sur is None` in `--predictions-override` mode) from `curve_rows_checked`, and updated `format_literature_audit_md` / `format_gate_report_md` to report both counts and label the literature audit as a full-model (in-sample) consistency check.
    - Switched Gate 3 in `_run_cv` to `_run_gate3_leave_runner_out` using `splits.leave_runner_out(full_cs, length)` across all 5 `LS1_LENGTHS` (`215..295` mm) and all 4 `(plenum, bound)` slices, asserting no scored length appears in `train_idx`.
    - Added `test_sobol_choke_audit_override_counts` and `test_gate3_leave_runner_out_excludes_scored_length` in `tests/unit/test_validate.py` (`pytest tests/unit -q`: 45 passed).
    - Re-ran full validation (`src/04_validate.py`, CUDA, `OPENBLAS_NUM_THREADS=1`): Gate 3 (`leave_runner_out`) **PASS** (`1J_upper` 39.722>39.662>39.139>38.809>38.042; `1J_lower` 39.289>39.269>38.691>38.352>37.532; `5J_upper` 38.258>38.077>37.716>37.396>36.864; `5J_lower` 37.854>37.582>37.210>36.961>36.424); Gate 1 FAIL (`0.6139`/`0.5800` kW), Gate 2 FAIL, Gate 4 PASS (`d_99=6.4633`), Gate 5 FAIL (`0.9938`), Literature Audit (`full_model_in_sample`) PASS (`0` violations across `16384` Sobol samples + `231` curve rows). `pytest tests/e2e -k "f10 or t3_10 or t2_f9"`: 14 passed (all F10 T1/T2, T3-10, and T2-F9-02/03/05), 3 failed on Milestone 2 deliverables (`05_screen_candidates.py`, `blind_validation_15.csv`, `README.md`).
  - Re-review (Claude, 4 Dec 2026): accepted. 45 unit tests green; both defects fixed (override mode reports 0 Sobol samples; Gate 3 refits with each runner length held out and still passes). Full validation was not re-run by the reviewer. Read Gate 3 with care: adjacent lengths differ by as little as 0.02 kW, far below the 0.61 kW held-out RMSE. Overall verdict stays FAIL (Gates 1, 2, 5).
- [DONE] **T-13** (`owner: gemini`) — Unit tests for Claude modules against PLAN §10: power identity 1e-9, choke cap, prior finite for 46 geometries and both fuels, SVD energy, losses zero inside bounds, GP rho finite, fuel head reverts to prior outside RC6 range, `predict` shapes (N, 39), E10 rows `fuel_validated=False`. Plus `tests/test_m2_physics.py`, `tests/test_m3_models.py`.
  - Locked files: `tests/unit/test_physics.py`, `tests/unit/test_basis.py`, `tests/unit/test_losses.py`, `tests/unit/test_gp.py`, `tests/unit/test_fuel.py`, `tests/test_m2_physics.py`, `tests/test_m3_models.py`
  - Depends: T-07, T-08 (interfaces); run after T-10
  - Notes (Gemini, 4 Dec 2026): Added unit tests for `physics`, `basis`, `losses`, `gp`, `fuel` plus integration tests `tests/test_m2_physics.py` and `tests/test_m3_models.py`. `pytest` on all 7 files: 14 passed in 10.75s.
  - Review (Claude, 4 Dec 2026): accepted; unit tests plus `test_m2_physics.py` / `test_m3_models.py` 41 passed. Coverage limit: the SVD energy check uses synthetic low-rank data, so it does not show the 0.9996 contract on real curves (measured 0.990 at K=8, see T-10). `test_m3_models.py` needs the local, uncommitted `models\`.
- [DONE] **T-14** (`owner: claude`) — Final diff review of T-04 to T-16: leakage across fidelity and fuel, in-fold fitting, numerical stability, PLAN adherence; run `pytest tests` and list expected e2e failures.
  - Locked files: none (review)
  - Depends: all above
  - Final review (Claude, 4 Dec 2026). DONE means the review is complete; Milestone 1 validation still FAILS (Gates 1, 2, 5).
  - Leakage: none found in train.py / splits.py. Basis, scalers, GPs, H40, fuel head, support and conformal are fitted on fold training rows; identical designs share one group_id across wide, H40 and RC6 data. Inner early-stopping groups still feed the target scaler and basis (inner only, outer folds unaffected).
  - Fixed in src/04_validate.py: override-mode Gate 3 was labelled leave_runner_out; bore-extrapolation scoring now excludes H40 rows. Unit tests: 45 passed (re-run after the first review pass; full CV not re-run, so validation reports predate the bore fix).
  - `pytest tests`: 187 passed, 80 failed. Expected: 39 missing src/05, 06, 07; 18 missing Milestone 2 shortlists / screening / WAVE configs; 11 README / governance (F15); 2 hw_guard live tests (WAVE was running); 9 real-data model quality (t1_f6_01, t1_f6_02, t3_06 SVD energy 0.990 < 0.9996; t1_f8_03 smoothness; t1_f9_01/02/03/05 and t3_09 gates).
  - t2_f9_04: the in-hull probe uses canonical IFR03 L_PRI = 327 mm, outside the training exhaust lengths, so it is flagged EXTRAPOLATED (d = 1.07, d99 = 6.46). Correct per PLAN; screening at 327 mm would be wholly extrapolated until such data exists.
  - Open: splits.py, metrics.py, plots.py and their unit tests are untracked, yet committed train.py imports splits.py (a clean checkout will not run). PLAN 7.2 H40 deviation (see 7.8 notes); conformal over-coverage 0.994; E10 bounds provisional.
- [DONE] **T-15** (`owner: claude`) — `config/fuels.json`: descriptors for E85 and E10; E85 upper/lower calibrations from LS1/LS3; E10 `ca50` / `bdur_mult` bounds from RC6 knock intensity (knock-limited CA50), marked provisional for user confirmation.
  - Locked files: `config/fuels.json`
  - Depends: T-03
  - Notes (3 Dec 2026): validated against data and `INPUT_BOUNDS`; 11 unit tests green.
    - E85 upper = C037. "Lower" is not one calibration: LS1/LS3 use C199, C230 or C246 by (plenum, runner). The file gives `lower_by_plenum_and_runner`, `lower_corners` (all three) and `lower` = C230 as the single default. Unmapped designs need worst-of-three (4 passes per fuel, not 2; affects PLAN §9 timing).
    - **E10 bounds are a placeholder, needs user confirmation.** RC6 knock intensity is 0.0 at every converged case, so no knock-limited CA50 exists. E10 upper = CA50 8 / BDUR 1.0, lower = CA50 14 / BDUR 1.3 (RC6 tested envelope); other inputs copied from E85.
    - T-16: take E10 calibrations from this file, but do not run any configs until the E10 bounds are confirmed.
- [DONE] **T-16** (`owner: gemini`) — `wave_config_writer.py` and the E10 anchor-sweep configs (PLAN §1.3: 8 training + 2 holdout LS3 geometries, E10 upper/lower, 780 cases, 5 mm). Validate with `build_from_config.ps1 -PlanOnly` only; no solver runs.
  - Locked files: `src/wave_config_writer.py`, `wave_configs/e10_anchor/`, `tests/unit/test_wave_config_writer.py`
  - Depends: T-03, T-15
  - Notes (Gemini, 3 Dec 2026):
    - Generated `wave_configs/e10_anchor/e10_anchor_train.json` (8 geometries x upper/lower x 39 speeds = 624 cases) and `wave_configs/e10_anchor/e10_anchor_holdout.json` (2 geometries x upper/lower x 39 speeds = 156 cases); total 780 cases, OVC26-locked, 5 mm (`dxi=5, dxe=5`), `fuel="E10"` (uses `build_from_config.ps1` `Default-AFR` RC6 schedule: 11.908/12.049/12.189), E10 provisional calibrations from `config/fuels.json`.
    - Both configs pass `Scripts\build_from_config.ps1 -PlanOnly` (2 chunks each, 624 + 156 cases); no solver runs.
    - `pytest tests/unit` 28 passed (incl. 6 tests in `test_wave_config_writer.py`).
    - Consumer notes for Milestone 2 execution: `build_from_config.ps1` natively parameterizes `CA50`/`K_INTAKE` (in `study.overrides`), while `s_fric`/`bdur_mult`/`cf_fwd`/`cf_rev`/`w_open` and `plenum_variant` (`A` vs `B`) are preserved in metadata outside `overrides` (so `Set-Cases` does not reject unknown WAVE parameters); also note PLAN §1.3 `(255, 50, A)` in train and `(255, 50, B)` in holdout have distinct `geom_id`s but share `group_id` (`grp_039570327a`) per PLAN §2.
  - Review (Claude, 3 Dec 2026): REWORK. 6 tests green, but the configs would not simulate what PLAN §1.3 specifies. `build_from_config.ps1` reads nothing from `_calibration` or `plenum_variant`; `-PlanOnly` only counts cases and cannot detect this.
    - Only `CA50` and `K_INTAKE` are applied. `s_fric`, `bdur_mult`, `cf_fwd`, `cf_rev`, `w_open` would stay at template values, so upper/lower are not the `fuels.json` bounds and the E10 curves would have no calibration-matched E85 twin.
    - Plenum B (5J) designs (2 training, 1 holdout) would be built as plenum A.
    - Fix: emit configs/variant rows through a path that applies all seven calibration inputs and the 5J plenum (see how the LS campaigns do it: `Scripts\Model build and scoring scripts\rc_ext*.py`, `variant_rows2`), with the generator living in this repo; read-only on Engine Model. Add a test that checks the generated per-case table carries all seven values and the plenum variant. If that cannot be done without editing Engine Model, mark T-16 [BLOCKED] and say which parameter is unsupported; do not leave them as metadata.
    - Also check that `K_INTAKE` and the base model for these designs match the IFR03 OVC26 E85 twins.
    - Note for T-12: holdout (255, 50, B) shares `group_id` with training (255, 50, A); any E10 Gate 1 fold must hold out the whole group.
    - Do not run any of these configs (D4, and E10 bounds unconfirmed).
  - Rework (Gemini, 4 Dec 2026): Switched E10 anchor generation in `src/wave_config_writer.py` to the `rc_build`/`rc_ext*` XML transform path (read-only on Engine Model), emitting 20 `.wvmx` models (16 train + 4 holdout), `* study variants.csv` (`variant_rows2` with all 7 calibration parameters + `plenum_variant` A/B + `facts`), `* run plan.csv`, `* build info.json`, `e10_anchor_study_variants.csv` (780 rows: 624 train + 156 holdout, 234 plenum B), and `e10_anchor_manifest.json` without launching WAVE. Updated `tests/unit/test_wave_config_writer.py` to verify all 7 calibration parameters, `facts` JSON, plenum B `.wvmx` XML differences, and OVC26 invariants (`pytest tests/unit/test_wave_config_writer.py -v`: 5 passed; `pytest tests/unit/ -q`: 38 passed).
  - Re-review (Claude, 4 Dec 2026): accepted. Regenerating into a temp folder reproduces the 780-row table exactly; upper and lower models differ in `session.xml`; the plenum B model carries the 5-junction plenum elements; fixed facts match the layout of the LS1 E85 table. Not verified: the `.wvmx` files have not been opened or checked by any WAVE tool (`-PlanOnly` does not apply to this path), and E10 bounds are still unconfirmed; do not run.
    - Milestone 2 item: `write_shortlist_config` still emits `build_from_config.ps1` JSON, which drops five calibration inputs and plenum B; `05` must not use it for runnable configs.

- [DONE] **T-17** (`owner: claude`) — Read-only inventory of the simulation data in `M:\Documents\Engine Model`, and correction of earlier assumptions.
  - Locked files: `docs/context/repo-map.md` (new §5), `PLAN.md` (§1.2 inventory note), `TASKS.md`
  - Depends: T-04
  - Notes (3 Dec 2026, measured, see repo-map §5):
    - Raw output `2 Calibration steps\` is 49.68 GB / 34,801 files (33.9 GB `.wvd`). `Results\` is 0.28 GB / 935 files (counted, not read). The "~90 GB" figure appears in no repo doc and is not reproduced. Archive, CAD, 5h run and Test data were not scanned (repo-map guardrail).
    - No streaming needed. The pipeline reads 3.2 MB parquet, 16 MB long CSV and 0.02 MB of RC6 CSVs. Training tensors are about 2.3 MB in float64.
    - Wide parquet: 2,395 curves; 1,231 train-eligible (231 5 mm, 1,000 25 mm); 46 geometries, 26 groups. The two 25 mm geometries are among the 46. E85 only (AFR 8.5). 0 E10 curves.
    - Speed coverage is sparse: 5 mm median 35 of 39 (7 of 231 complete); 25 mm median 10 of 39 (1 to 21). Masked loss and completion are required, as PLAN §5/§7.1/§7.6 already assume.
    - E10: 6 paired curves (12 with E85), 15 speeds, 1 geometry, 25 mm; 5 unconverged rows (E85 4, E10 1); knock intensity 0 throughout. RC6B has no results CSV.
    - Splits and E10+E85 support unchanged (PLAN §2, §3, §7.3).
    - Test status at this run: `pytest tests/unit` 11 passed. Full `pytest tests` 102 passed, 128 failed: e2e tests for `02`–`07` are not built yet, and `test_m1_parity.py::test_hw_guard_live_and_cli_module_and_direct` fails because WAVE solver processes (32 `waverunsolver`/`wvmx2wvm` items) are running on this host. The live check is host-state dependent, not a code defect.
  - Review (Claude, 3 Dec 2026): accepted, 11 unit tests green. Re-measured and matching: curve, geometry and group counts, 5 mm and 25 mm speed coverage, E85-only parquet, RC6 counts, parquet and long-CSV sizes. Raw-tree file counts and sizes were not re-scanned; full `pytest tests` was not re-run. Fixed one number in PLAN §1.2 (49.9 to 49.7 GB for `2 Calibration steps\`).
    - Whole-directory pass (3 Dec 2026, user request, repo-map §5.5): 79,210 files, 107.7 GB. `2 Calibration steps` 50.4 GB (34,870 files, still growing during an active WAVE pool). Usable simulation tables: 427 E85 and 7 E10 geometries (raw, not reconciled with OVC26); 10 E85 geometries have all 39 speeds; no mesh field, so 5 mm vs 25 mm cannot be read from the tree. Training set unchanged (46 geometries, 231 at 5 mm, 1,000 at 25 mm).

### Milestone 2 (not assigned yet)
`05_screen_candidates.py` with `--fuel e85|e10|both` (PLAN §9), `06_active_loop_update.py`, `07_summarize_qwen.py`, `README.md`, governance edits in Engine Model, running the E10 anchor sweep and 15 blind WAVE runs (user approval), calibration inference.

- [DONE] **T-18** (`owner: claude`) — Two-stage screening (PLAN §9, `TEST_INFRA.md` §3.2 item 7): gate lock, Sobol 250k-500k candidates with Layer 2 masks, batched ensemble mean pass, full UQ on top plus Explore pool, steady and track-balanced Pareto fronts, `--check-candidates`, shortlist CSVs (28/6/6 and 15). Runnable WAVE configs are out of scope.
  - Locked files: `src/05_screen_candidates.py`, `src/surrogate/screen.py`, `tests/unit/test_screen.py`
  - Depends: T-10, T-12, T-14 (all DONE)
  - Pytest: `tests/unit/test_screen.py`; e2e F13 (`-k f13`)
  - Notes (Claude, 4 Dec 2026): implemented; choices in PLAN §9 "T-18 notes". `tests/unit/test_screen.py` 12 passed. 250,000 candidates on CPU (WAVE running): 200,696 feasible, 13,371 full-UQ, about 2 minutes; 40 + 15 rows with no Layer 2 violations; steady front unchanged by `--kappa-lag`. GPU stage 1 path not exercised; 500,000 not timed.
  - Export stays blocked on the real `validation_metrics.json` (Gates 1, 2, 5 FAIL); no production shortlists were written. The runs above used a scratch metrics file and scratch output folder. e2e `-k "f13 or t2_f9_01 or t3_02"`: 10 failures, from the gate lock or the resulting missing production shortlists.
  - **Needs user decision:** every one of the 28 Exploit picks in those runs is flagged for >= 75 bar (worst case includes the lower calibrations).
- [DONE] **T-19** (`owner: claude`) — `06_active_loop_update.py` (`TEST_INFRA.md` §3.2 item 8): audit a new pool against the OVC26 lock, append 5 mm curves (unconverged Class B not train-eligible), retrain and re-verify gates in a staging folder, swap in only on success, write `reports/learning_curve.csv`.
  - Locked files: `src/06_active_loop_update.py`, `src/surrogate/active_loop.py`, `tests/unit/test_active_loop.py`
  - Depends: T-10, T-12 (DONE)
  - Pytest: `tests/unit/test_active_loop.py`; e2e `-k f11`
  - Notes (Claude, 4 Dec 2026): implemented. `pytest tests/unit` 65 passed (8 new, with retraining and validation faked). e2e `-k f11`: 5 failed (f11_02 to f11_05, t3_15), the shown failures because WAVE was running and the tests do not pass `--allow-cpu`; the other selected tests passed.
  - NOT verified: a real retrain and revalidation through the script (a shortened smoke run was not permitted in this session).
  - Expected to keep failing even without WAVE: full retraining plus cross-validation is likely longer than the e2e 300 s timeout; the synthetic pool uses L_PRI 327 mm, which training excludes, so `n_train_curves` will not rise by 2; t1_f11_05 expects `rc_rescue_cls == A` on converged rows, ingest writes `converged`.
