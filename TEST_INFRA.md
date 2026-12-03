# TEST_INFRA.md — E2E Testing Infrastructure (`M:\Documents\Engine-Model-Surrogate\`)

## 1. Test Philosophy

1. **Opaque-Box, Requirement-Driven Verification**:
   - Every test in `tests\e2e\` treats the surrogate pipeline (`src\01_ingest_and_audit.py` through `src\07_summarize_qwen.py`, `src\hw_guard.py`, `src\scoring.py`, `wave_configs\`, and governance artifacts) as an opaque box.
   - Tests exercise **only** documented CLI flags, filesystem artifact schemas, `PROJECT.md § Interface Contracts`, and `ORIGINAL_REQUEST.md` physical/statistical acceptance criteria—never private internal helpers or implementation-specific state.
2. **Four-Tier Systematic Coverage Methodology**:
   - **Tier 1 — Feature Coverage (Category-Partition, `>= 5` tests per feature `F1`–`F15`)**: Exercises primary happy paths and core partitions across every feature (`80` planned tests `>= 75` threshold).
   - **Tier 2 — Boundary & Corner Cases (BVA, `>= 5` tests per feature `F1`–`F15`)**: Probes numeric thresholds (`0.5%` plateau, `+0.30 kW` concavity, `75.0 bar` PCP, `10,000 -> 10,250 rpm` H40 taper, `0.12 kW` disagreement, `92%–98%` PI coverage, `5%` PCP probability, `±400 rpm` Blair deviation, `6.0°–7.0°` / `>7.2°` diffuser, `3.5°` runner half-angle, `607 mm` exhaust packaging, `100 mm` `INJ_X_valve`), malformed/NaN inputs, `Class B` / `OVC13–25` / `EGT*` / `IFR Data.txt` rejections, and offline/HTTP-500 Ollama fallbacks (`81` planned tests `>= 75` threshold).
   - **Tier 3 — Cross-Feature Pairwise Interactions (`>= 15` tests)**: Verifies end-to-end data/contract handoffs between adjacent and non-adjacent pipeline stages (`16` planned tests `T3-01` through `T3-16`).
   - **Tier 4 — Real-World Application Scenarios (Workload Testing, `>= 8` scenarios)**: Executes realistic multi-step user workflows end-to-end (`8` planned scenarios `T4-S01` through `T4-S08`).
3. **Strict Non-Skipping Honesty Rule**:
   - Tests MUST NOT use `pytest.importorskip` or conditional `pytest.skip` to hide missing `.venv`, missing `src\` modules, missing `data\`/`models\`/`reports\`/`shortlists\` artifacts, or unimplemented CLI flags.
   - If a required deliverable is absent or broken, the test MUST fail cleanly with a clear diagnostic message.
4. **Zero Live WAVE Solver Execution in Pytest & Bulk-Folder Safety**:
   - Note on M4/M5 scope: while the user granted permission (`20:06 UTC` scope update) for live `OVC26` `5 mm` WAVE confirmation/validation runs inside `M:\Documents\Engine-Model-Surrogate\wave_runs\` during M4/M5 (strictly after `-BuildOnly` + `0` audit failures and serialized via `hw_guard`), the automated `tests\e2e\` pytest suite itself remains fast and safe (`-PlanOnly` / `-BuildOnly` in `tmp_path`, NEVER launching `wave.exe` or `waverunsolver` during pytest).
   - Tests NEVER recursively scan bulk binary/results directories (`Archive`, `CAD geometry`, `5h unattended run`, `Results`, `Test data`) or open `.wvd` crank-angle binaries.
   - `hw_guard.py` contention tests simulate WAVE process names via safe process-query boundaries or harmless non-WAVE dummy fixtures without spawning Ricardo WAVE.
   - `wave_configs\*.json` tests use `Scripts\build_from_config.ps1 -PlanOnly` (non-mutating) and `-BuildOnly -OutDir <tmp_path> -Overwrite` (isolated `.wvmx`/manifest generation without solver launch).
5. **Workspace Isolation for Mutating / Negative Tests**:
   - All destructive, negative, gate-failure, and active-learning mutation tests run inside `pytest`'s isolated `tmp_path` sandbox using `stage_isolated_workspace(...)` and `--out-dir` / `--workdir` CLI flags so production `data\`, `models\`, `reports\`, `shortlists\`, `HANDOVER NOTES.md`, and `EN06 Engine Simulation Design Document.xlsx` are never modified by test runs.

---

## 2. Complete Feature Inventory (`F1`–`F15`)

| ID | Feature Name | Authoritative Source | Tier 1 (`>=5`) | Tier 2 (`>=5`) | Tier 3 | Tier 4 |
|---|---|---|---:|---:|:---:|:---:|
| `F1` | Isolated `.venv` + `hw_guard.py` | `ORIGINAL_REQUEST` R1, AC; `PROJECT.md` F1 | 5 | 6 | ✓ | ✓ |
| `F2` | `scoring.py` Parity (`Method B`, `peak_new`, concavity, `75 bar`, `tau_fill`, `--kappa-lag`) | `ORIGINAL_REQUEST` R3, AC; `PROJECT.md` F2 | 6 | 6 | ✓ | ✓ |
| `F3` | `01_ingest_and_audit.py` + `OVC26` Data Hygiene & Mesh Separation | `ORIGINAL_REQUEST` R2, AC; `PROJECT.md` F3 | 6 | 6 | ✓ | ✓ |
| `F4` | `02_features.py` Nondimensional Physics Features | `ORIGINAL_REQUEST` R3; `PROJECT.md` F4 | 5 | 5 | ✓ | ✓ |
| `F5` | `02_features.py` Zero-Parameter Analytical Prior & Mechanical Power Identity | `ORIGINAL_REQUEST` R3, R4; `PROJECT.md` F5 | 5 | 5 | ✓ | ✓ |
| `F6` | `03_train_models.py` Multi-Fidelity SVD-Basis GP (`GPyTorch`, co-kriging) | `ORIGINAL_REQUEST` R4; `PROJECT.md` F6 | 5 | 5 | ✓ | ✓ |
| `F7` | `03_train_models.py` `5× PyTorch` SiLU Residual Ensemble + Aux Heads + `LightGBM` Gate | `ORIGINAL_REQUEST` R4; `PROJECT.md` F7 | 5 | 5 | ✓ | ✓ |
| `F8` | Physics Regularizers, High-RPM Noise Weighting & Split-Conformal Calibration | `ORIGINAL_REQUEST` R4; `PROJECT.md` F8 | 5 | 5 | ✓ | ✓ |
| `F9` | `04_validate.py` Validation Gates 1–5 & Error Plots | `ORIGINAL_REQUEST` R5, AC; `PROJECT.md` F9 | 5 | 5 | ✓ | ✓ |
| `F10` | `04_validate.py` Literature Consistency Audit (`reports\literature_audit.md`) | `ORIGINAL_REQUEST` R5, AC; `PROJECT.md` F10 | 5 | 5 | ✓ | ✓ |
| `F11` | `06_active_loop_update.py` Active Learning Pool Updater | `ORIGINAL_REQUEST` R5; `PROJECT.md` F11 | 5 | 5 | ✓ | ✓ |
| `F12` | `07_summarize_qwen.py` Prose-Only Reporter & Offline Deterministic Fallback | `ORIGINAL_REQUEST` R5, AC; `PROJECT.md` F12 | 5 | 5 | ✓ | ✓ |
| `F13` | `05_screen_candidates.py` Gate-Locked Layer 2 Screening & Dual Pareto Fronts | `ORIGINAL_REQUEST` R5, AC; `PROJECT.md` F13 | 6 | 6 | ✓ | ✓ |
| `F14` | Shortlists (`blind_validation_15.csv`, `wave_pool_shortlist_cycle1.csv`) & `wave_configs\*.json` | `ORIGINAL_REQUEST` R1, R5, AC; `PROJECT.md` F14 | 6 | 6 | ✓ | ✓ |
| `F15` | `README.md` & Session 4 Governance Updates (`HANDOVER NOTES.md`, `Design Document`) | `ORIGINAL_REQUEST` R1, AC; `PROJECT.md` F15 | 6 | 6 | ✓ | ✓ |
| **Total** | **`F1`–`F15` Full Pipeline** | **`ORIGINAL_REQUEST.md` & `PROJECT.md`** | **80** | **81** | **16** | **8** |

---

## 3. Test Architecture

### 3.1 Official Test Runner Command & Exit Semantics

- **Official E2E Runner Command**:
  ```powershell
  M:\Documents\Engine-Model-Surrogate\.venv\Scripts\python.exe -m pytest tests\e2e
  ```
- **Pre-`.venv` Collection Verification Command** (during parallel E2E track setup before `.venv` exists):
  ```powershell
  py -3.15 -m pytest tests\e2e --collect-only
  ```
- **Exit-Code Expectations**:
  - `0`: All collected E2E tests pass (expected in `M_final_e2e_hardening` after M1–M5 completion).
  - `1`: One or more tests failed (expected during `E2E_testing_track` before M1–M5 implementation completes—honestly reporting missing `.venv`, `src\`, `data\`, `models\`, `reports\`, or `shortlists\` without skipping).
  - `2`: Collection error or syntax/import failure in test code (MUST NEVER occur; `pytest --collect-only` must exit `0` at all times).
  - `5`: Zero tests collected (MUST NEVER occur).

### 3.2 Standardized Opaque-Box CLI & Artifact Contracts (`F1`–`F15`)

All `tests\e2e\` tests interact strictly through the following public contracts:

1. **`src\hw_guard.py` (`F1`)**:
   - Public Python API: `check_wave_processes() -> list[str]`, `assert_gpu_safe(allow_cpu_fallback: bool = False) -> str`, `WaveProcessConflictError(Exception)`.
   - Must match `wave.exe` and `waverunsolver*` case-insensitively while NOT false-positiving on Windows audio services (`WavesAudioService`, `WavesSvc64`, `WavesSysSvc64`).
   - CLI execution (`python -m src.hw_guard` or `python src\hw_guard.py`) exits `0` when idle/safe and non-zero on conflict.

2. **`src\scoring.py` (`F2`)**:
   - Public constants & API:
     - `WB`: 15-speed dict `{7000: 0.0456, 7500: 0.0770, 8000: 0.0779, 8500: 0.0936, 9000: 0.1031, 9250: 0.0684, 9500: 0.0686, 9750: 0.0666, 10000: 0.0608, 10250: 0.0647, 10500: 0.0632, 10750: 0.0580, 11000: 0.0740, 11500: 0.0625, 12000: 0.0159}` (`sum == 0.9999`), `TIE_B = 0.16`.
     - `score_curve(rpm, kw, pmax=None, kappa_lag=0.22, plen_vol_l=None, v_downstream_cm3=None) -> dict` returning `P_effB`, `pk_rpm`, `pk_new_rpm`, `penalty`, `penalty_new`, `method_b_raw`, `hole_75_85`, `concavity_kw`, `pmax_gt75`, `n_pmax_gt75`, `hi_rpm_rebound_kw`, `is_monotonic_hi`, `tau_fill_63_ms`, `tau_fill_90_ms`, `lag_penalty_kw`, `s_track`.
   - CLI: `python src\scoring.py --kappa-lag <float> ...` (default `0.22` kW/L above `1.40` L).

3. **`src\01_ingest_and_audit.py` (`F3`)**:
   - Outputs: `data\ovc26_master_long.csv`, `data\ovc26_curves_wide.parquet`, `data\data_dictionary.md`, `reports\ingest_audit_summary.json`.
   - CLI supports `--out-dir <dir>` (or `--workdir <dir>`) and `--sources` / `--extra-pool` for isolated `tmp_path` negative-rejection tests (`OVC13–25`, `IFR Data.txt`, `TORQ_COMP`, `EGT*`/`TEXH*`/`TW_*`).
   - Guarantees: zero `EGT*`/`TEXH*`/`TW_*` leak columns, `RC5` (`burn=0.90`) `ovc26_compliant=False, train_eligible=False`, zero `Class B` and zero `converged != 1` rows in `train_eligible=True`, live `r16_q*` `.log` parity for `RC5B` (`252` Class A / `18` Class B, logging `disk_convergence_csv_mismatches: 25` vs stale `227/43` CSV in `reports\ingest_audit_summary.json`) alongside `LS1A` (`183/7`), `LS1B` (`157/0`), `RC5` (`95/5`), explicit `mesh_mm in {5, 25}` separation, `plenum_variant in {"A", "B"}`, `LS2` `is_h40_taper` (`True` iff `speed_rpm > 10000`) in `ovc26_master_long.csv` / `has_h40_taper` in `ovc26_curves_wide.parquet`, canonical `RPM_GRID` (`4000..13500` by `250`, preserving `9250..10750`).

4. **`src\02_features.py` (`F4`, `F5`)**:
   - Public Python API:
     - `compute_physics_features(df_geom: DataFrame) -> DataFrame` returning `I_int`, `f_H`, `N_H`, `N_QW3`, `N_QW4`, `dL_end`, `phi_entry`, `phi_bell`, `m_dot_choke`, `N_exh_scav`, `pi_plen`.
     - `compute_analytical_prior(df_geom: DataFrame, rpm_grid: ndarray) -> dict[str, ndarray]` returning `{"torque_nm": (N, R), "air_kgh": (N, R), "pcp_bar": (N, R), "power_kw": (N, R)}` with `power_kw == torque_nm * 2*pi*rpm / 60000` to machine precision.
   - CLI supports feature/prior smoke evaluation on a geometry CSV/Parquet into an output path.

5. **`src\03_train_models.py` (`F6`, `F7`, `F8`)**:
   - Artifact contract: `models\model_manifest.json` recording `svd_k` (`8`), `svd_explained_variance_cum` (`> 0.9996`), `rpm_grid`, `coregionalized_slices`, `cokriging_fidelities` (`[25, 5]`), `cokriging_rho`, `ensemble_size` (`5`), `mlp_hidden_layers` (`[192, 192, 192, 192]`), `mlp_activation` (`"SiLU"`), `high_rpm_noise_threshold` (`11500`), `high_rpm_noise_multiplier` (`3.0`), `conformal_alpha` (`0.05`), `conformal_quantiles`, `mahalanobis_d99`, `n_train_curves`, and relative checkpoint paths (`gp_mode_files`, MLP ensemble checkpoints, LightGBM artifact).
   - Prediction CLI: `python src\03_train_models.py --predict --input <csv_or_parquet> --out <parquet_or_csv> [--models-dir <dir>] [--allow-cpu]`.
   - Prediction output columns/fields: `gp_torque_nm`, `gp_power_kw`, `gp_air_kgh`, `gp_pcp_bar`, `gp_sigma2_kw`, `mlp_power_kw`, `mlp_aleatoric_var_kw`, `mlp_epistemic_var_kw`, `volef1`, `volef2`, `pmep_bar`, `lgbm_method_b_kw`, `disagreement_kw`, `disagreement_flag`, `pi_lower_kw`, `pi_median_kw`, `pi_upper_kw`, `mahalanobis_d`, `extrapolated`, `p_pcp_ge_75bar`.

6. **`src\04_validate.py` (`F9`, `F10`)**:
   - CLI: `python src\04_validate.py [--data-path <parquet>] [--models-dir <dir>] [--out-dir <reports_dir>] [--predictions-override <path>]`.
   - `--predictions-override` Parquet schema: accepts standard `ovc26_curves_wide.parquet` truth & geometry columns (`dataset`, `L_RUN`, `D_RUN`, `PLEN_VOL`, `plenum_variant` in `{"A", "B"}`, `calib_bound`, `mesh_mm`, `train_eligible`, `BPOWKW`, `TORQSI`, `AIRKGH`, `PMAX_MAX`) paired with standard prediction columns (`gp_power_kw`, `gp_torque_nm`, `gp_air_kgh`, `gp_pcp_bar`, `gp_sigma2_kw`, `mlp_power_kw`, `pi_lower_kw`, `pi_median_kw`, `pi_upper_kw`, `mahalanobis_d`, `extrapolated`, `p_pcp_ge_75bar`) with zero special test-only override columns.
   - Outputs: `reports\validation_metrics.json`, `reports\validation_gate_report.md`, `reports\literature_audit.md`, `reports\plots\*.png`.
   - `validation_metrics.json` contract: `all_active_gates_passed: bool`, `gates: {"gate_1", "gate_2", "gate_3", "gate_4", "gate_5", "literature_audit"}` with exact metrics (`midband_rmse_kw`, `highband_rmse_kw`, per-slice `pairwise_rmse_kw` & `spearman_rho`, `215>235>255>275>295` per slice, `50_54_to_56` & `52_56_to_50` & `d_99`, `empirical_coverage_95` & `pcp_75bar_flag_threshold`, `max_blair_peak_delta_rpm`, `peak_shift_monotonic`, `choke_violations`, `sobol_checked_count`, `diminishing_returns_above_52mm_passed`, `total_violations`), and `plots` list.

7. **`src\05_screen_candidates.py` (`F13`, `F14`)**:
   - CLI: `python src\05_screen_candidates.py [--kappa-lag <float>] [--n-candidates <int>] [--out-dir <dir>] [--metrics <json>] [--models-dir <dir>] [--allow-cpu] [--check-candidates <csv>]`.
   - Gate lock: refuses shortlist export (`exit != 0`) if `validation_metrics.json` is missing or `all_active_gates_passed != True`, leaving any existing `shortlists\` untouched.
   - Outputs: `shortlists\blind_validation_15.csv` (`15` rows), `shortlists\wave_pool_shortlist_cycle1.csv` (`40` rows = `28 Exploit + 6 Boundary-Bridge + 6 Explore`), dual Pareto summaries, and `wave_configs\*.json` (`build_from_config.ps1`-compatible absolute `output_folder` under `M:\Documents\Engine-Model-Surrogate\`, `OVC26` locked, `INJ_X` head-datum inside `L_TAP`, `ST_DD = round(38.8 - D_RUN, 2)`).

8. **`src\06_active_loop_update.py` (`F11`)**:
   - CLI: `python src\06_active_loop_update.py --pool_dir <path> [--workdir <dir>]`.
   - Audits `OVC26` compliance (`Cd=0.92`, `burn=1.00`, manual cams `-206..62 / -53..199`, no `IFR Data.txt`/comp-torque/`EGT*` leak), filters `Class B`, appends `Class A` `5 mm` curves, retrains, re-verifies Gates `1–5`, and updates `reports\learning_curve.csv` (or active-learning log).

9. **`src\07_summarize_qwen.py` (`F12`)**:
   - CLI: `python src\07_summarize_qwen.py [--metrics <json>] [--out <md>] [--use-llm] [--ollama-url <url>]`.
   - Defaults to deterministic zero-LLM Markdown generation directly from locked `validation_metrics.json` (making zero Ollama/LLM network calls). When `--use-llm` is explicitly passed, invokes local Ollama `qwen3:8b` strictly for prose formatting without numerical recalculation, and falls back deterministically (exit `0`) when Ollama is unreachable or returns HTTP 500 / empty response; fails cleanly on missing/malformed/incomplete JSON.

10. **Governance & WAVE Config Verification (`F14`, `F15`)**:
    - `Scripts\build_from_config.ps1 -Config <json> -PlanOnly` (and `-OutDir <tmp> -BuildOnly -Overwrite`).
    - `M:\Documents\Engine-Model-Surrogate\README.md`, `m:\Documents\Engine Model\HANDOVER NOTES.md` (Session 4 append after line 1012), `m:\Documents\Engine Model\Documentation\EN06 Engine Simulation Design Document.xlsx` (`Overview` row `>= 41`, `Results 14-29 Nov` row `>= 39`), and `m:\Documents\Engine Model\Archive\Design Document backups\EN06 Engine Simulation Design Document_backup_2026-12-*.xlsx`.

### 3.3 Directory Layout

```text
M:\Documents\Engine-Model-Surrogate\
├── TEST_INFRA.md                     # This specification
├── TEST_READY.md                     # Published only when E2E Tiers 1-4 pass gate review
└── tests\
    └── e2e\
        ├── conftest.py               # Shared constants, Golden Curves 1-4, sandbox & server fixtures
        ├── test_tier1_features.py    # Tier 1 Feature Coverage (>= 75 tests; 80 planned)
        ├── test_tier2_boundaries.py  # Tier 2 Boundary & Corner Cases (>= 75 tests; 81 planned)
        ├── test_tier3_pairwise.py    # Tier 3 Cross-Feature Pairwise Matrix (16 tests)
        └── test_tier4_scenarios.py   # Tier 4 Full E2E Application Scenarios (8 scenarios)
```

---

## 4. Tier 3 — Cross-Feature Pairwise Matrix (`T3-01` through `T3-16`)

| Test ID | Feature Pair | Pipeline Boundary Crossed | Verification Objective |
|---|---|---|---|
| `T3-01` | `F1 × F6` | `hw_guard` ↔ `03_train_models` | Simulated active `wave.exe` blocks GPU training (`WaveProcessConflictError` / non-zero exit) unless CPU fallback allowed. |
| `T3-02` | `F1 × F13` | `hw_guard` ↔ `05_screen_candidates` | Simulated active `waverunsolver` blocks GPU screening unless `--allow-cpu` is specified. |
| `T3-03` | `F2 × F3` | `scoring` ↔ `01_ingest_and_audit` | Ingested `Class A` `LS1A` & `RC5B` curves from `ovc26_curves_wide.parquet` scored by `scoring.py` match `rc4b_score.method_b` & `ls1_score` to `< 1e-6 kW`. |
| `T3-04` | `F3 × F4` | `01_ingest_and_audit` ↔ `02_features` | Unique geometries from `ovc26_curves_wide.parquet` feed into `compute_physics_features` with zero `NaN`/`Inf` and correct `N_QW3`/`N_QW4` ordering. |
| `T3-05` | `F4 × F5` | Nondim features ↔ Analytical prior | Varying `D_RUN` (`50 -> 56 mm`) and `L_RUN` (`295 -> 215 mm`) shifts `compute_analytical_prior` peak RPM and choke ceiling monotonically while preserving $P = \tau \cdot 2\pi \cdot \text{RPM}/60000$. |
| `T3-06` | `F3 × F6` | `5mm/25mm` split ↔ `SVD-GP` co-kriging | Ingested `5 mm` and `25 mm` datasets train multi-fidelity SVD-GP (`K=8`, `>99.96%` variance) with explicit fidelity indicator and zero `EGT`/`Class B` leakage. |
| `T3-07` | `F5 × F7` | Analytical prior ↔ `5×MLP` + `LightGBM` | `5×MLP` residual predictions added to $\mu_{\text{phys}}$ preserve `VOLEF1`/`VOLEF2`/`PMEP` bounds and trigger `LightGBM` disagreement gate at `> 0.12 kW`. |
| `T3-08` | `F6 × F8` | `SVD-GP`/`MLP` ↔ Physics regularizers & conformal | Predictions satisfy `<= 0.995 m_dot_choke`, `eta_brake in [0.24, 0.39]`, `3×` noise `> 11.5k rpm`, and ordered split-conformal intervals. |
| `T3-09` | `F2 × F9` | `scoring` ↔ `04_validate` | `04_validate.py` uses canonical `Method B` scoring on whole-geometry holdouts for Gate 2 (`<= 0.10 kW`, $\rho \ge 0.95$) and Gate 3 (`215>235>255>275>295`). |
| `T3-10` | `F5 × F10` | Analytical prior / Surrogate ↔ Literature Audit | `04_validate.py` verifies Blair `±400 rpm` & peak-shift monotonicity, zero `Cd=0.92` choke violations, and $\partial^2/\partial D^2 < 0$ above `52 mm`. |
| `T3-11` | `F9 × F12` | `validation_metrics.json` ↔ `07_summarize_qwen` | `07_summarize_qwen.py` emits exact locked JSON numbers (zero recalculation) under default zero-LLM mode and `--use-llm` offline fallback (`http://127.0.0.1:59999`). |
| `T3-12` | `F9 × F13` | Validation gate lock ↔ `05_screen_candidates` | Passing `validation_metrics.json` unlocks export; flipping any gate to `false` blocks shortlist export with non-zero exit. |
| `T3-13` | `F2 × F13` | `tau_fill` + `--kappa-lag` ↔ Dual Pareto fronts | Changing `--kappa-lag` shifts track-balanced Pareto `s_track` rankings while leaving steady-state `Method B` Pareto picks invariant. |
| `T3-14` | `F13 × F14` | Layer 2 masks ↔ `shortlists` & `wave_configs` | Candidates in `blind_validation_15.csv` and `wave_pool_shortlist_cycle1.csv` satisfy Layer 2 masks and map 1:1 into `wave_configs\*.json` passing `build_from_config.ps1 -PlanOnly`. |
| `T3-15` | `F3 × F11` | `01_ingest_and_audit` ↔ `06_active_loop_update` | `06_active_loop_update.py --pool_dir` rejects non-OVC26 / `Class B`-only pools and accepts valid `OVC26` `5 mm` `Class A` pools, retraining & re-verifying Gates 1–5. |
| `T3-16` | `F10 × F15` | Literature audit & gates ↔ `README.md` & governance | Gate `1–5` & Literature Audit metrics in `README.md` match `validation_metrics.json` and `literature_audit.md`, alongside WAVE-confirmation disclaimer. |

---

## 5. Tier 4 — Real-World Application Scenarios (`T4-S01` through `T4-S08`)

| Scenario ID | Workflow Title | Scope & Isolation | Core Assertions |
|---|---|---|---|
| `T4-S01` | Cold-Start Full Artifact & Contract Integrity Audit | End-state read-only check of `M:\Documents\Engine-Model-Surrogate\` | `.venv` imports succeed; `ovc26_master_long.csv`, `ovc26_curves_wide.parquet`, `models\*`, `validation_metrics.json` (`all_active_gates_passed==True`), `shortlists\*` (`15` & `40` rows), `wave_configs\*.json`, and `README.md` all pass parity & integrity checks. |
| `T4-S02` | Fresh `OVC26` Ingestion → Parity Scoring → Feature & Prior Flow | Isolated `tmp_path` output dir against real `M:\Documents\Engine Model\` CSVs | Exit `0` across stages; zero `EGT`/`Class B`/`RC5` leaks; `Method B` matches `rc4b_score.py` to `< 1e-6 kW`; $P = \tau \cdot 2\pi \cdot \text{RPM}/60000$ to `1e-9`; `250 rpm` `9250..10750` preserved. |
| `T4-S03` | Surrogate Inference → Gate-Failure Lock → Gate-Pass Shortlist + WAVE Config Flow | Isolated `tmp_path` sandbox | Failing `validation_metrics.json` blocks `05_screen_candidates.py` (non-zero exit, sentinel untouched); passing JSON exports dual Pareto fronts, `15` blind rows, `40` (`28+6+6`) Cycle 1 rows with `(4, 1, 8)` Exploit spacing, and `-PlanOnly`-valid `wave_configs`. |
| `T4-S04` | `--kappa-lag` Sensitivity Sweep (`0.0`, `0.22`, `0.60`) | Isolated `tmp_path` output dirs | Steady-state `Method B` top picks and `tau_fill` remain invariant; `s_track` and track-balanced Pareto front shift monotonically away from `> 1.40 L` plenums as `--kappa-lag` rises. |
| `T4-S05` | Active Learning Cycle 1 Pool Update — Reject Non-OVC26 vs Accept Valid `OVC26` `5 mm` `Class A` | Isolated `tmp_path` workspace | Rejects `Cd=0.96`/`burn=0.90`/`EGT` leak pool without mutating data/models; accepts valid `5 mm` `Class A` pool (filtering `Class B`), retrains, re-verifies Gates 1–5, and updates learning-curve log. |
| `T4-S06` | Zero-LLM Default & `--use-llm` Offline/HTTP-500 Fallback (`07_summarize_qwen.py`) | Isolated `tmp_path` + closed port / HTTP 500 | Exits `0` in default zero-LLM mode and under `--use-llm` when Ollama is offline/HTTP-500; generates deterministic Markdown matching exact `validation_metrics.json` tokens (zero recalculation) with explicit WAVE-confirmation disclaimer. |
| `T4-S07` | Hardware Power Isolation Guard Under Simulated WAVE Contention | External subprocess + safe process-table mock (zero real `wave.exe`) | GPU execution blocked (`WaveProcessConflictError` / non-zero exit) when simulated `wave.exe` / `waverunsolver` is active; succeeds cleanly with `--allow-cpu`; real `WavesAudioService` does NOT false-trigger. |
| `T4-S08` | End-to-End `wave_configs` → `build_from_config.ps1 -BuildOnly` → `.wvmx` XML Lock + Governance Audit | Isolated `tmp_path` `-OutDir` + read-only governance audit | Built `.wvmx` (`session.xml`) confirms manual cams (`-206..62`, `-53..199`), `CD_THR=0.92`, `burn=1.0`, valid `INJ_X` inside `L_TAP`, `ST_DD=38.8-D_RUN`; `HANDOVER NOTES.md` & `EN06 Engine Simulation Design Document.xlsx` + backup accurately cite `M:\Documents\Engine-Model-Surrogate\`. |

---

## 6. Coverage Thresholds

| Tier | Minimum Required | Planned in Suite | Status |
|---|---:|---:|---|
| Tier 1 (`test_tier1_features.py`) | `>= 75` (`>= 5` × 15 features) | `80` | Planned |
| Tier 2 (`test_tier2_boundaries.py`) | `>= 75` (`>= 5` × 15 features) | `81` | Planned |
| Tier 3 (`test_tier3_pairwise.py`) | `>= 15` | `16` | Planned |
| Tier 4 (`test_tier4_scenarios.py`) | `>= 8` (`max(5, 15 // 2)`) | `8` | Planned |
| **Total E2E Suite** | **`>= 173`** | **`185`** | **Planned** |
