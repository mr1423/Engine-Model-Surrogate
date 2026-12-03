# Engine-Model-Surrogate — Workspace & Interface Map (`T-01`)

Generated: 2026-12-03 (`owner: gemini`, with `<350`-line file summaries delegated to `local-files` MCP `qwen2.5-coder:7b` and schema/AST spot-checks verified against disk).

---

## 1. Directory Tree & Current Implementation Status

### 1.1 `M:\Documents\Engine-Model-Surrogate\` (Active Project Root)

| Path | Lines / Size | Status | Role & Verified Summary |
|---|---:|---|---|
| `AGENTS.md` | 20 lines | Active | Shared multi-agent protocol (`TASKS.md` file-locking; mandatory `local-files` & `ollama-handoff` offloading to `qwen2.5-coder:7b`). |
| `CLAUDE.md` | 15 lines | Active | Claude role: Lead Architect (`PLAN.md` & `TASKS.md`), ML/physics core logic, numerical stability, diff review. |
| `GEMINI.md` | 13 lines | Active | Gemini role: Repo Explorer (`docs/context/`), data pipelines, feature/eval scaffolding, plots, pytest suites. |
| `TASKS.md` | 12 lines | Active | Sprint board (`T-01` DONE; `T-02` queued for Claude). |
| `pyproject.toml` / `uv.lock` | 32 lines / 103 KB | Built | Python `>=3.12,<3.13` (`uv`, `package = false`, PyTorch `cu126` wheel index, `pytest` configured on `tests/`). |
| `.venv\` | — | Built | Installed Python 3.12 virtualenv with CUDA (`torch 2.14.1+cu126`, `gpytorch 1.15.2`, `lightgbm 4.7.0`, etc.). |
| `src\__init__.py` | 1 line | Built | Package marker. |
| `src\hw_guard.py` | 245 lines | Built (M1) | Hardware power isolation: `check_wave_processes()`, `assert_gpu_safe(allow_cpu_fallback=...)`, `main()` (`--json`, `--allow-cpu-fallback`). Blocks `wave.exe`, `bigwave.exe`, `waverunsolver*`, and Python wrappers invoking `waverunsolver`/`wvmx2wvm`; excludes false positives (`WavesAudioService.exe`, `WavesSvc64.exe`, `WavesSysSvc64.exe`, `WaveBuild.exe`, `pytest`). Raises `WaveProcessConflictError`. |
| `src\scoring.py` | 371 lines | Built (M1) | Deterministic mechanical identity & competition scoring: `brake_power_kw(torque_nm, rpm)`, `interp_curve`, `method_b`, `is_true_torque_hole`, `minimax_short_runner_passes`, `score_curve`, CLI `main()`. |
| `src\01_ingest_and_audit.py` | 1,137 lines | Built (M1) | Ingests `RC5`, `RC5B`, `LS1A`, `LS1B`, `LS2`, `LS3`, `RC4B`, `RC4C`; enforces `OVC26` lock (`Ovc26ComplianceError`), strips `EGT*`/`TEXH`/`TW_*` columns, classifies unconverged logs via `<ID> run plan.csv` into `Class A` vs `Class B`, separates `5 mm` and `25 mm` meshes, and supports `audit_and_ingest_pool()` for active learning. |
| `data\data_dictionary.md` | 64 lines | Generated | Column names, units, `OVC26` lock assertions, mesh fidelity tags, and `Class A`/`B` convergence rules. |
| `data\ovc26_master_long.csv` | 16.29 MB | Generated | Audited long table: `37,281` rows × `66` columns (`1` row per `case × RPM`). |
| `data\ovc26_curves_wide.parquet` | 3.21 MB | Generated | Wide curve table: `2,395` rows × `52` columns (`42` scalar metadata/input columns + `10` Arrow `list` vector columns over the 39-point `4,000–13,500 rpm` grid). |
| `reports\ingest_audit_summary.json` | 348 lines | Generated | Machine-readable ingest & hygiene scorecard (`0` EGT/TW leaks, `0` non-OVC26 or Class B leaks in `train_eligible`, `231` `5 mm` + `1,000` `25 mm` `train_eligible` curves). |
| `TEST_INFRA.md` | 152 lines | Built | Opaque-box 4-tier E2E test contract covering 15 features (`F1`–`F15`) across `hw_guard`, `scoring`, and `01`–`07`. |
| `tests\test_m1_parity.py` | 1,140 lines | Built (M1) | `34` M1 unit/parity tests (`33/34` pass live; `test_hw_guard_live_and_cli_module_and_direct` fails only when live `wave.exe` solvers are actively running on the host, as `LS4+INT1` currently is). |
| `tests\e2e\` | 4 files + `conftest.py` | Built | `185` opaque-box tests: `test_tier1_features.py` (`80`), `test_tier2_boundaries.py` (`81`), `test_tier3_pairwise.py` (`16`), `test_tier4_scenarios.py` (`8`). Tests targeting `02`–`07` await implementation. |
| `PLAN.md` | — | **Missing** | To be authored by Claude in `T-02`. |
| `src\02_features.py` .. `src\07_summarize_qwen.py` | — | **Missing** | Pipeline stages `02` (physics features & analytical prior), `03` (hybrid SVD-GP + 5-MLP + LGBM training), `04` (Gates 1–6 & `literature_audit.md`), `05` (Sobol screening, Pareto fronts, shortlists & WAVE configs), `06` (active-loop update), `07` (deterministic report + optional local LLM prose formatter). |
| `models\`, `shortlists\`, `README.md` | — | **Missing** | Target output directories & top-level user documentation yet to be generated. |

### 1.2 Key Reference Interfaces in `M:\Documents\Engine Model\` (Read-Only Source Repo)
*(Guardrail: never recursively scan `Archive`, `CAD geometry`, `5h unattended run`, `Results`, or `Test data`; never launch WAVE solvers without `-BuildOnly` + audit first and `hw_guard` serialization.)*

- **Physics & Geometry Reference:** `README.md`, `IFR03 model and sweep reference.md` (duct topology, `Locked exhaust V2` `L_PRI + L_SEC <= 607 mm` / `642 mm` envelope, `D_PORT = 38.8 mm`, `19 mm` restrictor), `HANDOVER NOTES.md`, `Documentation\EN06 Engine Simulation Design Document.xlsx`, `Documentation\Surrogate model plan (2 Dec 2026).md`.
- **WAVE Scoring, Audit & Builder Scripts (`Scripts\`):**
  - `Scripts\Model build and scoring scripts\rc4b_score.py`: Canonical `Method B` competition residency weights (`WB`, 15 speeds `7,000–12,000 rpm`), peak penalty (`-0.25 kW / 1,000 rpm` above `10,500 rpm` for peak in `9,000–12,000 rpm`), tie band (`0.16 kW` corner / `0.35–0.40 kW` minimax).
  - `Scripts\Model build and scoring scripts\rc_ext2.py`, `rc_ext4.py`, `rc_ext6.py`, `rc_audit2.py`, `rc_rescue.py`: Canonical `OVC26` lock transforms, `5J` plenum (`t_plenum5`: 5 junctions + four `95 mm × D50` links), `H40` high-RPM combustion taper (`burn0=1.00`, `kb=0.020`, `kdur=2.2`, `kca=1.0` above `10,000 rpm`), and `.log` convergence rescue (`Class A` `>=5` consecutive `MET` cycles vs `Class B` oscillating).
  - `Scripts\build_from_config.ps1` & `Scripts\model_library.ps1`: Offline JSON-to-`.wvmx` campaign builder (`-BuildOnly`, `-PlanOnly`) required for shortlist WAVE config exports.
  - `Scripts\shift_points.py`: Upshift calculator for Ninja 400 (`EX400`) gear ratios `[41/14, 37/18, 34/21, 32/24, 30/26, 28/27]` using wheel-force crossover up to `rev_limit_rpm`.
  - `Scripts\restrictor_choke_model.py`: Pulsed/isentropic restrictor sonic choke reference (`0.06025 kg/s` ceiling at `Cd = 0.92`, `19.0 mm`, `0.9785 bar`, `293.15 K`).
- **Source & Newly Added `2 Calibration steps\` Campaigns:**
  - Ingested in `data\`: `RC5` (`5 mm`, `burn=0.90` structural corners), `RC5B` (`5 mm`, 9 designs × 9 interim `RC4C` calibrations), `LS1A` / `LS1B` (`5 mm`, `1J`/`5J` plenums, `215–295 mm` on `2.6 L`), `LS2` (`5 mm`, `H40` taper), `LS3` (`5 mm`, `D_RUN` `52, 54, 56 mm`), `RC4B` / `RC4C` (`25 mm`, 250-sample LHS recalibrations).
  - **New campaigns present on disk (2 Dec 2026, active on host):** `2026-12-02 LS4 short runners 155-205 mm, plenum A, 5 mm`, `2026-12-02 INT1 intake ideas S2-S6 on OVC26, 5 mm`, and `2026-12-02 LS4+INT1 pool launcher` (currently running `16` WAVE workers on host—`hw_guard.py` actively detects them).

---

## 2. Engine Model Input Features, Lock Constants & Target Outputs

### 2.1 Strict `OVC26` Lock Constants (`IFR03` Baseline)
- **Restrictor:** Throat diameter `19.0 mm`, empirical discharge lock `CD_THR = 0.92`.
- **Combustion & Fuel:** `BURN = 1.00` (except `RC5` `0.90` and `LS2` `H40` `>10k rpm`, both excluded from baseline `train_eligible`), `E85` (`AFR = 8.5`, stoich `~9.765`, density `0.785 kg/L`).
- **Ambient (`IFR03`):** Dry `P_AMB = 0.9785 bar` (`97.85 kPa`), `T_AMB = 293.15 K`. (`FSUK25` uses humid `0.9610 bar` / `291.65 K`; `STOCK` uses `E10` `AFR = 12.745`—both `non-IFR03` and excluded from `train_eligible`.)
- **Valvetrain & Walls:** Manual zero-lift cam timing (`-206..+62 deg` intake = `268 deg`, `-53..+199 deg` exhaust = `252 deg`, inner seat `25.5 / 21.0 mm`) and `RC1-D` fixed wall temperatures (`TW_HEAD 388.15 K`, `TW_RUN 338.15 K`, `TW_PLEN 323.15 K`, `TW_RES 308.15 K`, exhaust ports `500 K`, 70 mm bore cylinder conduction rescale).

### 2.2 Continuous & Categorical Input Features (in `data\`)
1. **Intake, Plenum & Exhaust Geometry (`13` continuous parameters):**
   - `L_RUN` (`mm`): Physical runner length from plenum wall to machined head face (`215–295 mm` in `RC5B`/`LS1`–`LS3`; `8 mm` plenum stub + conical taper `L_RUN - 8 - L_TAP` + straight head dwell `L_TAP`, plus `88 mm` internal head port to valve seat).
   - `D_RUN` (`mm`): Plenum-stub & cone-start bore (`45–56 mm` in current data; port end fixed at `D_PORT = 38.8 mm` via `ST_DD = 38.8 - D_RUN` so zero bore step).
   - `ST_DD` (`mm`): Cone diameter delta across `RUNNER_STRAIGHT` (`38.8 - D_RUN` on plenum-end tapers).
   - `L_TAP` (`mm`): Head-end straight dwell / taper segment length (`27` or `65 mm`).
   - `BELL_R` (`dimensionless R/D`): Bellmouth lip radius ratio (baseline `0.25`; axial flare `BELL_R * D_RUN` sits inside plenum).
   - `INJ_X` (`mm`): Injector distance upstream of head face (`24 mm` in existing WAVE templates; check unit/datum rule carefully in `05_screen_candidates.py` where spec notes port-injection rule vs template parameter).
   - `PLEN_VOL` (`mm^3`, `0.8e6–2.6e6` in current data; `0.8–3.2 L` feasible domain) and `PLEN_D` (`mm`, `146.87 * (PLEN_VOL / 2.2e6)**(1/3)`).
   - `L_DIFF` (`mm`, baseline `122.5`), `L_CP` (`mm`, baseline `220`), `D_CP` (`mm`, baseline `58`): Restrictor diffuser and charge-pipe geometry.
   - `L_PRI` (`mm`, baseline `230`, `270` in `P+40`) and `L_SEC` (`mm`, baseline `377`): Exhaust primary and secondary lengths (`L_PRI + L_SEC <= 607 mm` packaging rule; primary bore `28.6 -> 30.7 mm`, secondary bore `47 mm`).
2. **Calibration / Regime Conditioning Inputs (`7` continuous + `4` structural tags):**
   - Continuous LHS calibration knobs (`RC4B`/`RC4C`/`RC5B`/`LS1`–`LS3`): `s_fric` (Chen-Flynn linear interpolation factor between `LO_F=[0.3, 0.005, 325, 0.2]` and `HI_F=[0.5, 0.006, 600, 0.2]`), `bdur_mult` (Wiebe duration multiplier), `ca50` (`deg ATDC`), `cf_fwd`, `cf_rev` (valve flow scales), `w_open` (Woschni open-cycle multiplier), `K_INTAKE` (lumped intake loss on `TB_out`).
   - Structural / regime tags: `plenum_variant` (`'A'` = `1J` single junction, `'B'` = `5J` five junctions), `calib_bound` (`'upper'`, `'lower'`, `'interim'`, `'lhs'`, `'rc5_corner'`), `has_h40_taper` / `is_h40_taper` (`bool`), `mesh_mm` (`5` vs `25`).

### 2.3 Target Output Curves & Derived Metrics
- **Primary Curve Targets (predicted across the 39-speed `4,000–13,500 rpm` grid, `250 rpm` step):**
  1. `TORQSI` (`N.m`): Brake torque $\boldsymbol{\tau}_{\text{Nm}}(\text{RPM})$ — Brake power is **never** predicted directly; it is computed deterministically via $P_{\text{kW}}(\text{RPM}) = \tau_{\text{Nm}}(\text{RPM}) \cdot 2\pi \cdot \text{RPM} / 60,000$ (`scoring.brake_power_kw`).
  2. `AIRKGH` / `net_air_kgh` (`kg/h`, convert `/ 3600` for `kg/s`): Trapped / net restrictor mass airflow (`net_over_gross ≈ 1.000` within `0.05%` on `IFR03`; `AIRKGH` is populated for every row in wide Parquet while `net_air_kgh` is populated where `.wvd` net-air CSVs exist).
  3. `PMAX_MAX` (`bar`, `max(PMAXSI1, PMAXSI2)`): Peak cylinder pressure curve for the `75 bar` structural limit gate (`F1`).
- **Auxiliary Multi-Task Curve Heads (for the `5 × MLP` Deep Ensemble):**
  - `VOLEF1`, `VOLEF2` (`dimensionless`): Cylinder 1 & 2 volumetric efficiency.
  - `PMEPSI` (`bar`): Pumping mean effective pressure.
- **Additional Columns in `ovc26_master_long.csv` (audit/reference only):**
  - `BPOWKW`, `PMAXSI1`, `PMAXSI2`, `AFTRAP`, `BSFCSI`, `BMEPSI`, `IMEPSI`, `FMEPSI`, `VOLEFD`, `PINT` (`bar` plenum mean pressure), `PEXH`, `CA50_act`, `LAMBDA`, `RESID1`, `RESID2`, `cycles_used`.
  - **Hard-stripped everywhere (`0` leaks):** `EGT_PRIMARY_OUT_1`, `EGT_PRIMARY_OUT_2`, `EGT_COLLECTOR_OUT`, `TEXH`, `TW_PLENUM`, `TW_INTAKE_PORT`, `TW_INTAKE_PORT_SPLIT`, `TW_EXH_PORT`, `TW_EXH_PORT_MERGE`, `IFR Data.txt`, and competition-log torque channels.
- **Deterministic Post-Processing Scores (`src\scoring.py`):**
  - `P_effB`, `peak_penalty`, `method_b_raw = P_effB - peak_penalty`, `peak_rpm` (with optional `0.5%` plateau rule), `concavity_kw` / `is_true_torque_hole` at `8,000 rpm`, `tau_fill` pneumatic plenum lag, and `S_track` (`--kappa-lag`, default `0.22 kW/L` above `1.40 L`).

---

## 3. Data Formats & Dataset Counts (`reports\ingest_audit_summary.json`)

- **`data\ovc26_master_long.csv`:** UTF-8 CSV, `37,281` rows × `66` columns.
- **`data\ovc26_curves_wide.parquet`:** PyArrow Parquet, `2,395` rows × `52` columns. Each row is one `(dataset, file, model, variant, design)` curve on the fixed 39-element speed grid `[4000, 4250, ..., 13500]`:
  - `converged_mask`: `list<bool>` (length 39; `True` where that speed was solved and converged). Note: campaigns on sparser speed grids (e.g. `LS2`/`LS3` with 28 speeds: `500 rpm` steps `4,000–9,500` and `250 rpm` steps `9,750–13,500`; `RC4B`/`RC4C` `IFR03` with 21 speeds `G_W_IFR03`) have `NaN` at unrun grid slots and `converged_mask[i] == False`—**models and SVD decomposition must mask or handle partially observed 39-point grids cleanly!**
  - `TORQSI`, `BPOWKW`, `AIRKGH`, `PMAXSI1`, `PMAXSI2`, `PMAX_MAX`, `VOLEF1`, `VOLEF2`, `PMEPSI`: `list<double>` (length 39).

| Dataset | Mesh | Total Rows | `IFR03` Rows | Converged | Unconv (`Class A` / `B`) | `train_eligible` Rows | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `RC5B` | `5 mm` | 3,159 | 3,159 | 2,889 | 270 (`252` / `18`) | **2,889** (`81` curves) | 9 designs × 9 interim calibrations × 39 speeds |
| `LS1A` | `5 mm` | 1,755 | 1,755 | 1,565 | 190 (`183` / `7`) | **1,565** (`45` curves) | `1J` plenum, `215–295 mm` on `2.6 L`, 39 speeds |
| `LS1B` | `5 mm` | 1,755 | 1,755 | 1,598 | 157 (`157` / `0`) | **1,598** (`45` curves) | `5J` plenum, `215–295 mm` on `2.6 L`, 39 speeds |
| `LS3` | `5 mm` | 1,680 | 1,680 | 1,496 | 184 (`178` / `6`) | **1,496** (`60` curves) | `D_RUN` `52, 54, 56 mm`, `1J`/`5J`, upper/lower, 28 speeds |
| `RC5` | `5 mm` | 1,872 | 1,872 | 1,772 | 100 (`95` / `5`) | `0` (excluded: `burn=0.90`) | Held for structural-corner / tangent reference if needed |
| `LS2` | `5 mm` | 560 | 560 | 504 | 56 (`55` / `1`) | `0` (excluded: `H40` taper) | Held out for `H40` regime evaluation / coregionalization |
| `RC4B` | `25 mm` | 13,250 | 6,000 | 12,823 | 427 (`407` / `20`) | **5,801** (`500` curves) | `D1` (21 speeds) + `D4` (3 speeds) × 250 LHS samples |
| `RC4C` | `25 mm` | 13,250 | 6,000 | 12,787 | 463 (`425` / `38`) | **5,783** (`500` curves) | Widened LHS ranges × 250 samples (`D1` + `D4`) |
| **Total** | — | **37,281** | **22,781** | **35,434** | **1,847** (`1,752` / `95`) | **19,132** (`231` `5mm` + `1,000` `25mm` curves) | Disjoint `5 mm` / `25 mm` fidelity tiers |

---

## 4. Environment, Dependencies & Test Harness Notes

- **Python & Package Manager:** `uv` with `.venv\Scripts\python.exe` (`Python 3.12`, `NVIDIA RTX A2000 8GB Laptop GPU`).
- **Locked Package Versions (`uv.lock`):**
  - `torch == 2.14.1+cu126`
  - `gpytorch == 1.15.2`
  - `lightgbm == 4.7.0`
  - `scikit-learn == 1.9.1`
  - `scipy == 1.18.1`
  - `pandas == 3.1.2`
  - `pyarrow == 26.0.1`
  - `matplotlib == 3.11.2`
  - `openpyxl == 3.1.5`
  - `requests == 2.34.2`
  - `pytest == 9.2.0`
- **Important Pitfalls for `T-02` (`PLAN.md`):**
  1. **Partially Observed Speed Grids in Wide Parquet:** `RC5B`/`LS1A`/`LS1B` use the 39-slot grid (`4,000–13,500` by `250 rpm`) but measured convergence is median 35–36 of 39 (§5), `LS3`/`LS2` are on 28 speeds (`500 rpm` steps below `9,500 rpm`, `250 rpm` steps `9,750–13,500 rpm`), and `RC4B`/`RC4C` (`25 mm`) are designed on 21 speeds (`G_W_IFR03`) on `D1` and 3 on `D4`, but measured train-eligible convergence is median 10 of 39 (range 1 to 21, §5). Masking is mandatory, not a corner case. SVD basis construction and curve losses must align on the common competition grid (`G15` `7,000–12,000 rpm` or masked/interpolated 39-grid) without propagating `NaN`s!
  2. **`INJ_X` Convention Mismatch Check:** Existing WAVE `.wvmx` templates store `INJ_X = 24` (`mm` upstream of machined head face, which equals `24 + 88 = 112 mm >= 100 mm` upstream of the intake valve seat per `IFR03 model and sweep reference.md`). Check `tests\e2e\test_tier1_features.py` & `test_tier2_boundaries.py` CLI expectations for `INJ_X` before implementing `05_screen_candidates.py`!
  3. **Active Host WAVE Solvers:** Whenever Matthew runs WAVE pools on the host (e.g. `LS4+INT1`), `hw_guard.assert_gpu_safe()` raises `WaveProcessConflictError` unless `--allow-cpu-fallback` is used, and `test_m1_parity.py::test_hw_guard_live_and_cli_module_and_direct` fails its `check_wave_processes() == []` assertion until the WAVE pool finishes.
  4. **Opaque-Box E2E Contract (`TEST_INFRA.md` & `tests\e2e\`):** Before finalizing CLI flags, JSON/Markdown report filenames, and CSV column names in `PLAN.md`, verify exact CLI/schema expectations in `TEST_INFRA.md` so `02`–`07` pass all 185 E2E tests on the first run.

## 5. Measured Data Inventory (T-17, 3 Dec 2026, read-only)

Method: `pandas`/`pyarrow` on `data\ovc26_curves_wide.parquet` using `contracts.make_geom_id` / `make_group_id`; `RC6` CSVs read directly; file counts and sizes from the two simulation-output trees. Per the §1.2 guardrail, `Archive`, `CAD geometry`, `5h unattended run`, and `Test data` were **not** scanned. `Results\` was counted (metadata only, 935 files, 0.28 GB) before the guardrail was applied.

### 5.1 Raw simulation output (`M:\Documents\Engine Model`)
| Tree | Files | Size | Notes |
|---|---:|---:|---|
| `2 Calibration steps\` | 34,801 | **49.68 GB** | `.wvd` 3,392 files (33.92 GB), `.out` 4.28 GB, `.wcm` 2.61 GB, `.wvmx` 2.53 GB, `.wps` 2.09 GB, `.sum` 1.79 GB, `.log` 1.56 GB, `.wvm` 0.86 GB, `.csv` 193 files (0.035 GB) |
| `Results\Calibration steps\` | 242 | 0.03 GB | Summary `.md`/`.csv` only, plus the RC6 `all cases.csv` |
| `Results\` (all) | 935 | 0.28 GB | Metadata count only |

- **The ~90 GB figure is not in any repo document and is not reproduced.** Measured raw output in the two trees is 49.9 GB. Any remainder would sit in the guardrail-excluded trees and is unverified.
- **The pipeline never reads raw `.wvd` output.** It reads only the ingested parquet, the long CSV, and two RC6 CSVs (about 3.2 + 16.3 + 0.02 MB).

### 5.2 Ingested tables (`data\`)
- `ovc26_curves_wide.parquet`: 2,395 curves (3.2 MB). Models: `IFR03` 1,395, `STOCK` 500, `FSUK25` 500. Datasets: `RC4B` 1,000, `RC4C` 1,000, `RC5` 144, `RC5B` 81, `LS3` 60, `LS1A` 45, `LS1B` 45, `LS2` 20.
- **Fuel:** every `IFR03` row is E85 (`AFR = 8.5`). The parquet has **no E10 curves**. The only E10 data is in the RC6 CSVs.
- **Train-eligible:** 1,231 curves (5 mm 231, 25 mm 1,000). Unique `geom_id` = **46**, `group_id` = **26**. The two 25 mm geometries are among the 46 5 mm geometries, so no extra geometry is added (overlap 2, 25 mm only 0).
- **5 mm train-eligible (231 curves):** `RC5B` 81 (9 geometries), `LS3` 60 (30), `LS1A` 45 (5), `LS1B` 45 (5). Converged slots per curve: min 22, median 35, max 39. Only **7 of 231** curves have all 39 speeds.
- **25 mm train-eligible (1,000 curves):** `RC4B` 500, `RC4C` 500, 2 geometries. Converged slots per curve: min 1, median 10, max 21. No curve has 39.
- **Plenum:** train-eligible rows are `A` 1,156 and `B` 75.
- **Calibration:** `lhs` 1,000, `interim` 151, `upper` 40, `lower` 40.
- **Excluded from train:** `RC5` 144 (`burn 0.90`), `LS2` 20 (`H40` taper, `>10k rpm`), `STOCK`/`FSUK25` 1,000 (non-IFR03).

### 5.3 RC6 (E85 and E10, paired, 25 mm)
- `RC6 all cases.csv`: 180 rows = 12 curves (6 E85 + 6 E10; `ca50` {8, 11, 14} × `bdur` {1.00, 1.30}), 15 speeds (7,000 to 12,000, not uniform), 1 geometry (`D1`).
- 5 unconverged rows (E85: 4, E10: 1). Knock intensity is 0.0 in every row. No airflow column.
- `RC6B`: no results CSV. Only a `RC6B knock sensitivity.md` summary exists. Two `KN_PRE 20` runs were refused by WAVE (`preknfact` out of range).

### 5.4 Consequences for earlier assumptions
1. **Speed coverage:** the 25 mm grid is sparse (median 10 of 39). The masked weighted SVD with iterative completion (PLAN §7.1) and rpm-masked loss (§7.6) are required. Repo-map §4 is corrected above.
2. **Geometry count:** 46 train geometries and 26 groups hold. The 25 mm set is a subset, so group splits (PLAN §2) already cover it.
3. **E10:** 6 paired curves at 1 geometry, 25 mm, provisional. Confirmed (PLAN §1.2). No E10 curves exist in the parquet, so `load_curves` never returns E10 by default.
4. **Capacity / streaming:** not needed. Training tensors are about 2.3 MB in float64 (1,231 curves × 39 × 6 targets). The full table fits in RAM and far under 8 GB VRAM. Raw 49.9 GB output is never loaded. The "streaming for ~90 GB" premise is dropped.

### 5.5 Whole `M:\Documents\Engine Model` directory (3 Dec 2026, user request, read-only)
Scope: the entire tree, including the guardrail trees (`Archive`, `CAD geometry`, `5h unattended run`, `Test data`), which the user asked to be inventoried. Nothing was opened for editing.

**Totals:** 79,210 files, **107.69 GB**. Top-level loose files: 29 (2 MB).

| Top-level folder | Files | GB |
|---|---:|---:|
| `2 Calibration steps` | 34,870 | 50.37 |
| `1 2027 car design steps` | 18,118 | 41.44 |
| `5 Dyno test simulations` | 9,728 | 7.13 |
| `4 ECU tuning simulations` | 5,076 | 2.51 |
| `2025 calibration package` | 3,803 | 1.92 |
| `KN27 knock-risk campaign` | 284 | 1.31 |
| `Archive` | 2,323 | 0.72 |
| `Test data (dyno, track and logs)` | 623 | 0.52 |
| `Literature` | 56 | 0.52 |
| `Results` | 935 | 0.28 |
| `2027 car ECU tune` | 394 | 0.26 |
| `CAD geometry` | 35 | 0.18 |
| `N28 ECU and dyno campaign` | 275 | 0.14 |
| `Validation` | 123 | 0.13 |
| `All simulation results (flat CSV)` | 273 | 0.10 |
| `2025 calibration package - Gemini 300` | 299 | 0.07 |
| `3 Base models`, `Documentation`, `graphify-out`, `Scripts`, `Lap sim`, `.agents`, and 8 small folders | ~2,000 | ~0.09 |

**By file type:** `.wvd` 5,956 files (63.85 GB, WAVE binary results), `.out` 6,004 (11.11 GB), `.sum` 5,938 (10.36 GB), `.wvmx` 12,872 model files (5.17 GB), `.wcm` 4,351 (5.01 GB), `.wps` 5,860 (3.47 GB), `.log` 5,455 (3.38 GB), `.wvm` 6,021 (2.11 GB), `.csv` 3,577 (1.12 GB), `.xrk` 280 (0.44 GB, logger data), `.xlsx` 704, `.pdf` 55, `.stl` 47 (CAD), `.png` 643.

**Usable simulation tables:** 353 CSVs carry a `SPEED` column with `L_RUN`/`D_RUN` or `design` columns. The other 3,225 CSVs are time traces, logger data or summaries. The flat tables repeat runs from `Results` and `2 Calibration steps`, so row counts double count and I did not de-duplicate them.
- **Geometry:** 430 distinct `(L_RUN, D_RUN, PLEN_VOL, L_TAP)` tuples carry a fuel tag: **E85 427**, **E10 7** (4 of them also E85). This is a raw count across all copies and models, not reconciled with OVC26, so it is not the training set. The ingested training set is 46.
- **Speed coverage:** of the 427 E85 geometries, **10** have all 39 grid speeds (median 15 speeds). The 7 E10 geometries have none with all 39.
- **Fuel tags:** E85 = `E85` or AFR ≈ 8.5. E10 = `E10` or AFR 11.5 to 13. The E10 class includes the `STOCK` engine (AFR 12.745, excluded from training by repo-map §3), so the 7 E10 geometries are not all RC6-style E10 data.
- **5 mm vs 25 mm:** no mesh field exists in the CSVs. Folder-name tokens tag only 26 geometries as 5 mm and 1 as 25 mm, so the split cannot be read from the tree. The ingested `data\` split (231 at 5 mm, 1,000 at 25 mm train-eligible) stays the only validated split.

**Caveats:** `2 Calibration steps` grew from 34,801 files (earlier pass, 49.7 GB) to 34,870 (50.4 GB) during this session, because a WAVE pool (`LS4+INT1`) was still writing. The totals are a snapshot. The ~90 GB figure is still not reproduced: the tree totals 107.7 GB.
