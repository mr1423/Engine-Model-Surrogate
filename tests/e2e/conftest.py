"""Shared opaque-box E2E test fixtures, physical constants, and golden benchmarks.

All constants, golden curves, CLI/artifact helpers, and geometry equations are
derived strictly from:
  - M:\\Documents\\Engine Model\\.agents\\teamwork\\ORIGINAL_REQUEST.md
  - M:\\Documents\\Engine Model\\.agents\\teamwork\\teamwork_orchestrator_1\\PROJECT.md
  - M:\\Documents\\Engine Model\\Scripts\\Model build and scoring scripts\\rc4b_score.py,
    score_n25.py, ls1_score.py, build_from_config.ps1, model_library.ps1
  - Verified CSV outputs from LS1A and LS1B.

Honesty rule: NEVER use pytest.importorskip or conditional skips to hide missing
M1-M5 deliverables. Module-level imports are kept lightweight (pytest, stdlib,
numpy) so `pytest --collect-only` works cleanly at all times.
"""

from __future__ import annotations

import csv
import http.server
import json
import math
import os
import shutil
import socket
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Canonical Paths
# ---------------------------------------------------------------------------

SURROGATE_ROOT = Path(r"M:\Documents\Engine-Model-Surrogate")
ENGINE_MODEL_ROOT = Path(r"M:\Documents\Engine Model")

VENV_PYTHON = SURROGATE_ROOT / ".venv" / "Scripts" / "python.exe"
SRC_DIR = SURROGATE_ROOT / "src"
DATA_DIR = SURROGATE_ROOT / "data"
MODELS_DIR = SURROGATE_ROOT / "models"
REPORTS_DIR = SURROGATE_ROOT / "reports"
SHORTLISTS_DIR = SURROGATE_ROOT / "shortlists"
WAVE_CONFIGS_DIR = SURROGATE_ROOT / "wave_configs"
SURROGATE_README = SURROGATE_ROOT / "README.md"

BUILD_CONFIG_PS1 = ENGINE_MODEL_ROOT / "Scripts" / "build_from_config.ps1"
MODEL_LIBRARY_PS1 = ENGINE_MODEL_ROOT / "Scripts" / "model_library.ps1"
HANDOVER_NOTES_MD = ENGINE_MODEL_ROOT / "HANDOVER NOTES.md"
DESIGN_DOC_XLSX = (
    ENGINE_MODEL_ROOT / "Documentation" / "EN06 Engine Simulation Design Document.xlsx"
)
DESIGN_DOC_BACKUP_DIR = ENGINE_MODEL_ROOT / "Archive" / "Design Document backups"
LEGACY_UNHYPHENATED_DIR = ENGINE_MODEL_ROOT / "Surrogate model"

# ---------------------------------------------------------------------------
# Canonical Scoring Weights, RPM Grids, & OVC26 Constants
# ---------------------------------------------------------------------------

WB: dict[int, float] = {
    7000: 0.0456,
    7500: 0.0770,
    8000: 0.0779,
    8500: 0.0936,
    9000: 0.1031,
    9250: 0.0684,
    9500: 0.0686,
    9750: 0.0666,
    10000: 0.0608,
    10250: 0.0647,
    10500: 0.0632,
    10750: 0.0580,
    11000: 0.0740,
    11500: 0.0625,
    12000: 0.0159,
}
TIE_B: float = 0.16
DEFAULT_KAPPA_LAG: float = 0.22
PLEN_LAG_THRESHOLD_L: float = 1.40

RPM_GRID: tuple[int, ...] = tuple(range(4000, 13501, 250))  # 39 canonical speeds
RPM_PEAK_BAND: tuple[int, ...] = tuple(range(9250, 10751, 250))  # 7 peak-band speeds

CD_THR: float = 0.92
D_THR_MM: float = 19.0
D_STUB_MM: float = 38.8
D_DIFF_OUT_MM: float = 32.0
IN_PORT_L_MM: float = 88.0
EX_PORT_L_MM: float = 92.0

P_AMB_DRY_BAR: float = 0.9785
P_AMB_DRY_PA: float = 97850.0
T_AMB_DRY_K: float = 293.15
P_AMB_HUMID_BAR: float = 0.9610
T_AMB_HUMID_K: float = 291.65

GAMMA_AIR: float = 1.4
R_AIR_J_KG_K: float = 287.0
M_DOT_CHOKE_DRY_KGS: float = 0.06025320080231231
M_DOT_CHOKE_DRY_KGH: float = M_DOT_CHOKE_DRY_KGS * 3600.0  # ~216.9115 kg/h
CHOKE_995_BOUND_KGH: float = 0.995 * M_DOT_CHOKE_DRY_KGH

BURN_FRACTION_LOCK: float = 1.00
CAM_INTAKE_ZERO_LIFT: tuple[float, float] = (-206.0, 62.0)
CAM_EXHAUST_ZERO_LIFT: tuple[float, float] = (-53.0, 199.0)

# Layer 2 feasibility bounds
DIFFUSER_ANGLE_MIN_DEG: float = 6.0
DIFFUSER_ANGLE_MAX_DEG: float = 7.0
DIFFUSER_ANGLE_HARD_REJECT_DEG: float = 7.2
RUNNER_HALF_ANGLE_MAX_DEG: float = 3.5
INJ_X_VALVE_MIN_MM: float = 100.0
PLEN_VOL_MIN_L: float = 0.8
PLEN_VOL_MAX_L: float = 3.2
L_PRI_PLUS_L_SEC_MAX_MM: float = 607.0
EXH_TOTAL_PKG_MAX_MM: float = 642.0

# Cycle 1 Exploit spacing constraints
EXPLOIT_SPACING_L_RUN_MM: float = 4.0
EXPLOIT_SPACING_D_RUN_MM: float = 1.0
EXPLOIT_SPACING_L_PRI_MM: float = 8.0

OVC26: dict[str, Any] = {
    "CD_THR": CD_THR,
    "D_THR_MM": D_THR_MM,
    "D_STUB_MM": D_STUB_MM,
    "D_DIFF_OUT_MM": D_DIFF_OUT_MM,
    "IN_PORT_L_MM": IN_PORT_L_MM,
    "EX_PORT_L_MM": EX_PORT_L_MM,
    "P_AMB_DRY_BAR": P_AMB_DRY_BAR,
    "P_AMB_DRY_PA": P_AMB_DRY_PA,
    "T_AMB_DRY_K": T_AMB_DRY_K,
    "P_AMB_HUMID_BAR": P_AMB_HUMID_BAR,
    "T_AMB_HUMID_K": T_AMB_HUMID_K,
    "GAMMA_AIR": GAMMA_AIR,
    "R_AIR_J_KG_K": R_AIR_J_KG_K,
    "M_DOT_CHOKE_DRY_KGS": M_DOT_CHOKE_DRY_KGS,
    "M_DOT_CHOKE_DRY_KGH": M_DOT_CHOKE_DRY_KGH,
    "CHOKE_995_BOUND_KGH": CHOKE_995_BOUND_KGH,
    "BURN_FRACTION": BURN_FRACTION_LOCK,
    "CAM_INTAKE_ZERO_LIFT": CAM_INTAKE_ZERO_LIFT,
    "CAM_EXHAUST_ZERO_LIFT": CAM_EXHAUST_ZERO_LIFT,
    "DIFFUSER_ANGLE_MIN_DEG": DIFFUSER_ANGLE_MIN_DEG,
    "DIFFUSER_ANGLE_MAX_DEG": DIFFUSER_ANGLE_MAX_DEG,
    "DIFFUSER_ANGLE_HARD_REJECT_DEG": DIFFUSER_ANGLE_HARD_REJECT_DEG,
    "RUNNER_HALF_ANGLE_MAX_DEG": RUNNER_HALF_ANGLE_MAX_DEG,
    "INJ_X_VALVE_MIN_MM": INJ_X_VALVE_MIN_MM,
    "PLEN_VOL_MIN_L": PLEN_VOL_MIN_L,
    "PLEN_VOL_MAX_L": PLEN_VOL_MAX_L,
    "L_PRI_PLUS_L_SEC_MAX_MM": L_PRI_PLUS_L_SEC_MAX_MM,
    "EXH_TOTAL_PKG_MAX_MM": EXH_TOTAL_PKG_MAX_MM,
}

PROHIBITED_LEAK_COLUMNS: tuple[str, ...] = (
    "TEXH",
    "TW_PLENUM",
    "TW_INTAKE_PORT_SPLIT",
    "TW_EXH_PORT_MERGE",
    "TW_INTAKE_PORT",
    "TW_EXH_PORT",
    "EGT_PRIMARY_OUT_1",
    "EGT_PRIMARY_OUT_2",
    "EGT_COLLECTOR_OUT",
)

WAVE_AUDIO_LOOKALIKES: tuple[str, ...] = (
    "WavesAudioService.exe",
    "WavesSvc64.exe",
    "WavesSysSvc64.exe",
    "wavepad.exe",
)

EXPECTED_DATASET_CLASS_COUNTS: dict[str, dict[str, int]] = {
    "RC5": {"total_rows": 1872, "conv_1": 1772, "conv_0": 100, "class_a": 95, "class_b": 5, "mesh_mm": 5},
    "RC5B": {"total_rows": 3159, "conv_1": 2889, "conv_0": 270, "class_a": 252, "class_b": 18, "disk_convergence_csv_mismatches": 25, "mesh_mm": 5},
    "LS1A": {"total_rows": 1755, "conv_1": 1565, "conv_0": 190, "class_a": 183, "class_b": 7, "mesh_mm": 5},
    "LS1B": {"total_rows": 1755, "conv_1": 1598, "conv_0": 157, "class_a": 157, "class_b": 0, "mesh_mm": 5},
    "LS2": {"total_rows": 560, "conv_1": 504, "conv_0": 56, "mesh_mm": 5},
    "LS3": {"total_rows": 1680, "conv_1": 1496, "conv_0": 184, "mesh_mm": 5},
}

CANONICAL_IFR03_GEOMETRY: dict[str, Any] = {
    "model": "IFR03",
    "design": "LS255",
    "plenum_variant": "A",
    "calib_bound": "upper",
    "has_h40_taper": False,
    "mesh_mm": 5,
    "L_RUN": 255.0,
    "D_RUN": 50.0,
    "ST_DD": -11.2,
    "L_TAP": 65.0,
    "PLEN_VOL": 2600000.0,
    "PLEN_D": 155.28,
    "L_PRI": 327.0,
    "D_PRI": 29.0,
    "L_SEC": 377.0,
    "D_SEC": 47.0,
    "L_DIFF": 122.5,
    "L_CP": 220.0,
    "D_CP": 58.0,
    "BELL_R": 0.25,
    "INJ_X": 24.0,
    "CD_THR": 0.92,
    "K_INTAKE": 1.1,
    "BURN": 1.0,
    "P_AMB": 0.9785,
    "T_AMB": 293.15,
    "AFR": 8.5,
    "s_fric": 1.0,
    "bdur_mult": 1.0,
    "ca50": 8.0,
    "cf_fwd": 1.0,
    "cf_rev": 1.0,
    "w_open": 1.0,
}

# ---------------------------------------------------------------------------
# Exact Golden Curves 1-4 (Verbatim from LS1A/LS1B all cases.csv + rc4b_score)
# ---------------------------------------------------------------------------

def _build_golden_curve(
    *,
    name: str,
    dataset: str,
    design: str,
    variant: str,
    file_name: str,
    rows: list[tuple[int, float, float, float, float]],
    expected: dict[str, Any],
) -> dict[str, Any]:
    rpms = np.array([r[0] for r in rows], dtype=np.float64)
    kws = np.array([r[1] for r in rows], dtype=np.float64)
    torqs = np.array([r[2] for r in rows], dtype=np.float64)
    pmax1 = np.array([r[3] for r in rows], dtype=np.float64)
    pmax2 = np.array([r[4] for r in rows], dtype=np.float64)
    return {
        "name": name,
        "dataset": dataset,
        "design": design,
        "variant": variant,
        "file": file_name,
        "n_converged": len(rows),
        "rows": rows,
        "rpm": rpms,
        "kw": kws,
        "torq": torqs,
        "pmax1": pmax1,
        "pmax2": pmax2,
        "pmax_max": np.maximum(pmax1, pmax2),
        "expected": expected,
    }


GOLDEN_CURVES: dict[str, dict[str, Any]] = {
    "LS1A_LS215_C037": _build_golden_curve(
        name="LS1A_LS215_C037",
        dataset="LS1A",
        design="LS215",
        variant="C037",
        file_name="LS1A R215 s037",
        rows=[
            (4000, 15.37355, 36.70178, 57.57139, 59.71407),
            (4250, 16.45279, 36.96774, 56.84152, 60.51825),
            (4500, 17.98315, 38.16162, 59.21246, 61.09900),
            (4750, 19.14928, 38.49740, 59.39854, 60.94767),
            (5000, 20.55162, 39.25090, 60.81699, 61.37018),
            (5250, 22.16331, 40.31332, 62.39532, 62.67780),
            (5500, 23.32022, 40.48946, 63.48461, 62.02876),
            (5750, 25.05944, 41.61750, 65.63044, 63.75539),
            (6000, 26.08844, 41.52119, 65.15958, 63.77700),
            (6250, 27.24513, 41.62770, 65.45934, 63.89635),
            (6500, 28.57743, 41.98394, 66.21143, 64.71127),
            (6750, 30.80132, 43.57510, 69.72379, 66.70590),
            (7250, 33.92511, 44.68441, 72.20126, 67.88847),
            (7500, 35.01440, 44.58189, 70.85035, 69.09514),
            (7750, 36.04492, 44.41357, 70.49700, 69.34945),
            (8000, 37.24865, 44.46246, 71.08654, 69.65393),
            (8250, 38.59056, 44.66843, 72.39177, 70.10046),
            (9000, 41.82083, 44.37344, 73.84599, 71.43185),
            (9250, 41.64218, 42.98975, 71.97716, 69.39326),
            (9750, 41.49179, 40.63780, 68.84448, 66.36174),
            (10000, 41.81734, 39.93275, 68.37759, 65.91799),
            (10250, 42.26844, 39.37911, 68.04009, 66.22816),
            (10500, 42.42598, 38.58478, 67.14716, 66.60285),
            (10750, 41.99057, 37.30066, 65.43153, 66.15092),
            (11500, 37.77143, 31.36450, 59.79936, 54.96492),
            (11750, 36.74665, 29.86433, 58.86575, 51.31493),
            (12000, 35.92469, 28.58809, 57.86711, 48.53325),
            (12250, 35.17318, 27.41882, 56.49120, 46.48517),
            (12500, 34.64614, 26.46782, 54.88565, 45.29643),
            (12750, 34.47906, 25.82371, 53.50357, 45.03741),
            (13000, 34.36449, 25.24292, 52.30773, 45.01617),
            (13250, 34.22171, 24.66374, 51.23941, 45.07546),
            (13500, 34.16205, 24.16480, 50.38076, 45.38216),
        ],
        expected={
            "P_effB": 39.8944769387,
            "pk_rpm": 10500,
            "pk_new_rpm": 10250,
            "penalty": 0.0,
            "penalty_new": 0.0,
            "method_b_raw": 39.8944769387,
            "concavity_kw": 0.0922083333,
            "hole_75_85": False,
            "pmax_gt75": False,
            "n_pmax_gt75": 0,
            "max_pmax": 73.84599,
            "hi_rpm_rebound_kw": -0.0596600000,
            "is_monotonic_hi": True,
            "slope_kw_per_1k": 1.8046900000,
        },
    ),
    "LS1A_LS255_C199": _build_golden_curve(
        name="LS1A_LS255_C199",
        dataset="LS1A",
        design="LS255",
        variant="C199",
        file_name="LS1A R255 s199",
        rows=[
            (4000, 15.29164, 36.50624, 56.66234, 60.22726),
            (4250, 16.53869, 37.16085, 57.31854, 60.63708),
            (4500, 17.48450, 37.10341, 57.24666, 59.91459),
            (4750, 19.05660, 38.31104, 59.19196, 61.09666),
            (5000, 20.52365, 39.19741, 61.53409, 60.90928),
            (5250, 22.39909, 40.74207, 64.36699, 62.78993),
            (5500, 23.46494, 40.74081, 63.92980, 62.90331),
            (5750, 24.68988, 41.00385, 64.61520, 63.10462),
            (6250, 28.43256, 43.44194, 70.82563, 65.13971),
            (6500, 29.68844, 43.61610, 71.24883, 65.38884),
            (6750, 31.05664, 43.93632, 70.27471, 67.65781),
            (7000, 32.12115, 43.81946, 69.49698, 68.40898),
            (7500, 34.72587, 44.21450, 71.54177, 68.82818),
            (7750, 36.53743, 45.02042, 73.12686, 70.46320),
            (8250, 39.39641, 45.60123, 74.54534, 72.18788),
            (8500, 39.54955, 44.43196, 72.90041, 70.40409),
            (8750, 39.64029, 43.26156, 71.24984, 68.46817),
            (9000, 40.10624, 42.55425, 70.57791, 67.79273),
            (9250, 40.86140, 42.18364, 70.54183, 68.15736),
            (9500, 41.59840, 41.81443, 70.17284, 69.20641),
            (9750, 41.64451, 40.78739, 68.61250, 69.49146),
            (10000, 40.78549, 38.94740, 66.06626, 67.54786),
            (10250, 39.26744, 36.58319, 63.90747, 62.91478),
            (10500, 38.19833, 34.73984, 63.26266, 58.05409),
            (10750, 37.65297, 33.44751, 63.30548, 54.33500),
            (11250, 36.52578, 31.00415, 61.31707, 49.63317),
            (11500, 36.04042, 29.92718, 59.29096, 48.60035),
            (11750, 35.80231, 29.09686, 57.43131, 48.38270),
            (12250, 36.33071, 28.32117, 55.29139, 50.10465),
            (12750, 36.69384, 27.48244, 54.22797, 51.32128),
            (13000, 36.34819, 26.70007, 53.47748, 51.10839),
            (13250, 35.43802, 25.54035, 52.28148, 50.17173),
            (13500, 33.92460, 23.99686, 50.46630, 48.58245),
        ],
        expected={
            "P_effB": 38.5479452675,
            "pk_rpm": 9750,
            "pk_new_rpm": 9500,
            "penalty": 0.0,
            "penalty_new": 0.0,
            "method_b_raw": 38.5479452675,
            "concavity_kw": -0.8292100000,
            "hole_75_85": False,
            "pmax_gt75": False,
            "n_pmax_gt75": 0,
            "max_pmax": 74.54534,
            "hi_rpm_rebound_kw": 0.5284000000,
            "is_monotonic_hi": False,
            "slope_kw_per_1k": 1.0579100000,
        },
    ),
    "LS1A_LS215_C230": _build_golden_curve(
        name="LS1A_LS215_C230",
        dataset="LS1A",
        design="LS215",
        variant="C230",
        file_name="LS1A R215 s230",
        rows=[
            (4000, 15.27138, 36.45791, 67.73468, 70.42231),
            (4250, 16.32091, 36.67155, 66.75682, 71.19476),
            (4750, 18.99794, 38.19311, 69.96957, 71.20988),
            (5000, 20.36558, 38.89553, 71.59515, 71.61211),
            (5250, 22.01980, 40.05231, 73.59315, 73.42318),
            (5500, 23.11511, 40.13336, 74.75044, 72.48506),
            (5750, 24.94596, 41.42907, 77.65965, 74.91148),
            (6000, 25.98610, 41.35833, 77.09708, 74.99268),
            (6250, 27.15424, 41.48883, 77.58252, 75.13307),
            (6500, 28.60773, 42.02839, 78.71960, 76.57455),
            (6750, 31.04479, 43.91957, 83.48579, 79.67770),
            (7000, 32.77646, 44.71329, 87.25824, 79.03506),
            (7250, 34.29753, 45.17494, 86.87004, 81.48836),
            (7500, 35.19262, 44.80875, 84.63721, 82.82657),
            (7750, 36.11572, 44.50081, 84.18700, 82.93368),
            (8000, 37.18841, 44.39054, 84.84807, 83.19231),
            (8250, 38.45336, 44.50958, 86.61259, 83.78770),
            (8500, 39.92163, 44.85002, 88.71110, 85.32210),
            (8750, 41.17509, 44.93654, 89.79398, 86.83958),
            (9000, 41.59912, 44.13827, 88.85435, 85.98376),
            (9250, 41.14272, 42.47410, 86.00841, 82.89370),
            (9500, 40.81480, 41.02678, 83.44501, 80.46851),
            (9750, 40.87885, 40.03748, 81.98450, 79.15002),
            (10000, 41.19540, 39.33881, 81.50948, 78.62200),
            (10250, 41.63676, 38.79051, 81.15583, 79.16484),
            (10500, 41.86836, 38.07760, 80.13509, 80.03646),
            (10750, 41.44309, 36.81431, 78.03048, 79.77876),
            (11000, 40.03285, 34.75328, 75.31326, 76.09532),
            (11250, 38.39745, 32.59292, 73.13958, 70.48621),
            (11500, 37.04545, 30.76172, 71.62479, 65.09599),
            (11750, 35.98025, 29.24150, 70.20624, 60.80299),
            (12000, 35.02861, 27.87497, 68.58543, 57.28495),
            (12250, 34.21973, 26.67556, 66.68307, 54.68648),
            (12500, 33.66468, 25.71804, 64.72224, 53.21294),
            (12750, 33.40938, 25.02253, 63.07589, 52.66558),
            (13000, 33.14784, 24.34922, 61.59132, 52.34218),
            (13250, 32.85628, 23.67964, 60.08149, 52.10332),
            (13500, 32.73992, 23.15885, 58.84822, 52.32242),
        ],
        expected={
            "P_effB": 39.5505777788,
            "pk_rpm": 10500,
            "pk_new_rpm": 10500,
            "penalty": 0.0,
            "penalty_new": 0.0,
            "method_b_raw": 39.5505777788,
            "concavity_kw": 0.3687150000,
            "hole_75_85": True,
            "pmax_gt75": True,
            "n_pmax_gt75": 22,
            "max_pmax": 89.79398,
            "hi_rpm_rebound_kw": -0.1163600000,
            "is_monotonic_hi": True,
            "slope_kw_per_1k": 2.1527650000,
        },
    ),
    "LS1B_R235_S169": _build_golden_curve(
        name="LS1B_R235_S169",
        dataset="LS1B",
        design="LS235",
        variant="C169",
        file_name="LS1B R235 s169",
        rows=[
            (4000, 15.27337, 36.46266, 58.14286, 60.04944),
            (4250, 16.23185, 36.47137, 57.13556, 60.39293),
            (4500, 17.65386, 37.46288, 58.28984, 61.61596),
            (4750, 19.32883, 38.85836, 60.62653, 63.02325),
            (5000, 20.93661, 39.98612, 62.37452, 64.16886),
            (5250, 22.17482, 40.33432, 63.91300, 63.38461),
            (5750, 25.39588, 42.17630, 69.03545, 64.09769),
            (6000, 26.67312, 42.45176, 68.85378, 65.27822),
            (6250, 28.05635, 42.86709, 70.02769, 65.64942),
            (6500, 28.87517, 42.42137, 70.21862, 64.41245),
            (6750, 30.30211, 42.86889, 71.84812, 64.46072),
            (7000, 31.96167, 43.60186, 73.59595, 65.40219),
            (7250, 33.07763, 43.56816, 73.21753, 65.81972),
            (7500, 33.96904, 43.25091, 71.76091, 66.59170),
            (7750, 35.41983, 43.64333, 72.13552, 67.95086),
            (8000, 36.76051, 43.87975, 73.13197, 68.48795),
            (8250, 38.03429, 44.02446, 73.53019, 69.32861),
            (8500, 38.88291, 43.68304, 73.10098, 69.41233),
            (8750, 39.26615, 42.85318, 72.06522, 68.45970),
            (9000, 39.08675, 41.47248, 70.72144, 66.04207),
            (9250, 38.67564, 39.92720, 68.24506, 64.19138),
            (9500, 38.36512, 38.56435, 65.07843, 63.69906),
            (9750, 38.28603, 37.49803, 62.85919, 63.21380),
            (10000, 38.46281, 36.72939, 62.03439, 62.40601),
            (10250, 38.78186, 36.13084, 62.35452, 61.24018),
            (10500, 39.18188, 35.63438, 63.05779, 60.22543),
            (10750, 39.46666, 35.05864, 63.53730, 59.12235),
            (11000, 39.36258, 34.17148, 63.00743, 57.96389),
            (11250, 38.97087, 33.07965, 62.31436, 56.29606),
            (11500, 38.15910, 31.68648, 61.26110, 53.94025),
            (11750, 36.99380, 30.06519, 59.81872, 50.93569),
            (12000, 35.86775, 28.54276, 58.14418, 48.18920),
            (12250, 35.03788, 27.31331, 56.31783, 46.49199),
            (12500, 34.44046, 26.31068, 54.46842, 45.85969),
            (13000, 33.02212, 24.25684, 49.67624, 45.81517),
            (13250, 31.89499, 22.98684, 46.93902, 45.22139),
            (13500, 30.64277, 21.67542, 44.12149, 44.47635),
        ],
        expected={
            "P_effB": 37.9180568547,
            "pk_rpm": 10750,
            "pk_new_rpm": 10750,
            "penalty": 0.0625000000,
            "penalty_new": 0.0625000000,
            "method_b_raw": 37.8555568547,
            "concavity_kw": -0.3345350000,
            "hole_75_85": False,
            "pmax_gt75": False,
            "n_pmax_gt75": 0,
            "max_pmax": 73.59595,
            "hi_rpm_rebound_kw": -0.5974200000,
            "is_monotonic_hi": True,
            "slope_kw_per_1k": 3.7581650000,
        },
    ),
}


@pytest.fixture(scope="session")
def golden_curves() -> dict[str, dict[str, Any]]:
    """Return verified Golden Curves 1-4 from LS1A/LS1B with expected scores."""
    return GOLDEN_CURVES


# ---------------------------------------------------------------------------
# Subprocess Execution Helpers (Opaque-Box CLI Drivers)
# ---------------------------------------------------------------------------


def assert_venv_python() -> Path:
    """Assert that the isolated surrogate .venv Python interpreter exists."""
    if not VENV_PYTHON.is_file():
        raise AssertionError(
            f"Missing surrogate virtual environment interpreter at {VENV_PYTHON}. "
            "M1 foundation (.venv) must be created before E2E tests can pass."
        )
    return VENV_PYTHON


def run_surrogate_script(
    script_name: str,
    args: Sequence[str] | None = None,
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: int = 300,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute a script under M:\\Documents\\Engine-Model-Surrogate\\src\\ via VENV_PYTHON.

    Fails with a clear AssertionError if VENV_PYTHON or the target script is absent.
    """
    py_exe = assert_venv_python()
    script_path = SRC_DIR / script_name
    if not script_path.is_file():
        raise AssertionError(
            f"Missing surrogate script: {script_path}. "
            "Cannot execute opaque-box CLI test without implementation deliverable."
        )

    cmd = [str(py_exe), str(script_path), *(list(args) if args else [])]
    merged_env = os.environ.copy()
    existing_pp = merged_env.get("PYTHONPATH", "")
    merged_env["PYTHONPATH"] = (
        f"{SURROGATE_ROOT}{os.pathsep}{existing_pp}"
        if existing_pp
        else str(SURROGATE_ROOT)
    )
    if env:
        merged_env.update(env)

    proc = subprocess.run(
        cmd,
        cwd=str(cwd or SURROGATE_ROOT),
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    return proc


def run_python_code(
    code: str,
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: int = 120,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run an inline Python snippet inside VENV_PYTHON with SURROGATE_ROOT on PYTHONPATH."""
    py_exe = assert_venv_python()
    merged_env = os.environ.copy()
    existing_pp = merged_env.get("PYTHONPATH", "")
    merged_env["PYTHONPATH"] = (
        f"{SURROGATE_ROOT}{os.pathsep}{existing_pp}"
        if existing_pp
        else str(SURROGATE_ROOT)
    )
    if env:
        merged_env.update(env)

    proc = subprocess.run(
        [str(py_exe), "-c", code],
        cwd=str(cwd or SURROGATE_ROOT),
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"Python snippet failed (exit={proc.returncode}):\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    return proc


def run_build_from_config(
    config_path: Path,
    *,
    plan_only: bool = True,
    build_only: bool = False,
    out_dir: Path | None = None,
    overwrite: bool = False,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    """Run Scripts\\build_from_config.ps1 safely without launching WAVE solvers."""
    if not BUILD_CONFIG_PS1.is_file():
        raise AssertionError(f"Missing reference WAVE builder script: {BUILD_CONFIG_PS1}")
    if not config_path.is_file():
        raise AssertionError(f"Missing WAVE config JSON: {config_path}")

    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(BUILD_CONFIG_PS1),
        "-Config",
        str(config_path),
    ]
    if out_dir is not None:
        cmd.extend(["-OutDir", str(out_dir)])
    if plan_only:
        cmd.append("-PlanOnly")
    if build_only:
        cmd.append("-BuildOnly")
    if overwrite:
        cmd.append("-Overwrite")

    return subprocess.run(
        cmd,
        cwd=str(ENGINE_MODEL_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Isolated Sandbox & Synthetic OVC26 Pool Generators
# ---------------------------------------------------------------------------


def stage_isolated_workspace(
    tmp_path: Path,
    *,
    include_data: bool = True,
    include_models: bool = True,
    include_reports: bool = True,
    include_shortlists: bool = False,
    include_wave_configs: bool = False,
    include_src: bool = False,
) -> Path:
    """Copy surrogate deliverables into an isolated tmp_path sandbox for safe mutation tests."""
    sandbox = tmp_path / "surrogate_sandbox"
    sandbox.mkdir(parents=True, exist_ok=True)

    mapping: list[tuple[bool, Path, str]] = [
        (include_data, DATA_DIR, "data"),
        (include_models, MODELS_DIR, "models"),
        (include_reports, REPORTS_DIR, "reports"),
        (include_shortlists, SHORTLISTS_DIR, "shortlists"),
        (include_wave_configs, WAVE_CONFIGS_DIR, "wave_configs"),
        (include_src, SRC_DIR, "src"),
    ]
    for enabled, src_path, name in mapping:
        dst_path = sandbox / name
        if not enabled:
            dst_path.mkdir(parents=True, exist_ok=True)
            continue
        if not src_path.exists():
            raise AssertionError(
                f"Cannot stage '{name}' into sandbox: required artifact directory {src_path} does not exist."
            )
        shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
    return sandbox


def build_synthetic_ovc26_pool(
    pool_dir: Path,
    *,
    study_id: str = "POOL_TEST",
    n_geoms: int = 2,
    speeds: Sequence[int] | None = None,
    cd_thr: float = CD_THR,
    burn_fraction: float = BURN_FRACTION_LOCK,
    cam_intake: tuple[float, float] = CAM_INTAKE_ZERO_LIFT,
    cam_exhaust: tuple[float, float] = CAM_EXHAUST_ZERO_LIFT,
    dx_cap: float = 5.0,
    p_amb: float = P_AMB_DRY_BAR,
    t_amb: float = T_AMB_DRY_K,
    class_labels: Sequence[str] | None = None,
    include_egt_columns: bool = False,
    include_ifr_data_file: bool = False,
    include_comp_torque: bool = False,
) -> Path:
    """Generate a synthetic WAVE pool folder in tmp_path for F3/F11 tests.

    Supports valid OVC26 5 mm Class A pools as well as negative test fixtures
    (Cd != 0.92, burn != 1.0, legacy cams, Class B rows, EGT columns, IFR Data.txt,
    and comp-torque channels).
    """
    pool_dir.mkdir(parents=True, exist_ok=True)
    rpm_list = list(speeds) if speeds is not None else [
        4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500,
        9000, 9500, 9750, 10000, 10250, 10500, 10750, 11000, 11250, 11500,
        11750, 12000, 12250, 12500, 12750, 13000, 13250, 13500,
    ]
    cls_list = list(class_labels) if class_labels is not None else ["A"] * n_geoms
    if len(cls_list) != n_geoms:
        raise ValueError("len(class_labels) must equal n_geoms")

    build_info = {
        "study_id": study_id,
        "ovc_lock": "OVC26" if (math.isclose(cd_thr, 0.92) and math.isclose(burn_fraction, 1.0)) else "NON_OVC26",
        "cd": cd_thr,
        "burn": burn_fraction,
        "dx_cap": dx_cap,
        "p_amb_bar": p_amb,
        "t_amb_k": t_amb,
        "cams": {
            "intake_zero_lift": list(cam_intake),
            "exhaust_zero_lift": list(cam_exhaust),
        },
        "model": "IFR03",
        "fuel": "E85",
    }
    (pool_dir / "build info.json").write_text(json.dumps(build_info, indent=2), encoding="utf-8")

    variants_path = pool_dir / f"{study_id} study variants.csv"
    all_cases_path = pool_dir / f"{study_id} all cases.csv"
    conv_cls_path = pool_dir / f"{study_id} convergence classes.csv"
    audit_txt_path = pool_dir / f"{study_id} audit.txt"
    audit_txt_path.write_text("Audit complete: 0 failures\n", encoding="utf-8")

    cams_match_ovc26 = (
        len(cam_intake) == 2
        and len(cam_exhaust) == 2
        and math.isclose(float(cam_intake[0]), CAM_INTAKE_ZERO_LIFT[0], abs_tol=1e-4)
        and math.isclose(float(cam_intake[1]), CAM_INTAKE_ZERO_LIFT[1], abs_tol=1e-4)
        and math.isclose(float(cam_exhaust[0]), CAM_EXHAUST_ZERO_LIFT[0], abs_tol=1e-4)
        and math.isclose(float(cam_exhaust[1]), CAM_EXHAUST_ZERO_LIFT[1], abs_tol=1e-4)
    )
    if cams_match_ovc26:
        manual_cams_obj: dict[str, Any] = {
            "exhaust_old_zero": [-55.0, 201.0],
            "exhaust_scale": 0.984375,
            "intake_old_zero": [-218.0, 74.0],
            "intake_scale": 0.917808,
        }
    else:
        manual_cams_obj = {
            "exhaust_old_zero": list(cam_exhaust),
            "exhaust_scale": 1.0,
            "intake_old_zero": list(cam_intake),
            "intake_scale": 1.0,
        }

    var_fields = [
        "file", "case", "model", "variant", "design", "sample", "calib_bound",
        "plenum_variant", "SPEED", "L_RUN", "D_RUN", "ST_DD", "L_TAP",
        "PLEN_VOL", "PLEN_D", "L_PRI", "D_PRI", "L_SEC", "L_DIFF", "L_CP",
        "D_CP", "BELL_R", "INJ_X", "CD_THR", "K_INTAKE", "BURN", "P_AMB",
        "T_AMB", "AFR", "s_fric", "bdur_mult", "ca50", "cf_fwd", "cf_rev",
        "w_open", "dx_cap", "facts",
    ]
    case_fields = [
        "file", "case", "model", "variant", "design", "SPEED", "converged",
        "TORQSI", "BPOWKW", "AIRKGH", "PMAXSI1", "PMAXSI2", "VOLEF1", "VOLEF2",
        "PMEPSI", "BSFCSI",
    ]
    if include_egt_columns:
        case_fields.extend(["EGT_PRIMARY_OUT_1", "TW_PLENUM", "TEXH"])
    if include_comp_torque:
        case_fields.append("TORQ_COMP")

    cls_fields = ["file", "case", "cls", "met_streak"]

    with (
        variants_path.open("w", newline="", encoding="utf-8") as vf,
        all_cases_path.open("w", newline="", encoding="utf-8") as cf,
        conv_cls_path.open("w", newline="", encoding="utf-8") as clf,
    ):
        vw = csv.DictWriter(vf, fieldnames=var_fields)
        cw = csv.DictWriter(cf, fieldnames=case_fields)
        clw = csv.DictWriter(clf, fieldnames=cls_fields)
        vw.writeheader()
        cw.writeheader()
        clw.writeheader()

        for g_idx in range(n_geoms):
            l_run = 225.0 + 20.0 * g_idx
            d_run = 50.0 + 2.0 * (g_idx % 3)
            st_dd = round(D_STUB_MM - d_run, 2)
            plen_vol = 1.6e6 if g_idx % 2 == 0 else 2.2e6
            plen_d = 132.0 if g_idx % 2 == 0 else 148.0
            plenum_var = "A" if g_idx % 2 == 0 else "B"
            design_name = f"SYNTH_{g_idx + 1:02d}"
            file_name = f"{study_id}_{design_name}_C037"
            cls_label = cls_list[g_idx]
            converged_val = "1" if cls_label == "A" else "0"

            facts_dict: dict[str, Any] = {
                "cd": cd_thr,
                "burn": burn_fraction,
                "dx_cap": dx_cap,
                "ambient": [t_amb, p_amb],
                "kintake": 1.1,
                "manual_cams": manual_cams_obj,
            }
            if plenum_var == "B":
                facts_dict["plenum5"] = True
            facts_json = json.dumps(facts_dict)

            for c_idx, rpm in enumerate(rpm_list, start=1):
                torq = 36.0 + 9.0 * math.sin(math.pi * (rpm - 4000.0) / 11000.0)
                kw = torq * 2.0 * math.pi * rpm / 60000.0
                air_kgh = min(205.0, 35.0 + 0.011 * rpm)
                pmax1 = 58.0 + 13.0 * math.sin(math.pi * (rpm - 4000.0) / 11000.0)
                pmax2 = pmax1 - 1.2

                vw.writerow({
                    "file": file_name,
                    "case": c_idx,
                    "model": "IFR03",
                    "variant": "C037",
                    "design": design_name,
                    "sample": 900 + g_idx,
                    "calib_bound": "upper",
                    "plenum_variant": plenum_var,
                    "SPEED": rpm,
                    "L_RUN": l_run,
                    "D_RUN": d_run,
                    "ST_DD": st_dd,
                    "L_TAP": 50.0,
                    "PLEN_VOL": plen_vol,
                    "PLEN_D": plen_d,
                    "L_PRI": 327.0,
                    "D_PRI": 29.0,
                    "L_SEC": 270.0,
                    "L_DIFF": 122.5,
                    "L_CP": 220.0,
                    "D_CP": 58.0,
                    "BELL_R": 0.25,
                    "INJ_X": 24.0,
                    "CD_THR": cd_thr,
                    "K_INTAKE": 1.1,
                    "BURN": burn_fraction,
                    "P_AMB": p_amb,
                    "T_AMB": t_amb,
                    "AFR": 8.5,
                    "s_fric": 1.0,
                    "bdur_mult": 1.0,
                    "ca50": 8.0,
                    "cf_fwd": 1.0,
                    "cf_rev": 1.0,
                    "w_open": 1.0,
                    "dx_cap": dx_cap,
                    "facts": facts_json,
                })

                case_row: dict[str, Any] = {
                    "file": file_name,
                    "case": c_idx,
                    "model": "IFR03",
                    "variant": "C037",
                    "design": design_name,
                    "SPEED": rpm,
                    "converged": converged_val,
                    "TORQSI": round(torq, 5),
                    "BPOWKW": round(kw, 5),
                    "AIRKGH": round(air_kgh, 5),
                    "PMAXSI1": round(pmax1, 5),
                    "PMAXSI2": round(pmax2, 5),
                    "VOLEF1": 0.92,
                    "VOLEF2": 0.90,
                    "PMEPSI": -0.45,
                    "BSFCSI": 0.33,
                }
                if include_egt_columns:
                    case_row["EGT_PRIMARY_OUT_1"] = 950.0
                    case_row["TW_PLENUM"] = 323.15
                    case_row["TEXH"] = 960.0
                if include_comp_torque:
                    case_row["TORQ_COMP"] = round(torq * 0.98, 5)
                cw.writerow(case_row)

                if cls_label != "A" or converged_val == "0":
                    clw.writerow({
                        "file": file_name,
                        "case": c_idx,
                        "cls": cls_label,
                        "met_streak": 5 if cls_label == "A" else 1,
                    })

    if include_ifr_data_file:
        (pool_dir / "IFR Data.txt").write_text("7000,34.0\n8000,38.0\n", encoding="utf-8")

    return pool_dir


# ---------------------------------------------------------------------------
# Local Mock Ollama Server Fixture (F12 Offline / HTTP 500 / Empty Payload)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MockOllamaEndpoints:
    """URLs for deterministic offline/failing Ollama fallback tests."""

    http_500_url: str
    empty_payload_url: str
    closed_port_url: str


@contextmanager
def start_mock_ollama_server(
    *,
    status_code: int = 500,
    body: str = '{"error": "simulated failure"}',
) -> Iterator[str]:
    """Start a temporary local HTTP server returning a fixed status and body."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            try:
                content_len = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                content_len = 0
            if content_len > 0:
                remaining = content_len
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 65536))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            elif "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                while True:
                    size_line = self.rfile.readline(65536)
                    if not size_line:
                        break
                    size_str = size_line.split(b";", 1)[0].strip()
                    chunk_size = int(size_str, 16) if size_str else 0
                    if chunk_size == 0:
                        self.rfile.readline(65536)
                        break
                    rem = chunk_size
                    while rem > 0:
                        data = self.rfile.read(min(rem, 65536))
                        if not data:
                            break
                        rem -= len(data)
                    self.rfile.read(2)

            payload = body.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

        def do_GET(self) -> None:  # noqa: N802
            payload = body.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def _get_unused_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture()
def offline_or_failing_ollama_server() -> Iterator[MockOllamaEndpoints]:
    """Provide HTTP 500, HTTP 200 empty-payload, and guaranteed-closed URLs."""
    closed_port = _get_unused_localhost_port()
    with (
        start_mock_ollama_server(status_code=500, body='{"error":"internal server error"}') as url_500,
        start_mock_ollama_server(status_code=200, body='{"response":""}') as url_empty,
    ):
        yield MockOllamaEndpoints(
            http_500_url=url_500,
            empty_payload_url=url_empty,
            closed_port_url=f"http://127.0.0.1:{closed_port}",
        )


# ---------------------------------------------------------------------------
# Pure Geometry & Physics Specification Math Helpers
# ---------------------------------------------------------------------------


def diffuser_included_angle_deg(
    l_diff_mm: float,
    d_in_mm: float = D_THR_MM,
    d_out_mm: float = D_DIFF_OUT_MM,
) -> float:
    """Compute included diffuser angle 2*theta_diff in degrees."""
    if l_diff_mm <= 0.0:
        raise ValueError(f"l_diff_mm must be positive, got {l_diff_mm}")
    half_rad = math.atan((d_out_mm - d_in_mm) / (2.0 * l_diff_mm))
    return math.degrees(2.0 * half_rad)


def runner_half_angle_deg(
    l_run_mm: float,
    d_run_mm: float,
    l_tap_mm: float,
    d_head_mm: float = D_STUB_MM,
) -> float:
    """Compute conical runner half-angle theta_run in degrees."""
    taper_len = l_run_mm - 8.0 - l_tap_mm
    if taper_len <= 0.0:
        raise ValueError(f"Non-positive runner taper length: {taper_len}")
    return math.degrees(math.atan(abs(d_run_mm - d_head_mm) / (2.0 * taper_len)))


def power_kw_from_torque_nm(
    torque_nm: float | np.ndarray,
    rpm: float | np.ndarray,
) -> float | np.ndarray:
    """Compute deterministic mechanical brake power: P_kW = tau_Nm * 2*pi*RPM / 60000."""
    return torque_nm * (2.0 * math.pi * rpm / 60000.0)


def isentropic_choke_mass_flow_kgs(
    cd: float = CD_THR,
    d_thr_mm: float = D_THR_MM,
    p0_pa: float = P_AMB_DRY_PA,
    t0_k: float = T_AMB_DRY_K,
    gamma: float = GAMMA_AIR,
    r_gas: float = R_AIR_J_KG_K,
) -> float:
    """Compute isentropic sonic choke mass flow ceiling in kg/s."""
    if cd <= 0.0 or d_thr_mm <= 0.0 or p0_pa <= 0.0 or t0_k <= 0.0:
        raise ValueError("Choke inputs must be strictly positive.")
    d_m = d_thr_mm / 1000.0
    area_m2 = math.pi * (d_m ** 2) / 4.0
    sonic_factor = math.sqrt(gamma / (r_gas * t0_k)) * (
        (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    )
    return cd * area_m2 * p0_pa * sonic_factor


def isentropic_choke_mass_flow_kgh(
    cd: float = CD_THR,
    d_thr_mm: float = D_THR_MM,
    p0_pa: float = P_AMB_DRY_PA,
    t0_k: float = T_AMB_DRY_K,
    gamma: float = GAMMA_AIR,
    r_gas: float = R_AIR_J_KG_K,
) -> float:
    """Compute isentropic sonic choke mass flow ceiling in kg/h."""
    return 3600.0 * isentropic_choke_mass_flow_kgs(
        cd=cd,
        d_thr_mm=d_thr_mm,
        p0_pa=p0_pa,
        t0_k=t0_k,
        gamma=gamma,
        r_gas=r_gas,
    )


def inj_x_valve_mm(inj_x_head_mm: float, in_port_l_mm: float = IN_PORT_L_MM) -> float:
    """Convert WAVE head-face INJ_X datum to distance from intake valve seats."""
    return in_port_l_mm + inj_x_head_mm


def check_layer2_feasibility(row: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Validate a candidate geometry row against Layer 2 hard feasibility masks."""
    reasons: list[str] = []

    l_run = float(row["L_RUN"])
    d_run = float(row["D_RUN"])
    l_tap = float(row["L_TAP"])
    l_diff = float(row["L_DIFF"])
    l_pri = float(row["L_PRI"])
    l_sec = float(row["L_SEC"])

    plen_vol_l = (
        float(row["PLEN_VOL_L"])
        if "PLEN_VOL_L" in row and row["PLEN_VOL_L"] is not None
        else float(row["PLEN_VOL"]) / 1e6
    )

    two_theta_diff = diffuser_included_angle_deg(l_diff)
    if not (DIFFUSER_ANGLE_MIN_DEG - 1e-6 <= two_theta_diff <= DIFFUSER_ANGLE_MAX_DEG + 1e-6):
        reasons.append(f"diffuser_angle_out_of_range:{two_theta_diff:.3f}")

    if l_run - 8.0 - l_tap <= 0.0:
        reasons.append(f"non_positive_taper_length:{l_run - 8.0 - l_tap:.3f}")
    else:
        theta_run = runner_half_angle_deg(l_run, d_run, l_tap)
        if theta_run > RUNNER_HALF_ANGLE_MAX_DEG + 1e-6:
            reasons.append(f"runner_half_angle_gt_3.5:{theta_run:.3f}")

    if "ST_DD" in row and row["ST_DD"] is not None:
        st_dd = float(row["ST_DD"])
        if abs(st_dd - (D_STUB_MM - d_run)) > 0.02:
            reasons.append(f"abrupt_bore_step:ST_DD={st_dd:.3f}")

    if "INJ_X_valve" in row and row["INJ_X_valve"] is not None:
        inj_valve = float(row["INJ_X_valve"])
    else:
        inj_valve = inj_x_valve_mm(float(row["INJ_X"]))
    if inj_valve < INJ_X_VALVE_MIN_MM - 1e-6:
        reasons.append(f"inj_x_valve_lt_100:{inj_valve:.2f}")

    if not (PLEN_VOL_MIN_L - 1e-6 <= plen_vol_l <= PLEN_VOL_MAX_L + 1e-6):
        reasons.append(f"plen_vol_l_out_of_range:{plen_vol_l:.3f}")

    if l_pri + l_sec > L_PRI_PLUS_L_SEC_MAX_MM + 1e-6:
        reasons.append(f"exhaust_length_gt_607:{l_pri + l_sec:.2f}")

    if "bellmouth_radial_clearance_mm" in row and row["bellmouth_radial_clearance_mm"] is not None:
        if float(row["bellmouth_radial_clearance_mm"]) < 0.5 * d_run - 1e-6:
            reasons.append("bellmouth_radial_clearance_lt_0.5_D_RUN")

    if "bellmouth_axial_clearance_mm" in row and row["bellmouth_axial_clearance_mm"] is not None:
        if float(row["bellmouth_axial_clearance_mm"]) < 0.75 * d_run - 1e-6:
            reasons.append("bellmouth_axial_clearance_lt_0.75_D_RUN")

    return (len(reasons) == 0, reasons)
