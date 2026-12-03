"""Milestone 1 parity, hygiene, hardware-isolation, and ingestion verification tests."""
from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

SURROGATE_ROOT = Path(__file__).resolve().parent.parent
ENGINE_ROOT = Path(r"M:\Documents\Engine Model")
SCRIPTS_DIR = ENGINE_ROOT / "Scripts" / "Model build and scoring scripts"
PYTHON_EXE = SURROGATE_ROOT / ".venv" / "Scripts" / "python.exe"

from src import hw_guard, scoring  # noqa: E402

ingest_mod = importlib.import_module("src.01_ingest_and_audit")


def _load_legacy_module(name: str, path: Path) -> Any:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _res_csv_path(sid: str) -> Path:
    pat = re.compile(rf"^\d{{4}}-\d{{2}}-\d{{2}}\s+{re.escape(sid)}(?:\s|$)")
    candidates = [
        p
        for p in (ENGINE_ROOT / "Results" / "Calibration steps").iterdir()
        if p.is_dir() and "OVERNIGHT" not in p.name.upper() and pat.match(p.name)
    ]
    assert len(candidates) == 1
    return candidates[0] / f"{sid} all cases.csv"


def _step_dir_path(sid: str) -> Path:
    pat = re.compile(rf"^\d{{4}}-\d{{2}}-\d{{2}}\s+{re.escape(sid)}(?:\s|$)")
    candidates = [
        p
        for p in (ENGINE_ROOT / "2 Calibration steps").iterdir()
        if p.is_dir() and "OVERNIGHT" not in p.name.upper() and pat.match(p.name)
    ]
    assert len(candidates) == 1
    return candidates[0]


# ---------------------------------------------------------------------------
# 1. Environment & CUDA verification
# ---------------------------------------------------------------------------


def test_environment_packages_and_cuda_rtx_a2000() -> None:
    import gpytorch
    import lightgbm
    import matplotlib
    import openpyxl
    import pyarrow
    import requests
    import scipy
    import sklearn
    import torch

    assert torch.__version__.endswith("+cu126") or "+cu" in torch.__version__
    assert torch.cuda.is_available() is True
    dev_name = torch.cuda.get_device_name(0)
    assert "RTX A2000" in dev_name
    # Smoke-check imported libraries have valid version attributes
    for mod in (gpytorch, lightgbm, matplotlib, openpyxl, pyarrow, requests, scipy, sklearn):
        assert hasattr(mod, "__version__")


# ---------------------------------------------------------------------------
# 2. Hardware guard unit, live, and CLI checks
# ---------------------------------------------------------------------------


def test_hw_guard_ignores_windows_audio_and_gui_tools() -> None:
    benign = [
        "WavesAudioService.exe",
        "WavesSvc64.exe",
        "WavesSysSvc64.exe",
        "WaveBuild.exe",
        "WavePost.exe",
        ("Notepad.exe", r'notepad.exe "M:\Downloads\Ricardo WAVE 2019.1 notes.txt"'),
        ("python.exe", "pytest tests/test_m1_parity.py"),
        ("python.exe", "python -m pytest tests/test_m1_parity.py -k wvmx2wvm"),
        ("python.exe", r'"C:\venv\Scripts\pytest.exe" -k waverunsolver'),
        ("python.exe", "python -m src.hw_guard --json"),
        ("python.exe", r'python "M:\Documents\Engine-Model-Surrogate\src\hw_guard.py" --json'),
        ("python.exe", r"python src\hw_guard.py --json # wvmx2wvm"),
    ]
    assert hw_guard.check_wave_processes(process_lister=lambda: benign) == []
    assert (
        hw_guard.assert_gpu_safe(
            allow_cpu_fallback=False,
            process_lister=lambda: benign,
            cuda_available=lambda: True,
        )
        == "cuda"
    )


@pytest.mark.parametrize(
    "conflict_entry",
    [
        "wave.exe",
        "WAVE.EXE",
        "bigwave.exe",
        "waverunsolver.exe",
        "Waverunsolver64.exe",
        ("python.exe", "rs-python -V 2019.1 -m wvmx2wvm.wvmx2wvm model.wvmx"),
        {"Name": "pythonw.exe", "CommandLine": "pythonw -m waverunsolver --bigwave"},
        ("python.exe", r"rs-python -V 2019.1 -m wvmx2wvm.wvmx2wvm C:\work\hw_guard_model.wvmx"),
        ("python.exe", "python.exe -m wvmx2wvm pytest_study.wvmx"),
        ("python.exe", r"python -m wvmx2wvm M:\runs\hw_guard_bypass\model.wvmx"),
        ("python.exe", r'python -m wvmx2wvm "C:\pytest\model.wvmx"'),
        ("python.exe", r"python -m wvmx2wvm M:\tmp\pytest_dir\model.wvmx"),
    ],
)
def test_hw_guard_detects_wave_solvers_and_blocks_gpu(conflict_entry: Any) -> None:
    procs = ["WavesSvc64.exe", conflict_entry]
    hits = hw_guard.check_wave_processes(process_lister=lambda: procs)
    assert len(hits) == 1

    with pytest.raises(hw_guard.WaveProcessConflictError):
        hw_guard.assert_gpu_safe(
            allow_cpu_fallback=False,
            process_lister=lambda: procs,
            cuda_available=lambda: True,
        )

    assert (
        hw_guard.assert_gpu_safe(
            allow_cpu_fallback=True,
            process_lister=lambda: procs,
            cuda_available=lambda: True,
        )
        == "cpu"
    )


@pytest.mark.parametrize(
    ("mocked_procs", "expected_hit"),
    [
        (
            [
                {"name": "WavesSvc64.exe", "cmdline": "", "pid": "100"},
                {"name": "wave.exe", "cmdline": "wave.exe model.wvm", "pid": "200"},
            ],
            "wave.exe",
        ),
        (
            [
                {"name": "WavesSvc64.exe", "cmdline": "", "pid": "100"},
                {
                    "name": "python.exe",
                    "cmdline": "python.exe -m wvmx2wvm model.wvmx",
                    "pid": "201",
                },
            ],
            "python.exe (waverunsolver/wvmx2wvm)",
        ),
        (
            [
                {"name": "WavesAudioService.exe", "cmdline": "", "pid": "101"},
                {
                    "name": "pythonw.exe",
                    "cmdline": "pythonw -m waverunsolver --bigwave",
                    "pid": "202",
                },
            ],
            "pythonw.exe (waverunsolver/wvmx2wvm)",
        ),
    ],
)
def test_hw_guard_main_cli_conflict_and_cpu_fallback_mocked(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mocked_procs: list[dict[str, str]],
    expected_hit: str,
) -> None:
    calls = 0

    def _counting_lister() -> list[dict[str, str]]:
        nonlocal calls
        calls += 1
        return list(mocked_procs)

    monkeypatch.setattr(hw_guard, "_default_process_lister", _counting_lister)
    monkeypatch.setattr(hw_guard, "_torch_cuda_available", lambda: True)

    rc_block = hw_guard.main(["--json"])
    payload_block = json.loads(capsys.readouterr().out)
    assert calls == 1
    assert rc_block == 1
    assert payload_block["wave_running"] is True
    assert expected_hit in payload_block["active_processes"]
    assert payload_block["cuda_available"] is True
    assert payload_block["device"] is None
    assert payload_block["safe_for_gpu"] is False
    assert payload_block["error"] is not None
    assert expected_hit in payload_block["error"]

    rc_fb = hw_guard.main(["--allow-cpu-fallback", "--json"])
    payload_fb = json.loads(capsys.readouterr().out)
    assert calls == 2
    assert rc_fb == 0
    assert payload_fb["wave_running"] is True
    assert expected_hit in payload_fb["active_processes"]
    assert payload_fb["cuda_available"] is True
    assert payload_fb["device"] == "cpu"
    assert payload_fb["safe_for_gpu"] is False
    assert payload_fb["error"] is None

    rc_hook = hw_guard.main(
        ["--json"],
        process_lister=lambda: list(mocked_procs),
        cuda_available=lambda: True,
    )
    payload_hook = json.loads(capsys.readouterr().out)
    assert rc_hook == 1
    assert payload_hook["device"] is None
    assert payload_hook["safe_for_gpu"] is False


def test_hw_guard_main_cli_idle_mocked(capsys: pytest.CaptureFixture[str]) -> None:
    rc_idle = hw_guard.main(
        ["--json"],
        process_lister=lambda: [{"name": "WavesSvc64.exe", "cmdline": "", "pid": "100"}],
        cuda_available=lambda: True,
    )
    payload_idle = json.loads(capsys.readouterr().out)
    assert rc_idle == 0
    assert payload_idle["wave_running"] is False
    assert payload_idle["active_processes"] == []
    assert payload_idle["cuda_available"] is True
    assert payload_idle["device"] == "cuda"
    assert payload_idle["safe_for_gpu"] is True
    assert payload_idle["error"] is None


def test_hw_guard_live_and_cli_module_and_direct() -> None:
    # Live host check (Waves audio services are resident on this Windows machine)
    assert hw_guard.check_wave_processes() == []
    assert hw_guard.assert_gpu_safe() == "cuda"

    for cmd in (
        [str(PYTHON_EXE), "-m", "src.hw_guard", "--json"],
        [str(PYTHON_EXE), str(SURROGATE_ROOT / "src" / "hw_guard.py"), "--json"],
    ):
        proc = subprocess.run(
            cmd,
            cwd=str(SURROGATE_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["wave_running"] is False
        assert payload["active_processes"] == []
        assert payload["cuda_available"] is True
        assert payload["device"] == "cuda"
        assert payload["safe_for_gpu"] is True
        assert payload["error"] is None


def test_hw_guard_handles_commas_quotes_newlines_nulls_and_live_comma_cmdline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Unit cases: commas, quotes, embedded newlines, Name= tokens, Unicode, and None CommandLine
    adversarial_entries = [
        {"Name": "System Idle Process", "ProcessId": 0, "CommandLine": None},
        {"Name": "svchost.exe", "ProcessId": 123, "CommandLine": ""},
        {
            "Name": "python.exe",
            "ProcessId": 456,
            "CommandLine": 'python.exe -c "import time, sys\n\nName=fake.exe\n# café , wvmx2wvm"',
        },
    ]
    assert hw_guard.check_wave_processes(process_lister=lambda: adversarial_entries) == [
        "python.exe (waverunsolver/wvmx2wvm)"
    ]

    # 2. Live OS process lister check with commas, quotes, newlines, Unicode, and wvmx2wvm
    if sys.platform == "win32":
        exe = getattr(sys, "_base_executable", sys.executable)
        for cmdline in (
            'import sys; x="a,b"; sys.stdin.read() # , "wvmx2wvm"',
            'import sys\n\'\'\'\n\nName=fake.exe\n\'\'\'\nsys.stdin.read() # café , wvmx2wvm',
        ):
            proc = subprocess.Popen(
                [exe, "-c", cmdline],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                assert proc.poll() is None
                hits = hw_guard.check_wave_processes()
                assert "python.exe (waverunsolver/wvmx2wvm)" in hits
                with pytest.raises(hw_guard.WaveProcessConflictError):
                    hw_guard.assert_gpu_safe(allow_cpu_fallback=False, cuda_available=lambda: True)
                assert hw_guard.assert_gpu_safe(allow_cpu_fallback=True, cuda_available=lambda: True) == "cpu"

                cli_proc = subprocess.run(
                    [str(PYTHON_EXE), "-m", "src.hw_guard", "--json"],
                    cwd=str(SURROGATE_ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                    check=False,
                )
                assert cli_proc.returncode == 1, cli_proc.stderr
                cli_payload = json.loads(cli_proc.stdout)
                assert cli_payload["wave_running"] is True
                assert "python.exe (waverunsolver/wvmx2wvm)" in cli_payload["active_processes"]
                assert cli_payload["device"] is None
                assert cli_payload["safe_for_gpu"] is False
                assert cli_payload["error"] is not None

                fb_proc = subprocess.run(
                    [str(PYTHON_EXE), "-m", "src.hw_guard", "--allow-cpu-fallback", "--json"],
                    cwd=str(SURROGATE_ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                    check=False,
                )
                assert fb_proc.returncode == 0, fb_proc.stderr
                fb_cli_payload = json.loads(fb_proc.stdout)
                assert fb_cli_payload["wave_running"] is True
                assert "python.exe (waverunsolver/wvmx2wvm)" in fb_cli_payload["active_processes"]
                assert fb_cli_payload["device"] == "cpu"
                assert fb_cli_payload["safe_for_gpu"] is False
                assert fb_cli_payload["error"] is None

                capsys.readouterr()
                rc_fb = hw_guard.main(["--allow-cpu-fallback", "--json"])
                fb_payload = json.loads(capsys.readouterr().out)
                assert rc_fb == 0
                assert fb_payload["wave_running"] is True
                assert "python.exe (waverunsolver/wvmx2wvm)" in fb_payload["active_processes"]
                assert fb_payload["device"] == "cpu"
                assert fb_payload["safe_for_gpu"] is False
                assert fb_payload["error"] is None
            finally:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# 3. scoring.py 100% parity against legacy scripts on all 395 real curves
# ---------------------------------------------------------------------------


def test_scoring_parity_all_395_real_curves_and_ls_scripts() -> None:
    rc4b_score = _load_legacy_module("rc4b_score_ref", SCRIPTS_DIR / "rc4b_score.py")
    assert math.isclose(sum(scoring.WB.values()), 0.9999, abs_tol=1e-12)
    assert scoring.WB == rc4b_score.WB
    assert scoring.TIE_B == rc4b_score.TIE_B

    expected_counts = {"RC5": 144, "RC5B": 81, "LS1A": 45, "LS1B": 45, "LS2": 20, "LS3": 60}
    total_curves = 0
    ls1_curves: dict[tuple[str, int, str], dict[int, float]] = {}
    ls2_curves: dict[tuple[str, str], dict[int, float]] = {}

    for sid, exp_n in expected_counts.items():
        with open(_res_csv_path(sid), newline="", encoding="utf-8", errors="replace") as fh:
            rows = list(csv.DictReader(fh))
        groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
        for r in rows:
            if r["converged"] != "1":
                continue
            groups.setdefault((r["file"], r["design"], r["variant"]), []).append(r)
        assert len(groups) == exp_n
        total_curves += len(groups)

        for (fname, design, variant), grp in groups.items():
            rpms = [int(round(float(r["SPEED"]))) for r in grp]
            kws = [float(r["BPOWKW"]) for r in grp]
            pmaxs = [max(float(r["PMAXSI1"]), float(r["PMAXSI2"])) for r in grp]
            curve = dict(zip(rpms, kws))

            pe_ref, pen_ref, raw_ref, pk_ref = rc4b_score.method_b(curve)
            n_gt75_all_ref = sum(1 for p in pmaxs if p > 75.0)
            n_gt75_7_12_ref = sum(
                1 for rpm, p in zip(rpms, pmaxs) if 7000 <= rpm <= 12000 and p > 75.0
            )

            res = scoring.score_curve(rpms, kws, pmax=pmaxs)
            assert abs(res["P_effB"] - pe_ref) < 1e-12
            assert abs(res["penalty"] - pen_ref) < 1e-12
            assert abs(res["method_b_raw"] - raw_ref) < 1e-12
            assert res["pk_rpm"] == pk_ref
            assert res["pmax_gt75"] == (n_gt75_all_ref > 0)
            assert res["n_pmax_gt75"] == n_gt75_all_ref
            assert res["n_pmax_gt75_7_12k"] == n_gt75_7_12_ref

            # pk_new and hole_75_85 parity with score_n25/26.py
            top = {r: k for r, k in curve.items() if 9000 <= r <= 12000}
            pk_new_ref = min(r for r, k in top.items() if k >= max(top.values()) * 0.995)
            pen_new_ref = 0.25 * max(0.0, (pk_new_ref - 10500) / 1000.0)
            assert res["pk_new_rpm"] == pk_new_ref
            assert abs(res["penalty_new"] - pen_new_ref) < 1e-12
            if {7500, 8000, 8500}.issubset(curve):
                conc_ref = 0.5 * (curve[7500] + curve[8500]) - curve[8000]
                assert abs(res["concavity_kw"] - conc_ref) < 1e-12
                assert res["hole_75_85"] == (conc_ref > 0.30)

            # LS1 high-RPM rebound & slope parity (ls1_score.py:43-44)
            if sid in ("LS1A", "LS1B"):
                hi = sorted(sp for sp in curve if sp >= 11500)
                reb_ref = max([curve[b] - curve[a] for a, b in zip(hi, hi[1:])] or [0.0])
                xs_ = sorted(curve)
                ys_ = [curve[x] for x in xs_]
                p1 = rc4b_score.interp(xs_, ys_, 11500)
                p2 = rc4b_score.interp(xs_, ys_, 13500)
                slope_ref = (p1 - p2) / 2.0 if p1 is not None and p2 is not None else float("nan")
                assert abs(res["hi_rpm_rebound_kw"] - reb_ref) < 1e-12
                assert res["is_monotonic_hi"] == (reb_ref <= 0.10)
                if not math.isnan(slope_ref):
                    assert abs(res["hi_rpm_slope_kw_per_1k"] - slope_ref) < 1e-12
                ls1_curves[(sid[-1], int(design.replace("LS", "")), variant)] = curve

            # LS2 post-peak rebound parity (ls2_score.py:24-25)
            if sid == "LS2":
                xs_ = sorted(curve)
                pk7 = max((x for x in xs_ if x >= 7000), key=lambda x: curve[x])
                tail = [x for x in xs_ if x >= pk7]
                reb_post_ref = max([curve[b] - curve[a] for a, b in zip(tail, tail[1:])] or [0.0])
                assert abs(res["post_peak_rebound_kw"] - reb_post_ref) < 1e-12
                ls2_curves[(fname, variant)] = curve

    assert total_curves == 395

    # LS1 minimax verdict parity (ls1_report.py:47-50 & LS1 runner comparison.md)
    expected_minimax = {
        ("A", 0.35): [215, 235],
        ("A", 0.40): [215],
        ("B", 0.35): [215],
        ("B", 0.40): [215],
    }
    for plenum_v in ("A", "B"):
        runners = sorted({r for (pv, r, _) in ls1_curves if pv == plenum_v})
        scores_by_runner_bound: dict[tuple[int, str], float] = {}
        for run in runners:
            cals = [c for (pv, r, c) in ls1_curves if pv == plenum_v and r == run]
            stats = {}
            for cal in cals:
                sc = scoring.score_curve(
                    list(ls1_curves[(plenum_v, run, cal)].keys()),
                    list(ls1_curves[(plenum_v, run, cal)].values()),
                )
                stats[cal] = sc
            up_cal = max(stats, key=lambda c: stats[c]["method_b_raw"])
            mono = [
                c
                for c in stats
                if stats[c]["is_monotonic_hi"]
                and not math.isnan(stats[c]["hi_rpm_slope_kw_per_1k"])
            ]
            lo_cal = (
                max(mono, key=lambda c: stats[c]["hi_rpm_slope_kw_per_1k"])
                if mono
                else min(stats, key=lambda c: stats[c]["hi_rpm_rebound_kw"])
            )
            scores_by_runner_bound[(run, "upper")] = stats[up_cal]["method_b_raw"]
            scores_by_runner_bound[(run, "lower")] = stats[lo_cal]["method_b_raw"]
            assert up_cal == "C037"
            assert lo_cal == ingest_mod.LS1_LOWER_MAP[plenum_v][run]
        for tb in scoring.TIE_MINIMAX:
            assert (
                scoring.minimax_short_runner_passes(scores_by_runner_bound, tie_band=tb)
                == expected_minimax[(plenum_v, tb)]
            )


def test_scoring_synthetic_edge_cases_mvem_and_cli() -> None:
    # 1. Plateau pk_new vs pk_rpm
    res_plat = scoring.score_curve(
        [7000, 8000, 9000, 10000, 10500, 11000, 12000],
        [25.0, 31.0, 38.0, 45.0, 45.1, 45.2, 42.0],
    )
    assert res_plat["pk_rpm"] == 11000
    assert res_plat["pk_new_rpm"] == 10000
    assert abs(res_plat["penalty"] - 0.125) < 1e-12
    assert res_plat["penalty_new"] == 0.0

    # 2. Refined torque hole filter (steep 7.5->8k surge prevents false positive)
    res_surge = scoring.score_curve(
        [7500, 8000, 8500, 9000, 10000],
        [30.0, 31.0, 33.0, 36.0, 40.0],
        p_base_8000=30.5,
    )
    assert abs(res_surge["concavity_kw"] - 0.5) < 1e-12
    assert res_surge["hole_75_85"] is True
    assert res_surge["hole_75_85_refined"] is False

    res_true_hole = scoring.score_curve(
        [7500, 8000, 8500, 9000, 10000],
        [30.0, 29.8, 31.5, 36.0, 40.0],
    )
    assert res_true_hole["hole_75_85"] is True
    assert res_true_hole["hole_75_85_refined"] is True

    # 3. Sparse / no-extrapolation boundary cases
    res_single = scoring.score_curve([10000], [40.0])
    assert math.isnan(res_single["P_effB"])
    assert math.isnan(res_single["method_b_raw"])
    assert res_single["pk_rpm"] == 10000

    res_out = scoring.score_curve([4000, 5000, 6000], [15.0, 20.0, 25.0])
    assert math.isnan(res_out["P_effB"])
    assert res_out["pk_rpm"] is None
    assert res_out["penalty"] == 0.0

    # 4. MVEM tau_fill vs Throttle response method.md table (0.8 L at 5k/7k/9k/11k -> 89/63/49/40 ms)
    expected_08 = {5000: 89.0, 7000: 63.0, 9000: 49.0, 11000: 40.0}
    for rpm_ref, exp_ms in expected_08.items():
        r_tau = scoring.score_curve(
            [7000, 10000, 12000],
            [25.0, 40.0, 38.0],
            plen_vol_l=0.8,
            ref_rpm=rpm_ref,
        )
        assert abs(r_tau["tau_fill_63_ms"] - exp_ms) < 0.6
        assert abs(r_tau["tau_fill_90_ms"] - 2.3 * r_tau["tau_fill_63_ms"]) < 1e-12
        assert r_tau["lag_penalty_kw"] == 0.0

    # 5. --kappa-lag penalty above 1.40 L
    r_lag = scoring.score_curve(
        [7000, 10000, 12000],
        [25.0, 40.0, 38.0],
        plen_vol_l=2.60,
        kappa_lag=0.22,
    )
    assert abs(r_lag["lag_penalty_kw"] - 0.22 * 1.20) < 1e-12
    assert abs(r_lag["s_track"] - (r_lag["method_b_raw"] - 0.264)) < 1e-12

    # 6. Mechanical brake_power_kw identity against RC5B all cases.csv
    rc5b_df = pd.read_csv(_res_csv_path("RC5B"))
    calc_kw = scoring.brake_power_kw(rc5b_df["TORQSI"].to_numpy(), rc5b_df["SPEED"].to_numpy())
    assert float(np.max(np.abs(calc_kw - rc5b_df["BPOWKW"].to_numpy()))) < 1e-3

    # 7. CLI check (both -m and direct script)
    for cmd in (
        [str(PYTHON_EXE), "-m", "src.scoring", "--kappa-lag", "0.35"],
        [str(PYTHON_EXE), str(SURROGATE_ROOT / "src" / "scoring.py"), "--kappa-lag", "0.35"],
    ):
        proc = subprocess.run(
            cmd, cwd=str(SURROGATE_ROOT), capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr
        info = json.loads(proc.stdout)
        assert info["kappa_lag"] == 0.35
        assert info["wb_weight_sum"] == pytest.approx(0.9999, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. 01_ingest_and_audit.py artifacts, rc_rescue / rc_audit2 parity, & hygiene
# ---------------------------------------------------------------------------


def test_ingest_artifacts_counts_hygiene_and_mesh_separation() -> None:
    long_path = SURROGATE_ROOT / "data" / "ovc26_master_long.csv"
    wide_path = SURROGATE_ROOT / "data" / "ovc26_curves_wide.parquet"
    dict_path = SURROGATE_ROOT / "data" / "data_dictionary.md"
    audit_path = SURROGATE_ROOT / "reports" / "ingest_audit_summary.json"

    assert long_path.exists()
    assert wide_path.exists()
    assert dict_path.exists()
    assert audit_path.exists()

    summary = json.loads(audit_path.read_text(encoding="utf-8"))
    df_long = pd.read_csv(long_path, low_memory=False)
    df_wide = pd.read_parquet(wide_path)

    # Exact dataset row & train-eligible counts
    assert len(df_long) == 37281
    assert summary["total_long_rows"] == 37281
    assert summary["train_eligible_5mm_rows"] == 7548
    assert summary["train_eligible_25mm_rows"] == 11584
    assert summary["train_eligible_5mm_curves"] == 231
    assert summary["train_eligible_25mm_curves"] == 1000
    assert len(df_wide) == 2395

    # Zero EGT/TEXH/TW leakage
    banned_re = re.compile(r"^(?:EGT|TEXH|TW_)", re.IGNORECASE)
    assert [c for c in df_long.columns if banned_re.match(c)] == []
    assert [c for c in df_wide.columns if banned_re.match(c)] == []
    assert summary["hygiene"]["leaked_egt_tw_texh_cols"] == 0

    # RC5 quarantine (burn=0.90)
    rc5 = df_long[df_long["dataset"] == "RC5"]
    assert len(rc5) == 1872
    assert bool((~rc5["ovc26_compliant"]).all())
    assert bool((~rc5["train_eligible"]).all())
    assert set(rc5["exclude_reason"].unique()) == {"burn_0.90_non_ovc26"}

    # LS2 H40 taper & LS1 duplicate exclusion
    ls2 = df_long[df_long["dataset"] == "LS2"]
    assert len(ls2) == 560
    assert bool((ls2["is_h40_taper"] == (ls2["speed_rpm"] > 10000)).all())
    assert bool((~ls2["train_eligible"]).all())
    assert summary["hygiene"]["ls2_le10k_vs_ls1a_max_bpow_diff_kw"] < 1e-6

    # Class B / unconverged / non-IFR03 never enter train_eligible
    elig = df_long[df_long["train_eligible"]]
    assert bool((elig["model"] == "IFR03").all())
    assert bool((elig["converged"] == 1).all())
    assert bool((elig["rc_rescue_cls"] == "converged").all())
    assert bool(elig["ovc26_compliant"].all())

    # 5 mm vs 25 mm strictly separated
    assert set(df_long.loc[df_long["mesh_mm"] == 5, "dataset"].unique()) == {
        "RC5",
        "RC5B",
        "LS1A",
        "LS1B",
        "LS2",
        "LS3",
    }
    assert set(df_long.loc[df_long["mesh_mm"] == 25, "dataset"].unique()) == {"RC4B", "RC4C"}

    # XML-injected geometry non-null across all IFR03 rows
    ifr_elig = df_long[df_long["model"] == "IFR03"]
    for col in ("L_RUN", "D_RUN", "ST_DD", "L_TAP", "PLEN_VOL", "PLEN_D", "L_PRI", "L_SEC", "BELL_R", "INJ_X"):
        assert int(ifr_elig[col].isna().sum()) == 0, f"NaNs in {col}"

    # Canonical RPM_GRID (39 points, 9250..10750 at 250 rpm) & wide curve array integrity
    assert summary["rpm_grid"] == list(range(4000, 13501, 250))
    assert len(df_wide.iloc[0]["BPOWKW"]) == 39
    assert int((df_wide["dataset"] == "RC5B").sum()) == 81
    assert int((df_wide["dataset"] == "LS1A").sum()) == 45
    assert int((df_wide["dataset"] == "LS1B").sum()) == 45
    assert int((df_wide["dataset"] == "LS3").sum()) == 60
    assert int(((df_wide["dataset"] == "RC4B") & (df_wide["model"] == "IFR03")).sum()) == 500
    assert int(((df_wide["dataset"] == "RC4C") & (df_wide["model"] == "IFR03")).sum()) == 500

    # Verify unconverged points are masked to NaN in wide curves
    for _, wrow in df_wide.head(50).iterrows():
        mask = list(wrow["converged_mask"])
        bpow = list(wrow["BPOWKW"])
        assert sum(mask) == wrow["n_converged"]
        for m, val in zip(mask, bpow):
            if m:
                assert not math.isnan(val)
            else:
                assert math.isnan(val)

    # Verify rc_rescue classification counts across all 8 steps (run plan.csv resolution)
    per = summary["per_dataset"]
    assert (per["RC5"]["class_a_rows"], per["RC5"]["class_b_rows"]) == (95, 5)
    assert (per["LS1A"]["class_a_rows"], per["LS1A"]["class_b_rows"]) == (183, 7)
    assert (per["LS1B"]["class_a_rows"], per["LS1B"]["class_b_rows"]) == (157, 0)
    assert (per["LS2"]["class_a_rows"], per["LS2"]["class_b_rows"]) == (55, 1)
    assert (per["LS3"]["class_a_rows"], per["LS3"]["class_b_rows"]) == (178, 6)
    assert (per["RC5B"]["class_a_rows"], per["RC5B"]["class_b_rows"]) == (252, 18)
    assert (per["RC4B"]["class_a_rows"], per["RC4B"]["class_b_rows"]) == (407, 20)
    assert (per["RC4C"]["class_a_rows"], per["RC4C"]["class_b_rows"]) == (425, 38)
    for clean_sid in ("RC5", "LS1A", "LS1B", "RC4B", "RC4C"):
        assert per[clean_sid]["disk_convergence_csv_mismatches"] == 0


def test_wvmx_xml_ovc26_spot_audit_parity() -> None:
    """Spot-check built .wvmx session.xml files across campaigns (rc_audit2.py parity)."""
    rc_build = _load_legacy_module("rc_build_ref", SCRIPTS_DIR / "rc_build.py")
    rc_ext2 = _load_legacy_module("rc_ext2_ref", SCRIPTS_DIR / "rc_ext2.py")

    def _param(xml_text: str, name: str) -> float:
        m = re.search(
            rf'<parameter name="{name}"[^>]*>.*?<scalar name="value"[^>]*>([^<]*)<',
            xml_text,
            re.S,
        )
        assert m is not None, name
        return float(m.group(1).strip())

    sample_checks = [
        ("RC5", "RC5 P+40 c01", 270.0, False, False),
        ("RC5B", "RC5B D1 s007", 230.0, False, False),
        ("LS1A", "LS1A R215 s007", 230.0, False, False),
        ("LS1B", "LS1B R215 s007", 230.0, True, False),
        ("LS2", "LS2A R215 lower s246", 230.0, False, True),
        ("LS3", "LS3A R215 D52 lower s246", 230.0, False, False),
        ("RC4B", "RC4B s001 IFR03", 230.0, False, False),
        ("RC4C", "RC4C s001 IFR03", 230.0, False, False),
    ]
    for sid, fname, exp_l_pri, expect_plenum5, expect_burn_f in sample_checks:
        wvmx_path = _step_dir_path(sid) / "models" / f"{fname}.wvmx"
        assert wvmx_path.exists()
        xml_text = zipfile.ZipFile(wvmx_path).read("session.xml").decode("utf-8")

        # OVC26 lock checks: CD_THR, ambient, manual cams
        assert math.isclose(_param(xml_text, "CD_THR"), 0.92, abs_tol=1e-6)
        assert math.isclose(_param(xml_text, "P_AMB"), 0.9785, abs_tol=1e-6)
        assert math.isclose(_param(xml_text, "T_AMB"), 293.15, abs_tol=1e-6)
        for lab, tgt in (
            ("Valve Lift Profile_1", (-206.0, 62.0)),
            ("Valve Lift Profile_2", (-53.0, 199.0)),
        ):
            s, e = rc_ext2._ref(xml_text, lab)
            block = xml_text[s:e]
            ang = rc_ext2._arr(block, "angle")[1]
            lift = rc_ext2._arr(block, "lift")[1]
            z0, z1 = rc_ext2.zero_points(ang, lift)
            assert abs(z0 - tgt[0]) < 5e-3 and abs(z1 - tgt[1]) < 5e-3

        # XML-injected L_PRI check in first case composite
        comp0 = rc_build.comp_dict(rc_build.case_comps(xml_text)[2][0])
        assert math.isclose(float(comp0["L_PRI"]), exp_l_pri, abs_tol=1e-6)
        assert math.isclose(float(comp0["L_SEC"]), 377.0, abs_tol=1e-6)

        if expect_plenum5:
            assert "PLENUM_LINK_12" in xml_text
        if expect_burn_f:
            assert "BURN_F" in xml_text


def test_negative_rejection_and_isolated_cli_ingestion(tmp_path: Path) -> None:
    # 1. Direct API rejection of pre-OVC26 campaigns, IFR Data.txt, TORQ_COMP
    for bad_id in ("OVC13", "OVC25", "RC0", "RC4", "N27"):
        with pytest.raises(ingest_mod.Ovc26ComplianceError):
            ingest_mod.validate_pool_source(bad_id)

    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.validate_pool_source("POOL1", paths=[tmp_path / "IFR Data.txt"])

    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.validate_pool_source("POOL1", columns=["SPEED", "TORQ_COMP"])

    # 2. Synthetic pool directory with non-OVC26 Cd=0.96 rejected by audit_and_ingest_pool
    bad_pool = tmp_path / "BADPOOL"
    bad_pool.mkdir()
    facts_bad = json.dumps(
        {
            "cd": 0.96,
            "burn": 1.0,
            "ambient": [293.15, 0.9785, "dry"],
            "manual_cams": {"intake_scale": 1.0},
            "dx_cap": 5.0,
        }
    )
    pd.DataFrame(
        [
            {
                "file": "BAD s001",
                "case": 1,
                "model": "IFR03",
                "variant": "C037",
                "design": "LS255",
                "SPEED": 10000,
                "AFR": 8.5,
                "T_Coolant": 350,
                "K_INTAKE": "",
                "BURN": "",
                "L_RUN": 255,
                "D_RUN": 50,
                "ST_DD": -11.2,
                "L_TAP": 65,
                "PLEN_VOL": 2.6e6,
                "PLEN_D": 155.28,
                "D_CP": 58,
                "L_CP": 220,
                "L_DIFF": 122.5,
                "K_SEP": 0.0901,
                "K_CPSEP": 0.1527,
                "facts": facts_bad,
                "s_fric": 0.0,
                "bdur_mult": 1.0,
                "ca50": 10.0,
                "cf_fwd": 0.9,
                "cf_rev": 0.9,
                "w_open": 1.0,
                "k_intake": 1.1,
            }
        ]
    ).to_csv(bad_pool / "BADPOOL study variants.csv", index=False)
    pd.DataFrame(
        [
            {
                "file": "BAD s001",
                "case": 1,
                "model": "IFR03",
                "variant": "C037",
                "design": "LS255",
                "SPEED": 10000,
                "AFR": 8.5,
                "converged": 1,
                "TORQSI": 38.0,
                "BPOWKW": 39.8,
                "AIRKGH": 140.0,
                "PMAXSI1": 70.0,
                "PMAXSI2": 70.0,
                "VOLEF1": 0.95,
                "VOLEF2": 0.95,
                "PMEPSI": -0.5,
                "EGT_PRIMARY_OUT_1": 900.0,
            }
        ]
    ).to_csv(bad_pool / "BADPOOL all cases.csv", index=False)

    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(bad_pool, sid="BADPOOL", require_audit_txt=False)

    # 3. CLI negative rejection via --out-dir + --extra-pool without touching production data
    ifr_file = tmp_path / "IFR Data.txt"
    ifr_file.write_text("8000,35.0\n", encoding="utf-8")
    iso_dir = tmp_path / "iso_neg"
    proc_neg = subprocess.run(
        [
            str(PYTHON_EXE),
            str(SURROGATE_ROOT / "src" / "01_ingest_and_audit.py"),
            "--out-dir",
            str(iso_dir),
            "--sources",
            "LS2",
            "--extra-pool",
            str(ifr_file),
        ],
        cwd=str(SURROGATE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_neg.returncode != 0

    # 4. Isolated --out-dir + --sources CLI smoke test (both -m and direct script)
    iso_ok = tmp_path / "iso_ok"
    proc_ok = subprocess.run(
        [
            str(PYTHON_EXE),
            str(SURROGATE_ROOT / "src" / "01_ingest_and_audit.py"),
            "--out-dir",
            str(iso_ok),
            "--sources",
            "LS2",
        ],
        cwd=str(SURROGATE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert (iso_ok / "data" / "ovc26_master_long.csv").exists()
    assert (iso_ok / "data" / "ovc26_curves_wide.parquet").exists()
    assert (iso_ok / "reports" / "ingest_audit_summary.json").exists()


# ---------------------------------------------------------------------------
# 5. M1 Iteration 2 adversarial regression tests (CE-1..CE-5 & var-geometry)
# ---------------------------------------------------------------------------

_OVC26_MANUAL_CAMS: dict[str, Any] = {
    "exhaust_old_zero": [-55.0, 201.0],
    "exhaust_scale": 0.984375,
    "intake_old_zero": [-218.0, 74.0],
    "intake_scale": 0.917808,
}


def _write_synthetic_ovc26_pool(
    pool_dir: Path,
    sid: str = "SYNPOOL",
    *,
    facts_overrides: dict[str, Any] | None = None,
    sv_rows_override: list[dict[str, Any]] | None = None,
    ac_rows_override: list[dict[str, Any]] | None = None,
    extra_sv_cols: dict[str, Any] | None = None,
    extra_ac_cols: dict[str, Any] | None = None,
) -> Path:
    pool_dir.mkdir(parents=True, exist_ok=True)
    facts: dict[str, Any] = {
        "cd": 0.92,
        "burn": 1.0,
        "ambient": [293.15, 0.9785, "dry"],
        "manual_cams": dict(_OVC26_MANUAL_CAMS),
        "dx_cap": 5.0,
    }
    if facts_overrides:
        for k, v in facts_overrides.items():
            if v is None:
                facts.pop(k, None)
            else:
                facts[k] = v
    facts_str = json.dumps(facts)

    sv_rows = sv_rows_override or [
        {
            "file": f"{sid} s001",
            "case": 1,
            "model": "IFR03",
            "variant": "C037",
            "design": "LS255",
            "SPEED": 10000,
            "AFR": 8.5,
            "T_Coolant": 350,
            "CD_THR": 0.92,
            "K_INTAKE": 1.1,
            "BURN": 1.0,
            "L_RUN": 255.0,
            "D_RUN": 50.0,
            "ST_DD": -11.2,
            "L_TAP": 65.0,
            "PLEN_VOL": 2.6e6,
            "PLEN_D": 155.28,
            "D_CP": 58.0,
            "L_CP": 220.0,
            "L_DIFF": 122.5,
            "K_SEP": 0.0901,
            "K_CPSEP": 0.1527,
            "facts": facts_str,
            "s_fric": 0.0,
            "bdur_mult": 1.0,
            "ca50": 10.0,
            "cf_fwd": 0.9,
            "cf_rev": 0.9,
            "w_open": 1.0,
            "k_intake": 1.1,
        }
    ]
    ac_rows = ac_rows_override or [
        {
            "file": f"{sid} s001",
            "case": 1,
            "model": "IFR03",
            "variant": "C037",
            "design": "LS255",
            "SPEED": 10000,
            "AFR": 8.5,
            "converged": 1,
            "TORQSI": 38.0,
            "BPOWKW": 39.7935,
            "AIRKGH": 140.0,
            "PMAXSI1": 70.0,
            "PMAXSI2": 70.0,
            "VOLEF1": 0.95,
            "VOLEF2": 0.95,
            "PMEPSI": -0.5,
        }
    ]
    if extra_sv_cols:
        for r in sv_rows:
            r.update(extra_sv_cols)
    if extra_ac_cols:
        for r in ac_rows:
            r.update(extra_ac_cols)
    pd.DataFrame(sv_rows).to_csv(pool_dir / f"{sid} study variants.csv", index=False)
    pd.DataFrame(ac_rows).to_csv(pool_dir / f"{sid} all cases.csv", index=False)
    return pool_dir


@pytest.mark.parametrize(
    "bad_col",
    [
        "comp_data_torque",
        "COMP_TORQ",
        "comp-data-torque",
        "dyno_torque",
        "TORQ_DATA_COMP",
        "ifr_data",
    ],
)
def test_ce1_banned_torque_columns_rejected_and_real_columns_safe(
    tmp_path: Path, bad_col: str
) -> None:
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.validate_pool_source("SYNPOOL", columns=["SPEED", "TORQSI", bad_col])

    pool = _write_synthetic_ovc26_pool(
        tmp_path / f"pool_{bad_col}",
        sid="CE1POOL",
        extra_ac_cols={bad_col: 35.0},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(pool, sid="CE1POOL", require_audit_txt=False)

    # Real OVC26 columns must never trigger false positives
    real_cols = list(pd.read_csv(SURROGATE_ROOT / "data" / "ovc26_master_long.csv", nrows=0).columns)
    assert ingest_mod.validate_pool_source("RC5B", columns=real_cols) == []


def test_ce2_ce3_ce4_ce5_adversarial_pool_rejections(tmp_path: Path) -> None:
    # CE-2a: CD_THR=0.96 in CSV when 'cd' omitted from facts
    p_cd = _write_synthetic_ovc26_pool(
        tmp_path / "ce2_cd",
        sid="CE2CD",
        facts_overrides={"cd": None},
        extra_sv_cols={"CD_THR": 0.96},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_cd, sid="CE2CD", require_audit_txt=False)

    # CE-2b: 'cd' omitted in facts AND CD_THR missing/NaN in CSV (no silent 0.92 default)
    p_cd_none = _write_synthetic_ovc26_pool(
        tmp_path / "ce2_cd_none",
        sid="CE2CDNONE",
        facts_overrides={"cd": None},
        extra_sv_cols={"CD_THR": ""},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_cd_none, sid="CE2CDNONE", require_audit_txt=False)

    # CE-2c: BURN=0.90 in CSV contradicting facts['burn']=1.0
    p_burn = _write_synthetic_ovc26_pool(
        tmp_path / "ce2_burn",
        sid="CE2BURN",
        facts_overrides={"burn": 1.0},
        extra_sv_cols={"BURN": 0.90},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_burn, sid="CE2BURN", require_audit_txt=False)

    # CE-2d: P_AMB / T_AMB in all cases.csv contradicting facts['ambient'], plus humid tag
    p_amb = _write_synthetic_ovc26_pool(
        tmp_path / "ce2_amb",
        sid="CE2AMB",
        extra_ac_cols={"P_AMB": 1.0, "T_AMB": 300.0},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_amb, sid="CE2AMB", require_audit_txt=False)

    p_humid = _write_synthetic_ovc26_pool(
        tmp_path / "ce2_humid",
        sid="CE2HUMID",
        facts_overrides={"ambient": [293.15, 0.9785, "humid"]},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_humid, sid="CE2HUMID", require_audit_txt=False)

    # CE-3: Wrong manual_cams values inside facts
    p_cams = _write_synthetic_ovc26_pool(
        tmp_path / "ce3_cams",
        sid="CE3CAMS",
        facts_overrides={"manual_cams": {"intake_scale": 1.0}},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_cams, sid="CE3CAMS", require_audit_txt=False)

    p_cams_shifted = _write_synthetic_ovc26_pool(
        tmp_path / "ce3_cams_shift",
        sid="CE3CAMSSHIFT",
        facts_overrides={
            "manual_cams": {
                "exhaust_old_zero": [-40.0, 180.0],
                "exhaust_scale": 0.984375,
                "intake_old_zero": [-200.0, 50.0],
                "intake_scale": 0.917808,
            }
        },
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_cams_shifted, sid="CE3CAMSSHIFT", require_audit_txt=False)

    # CE-4a: Zero IFR03 rows (LEGACY_OVC17 only)
    p_nonifr = _write_synthetic_ovc26_pool(
        tmp_path / "ce4_nonifr",
        sid="CE4NONIFR",
        extra_sv_cols={"model": "LEGACY_OVC17"},
        extra_ac_cols={"model": "LEGACY_OVC17"},
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_nonifr, sid="CE4NONIFR", require_audit_txt=False)

    # CE-4b: Mixed IFR03 compliant + non-compliant non-IFR03 row via audit_and_ingest_pool
    p_mix = _write_synthetic_ovc26_pool(tmp_path / "ce4_mix", sid="CE4MIX")
    sv_mix = pd.read_csv(p_mix / "CE4MIX study variants.csv")
    ac_mix = pd.read_csv(p_mix / "CE4MIX all cases.csv")
    sv_bad = sv_mix.copy()
    sv_bad["case"] = 2
    sv_bad["model"] = "LEGACY_OVC17"
    ac_bad = ac_mix.copy()
    ac_bad["case"] = 2
    ac_bad["model"] = "LEGACY_OVC17"
    pd.concat([sv_mix, sv_bad], ignore_index=True).to_csv(
        p_mix / "CE4MIX study variants.csv", index=False
    )
    pd.concat([ac_mix, ac_bad], ignore_index=True).to_csv(
        p_mix / "CE4MIX all cases.csv", index=False
    )
    with pytest.raises(ingest_mod.Ovc26ComplianceError):
        ingest_mod.audit_and_ingest_pool(p_mix, sid="CE4MIX", require_audit_txt=False)

    # CE-5: Nested runs/IFR Data.txt inside pool subdirectory (CLI --extra-pool)
    p_sub = _write_synthetic_ovc26_pool(tmp_path / "ce5_sub", sid="CE5SUB")
    (p_sub / "runs").mkdir()
    (p_sub / "runs" / "IFR Data.txt").write_text("8000,35.0\n", encoding="utf-8")
    proc_ce5 = subprocess.run(
        [
            str(PYTHON_EXE),
            str(SURROGATE_ROOT / "src" / "01_ingest_and_audit.py"),
            "--out-dir",
            str(tmp_path / "iso_ce5"),
            "--sources",
            "LS2",
            "--extra-pool",
            str(p_sub),
        ],
        cwd=str(SURROGATE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ce5.returncode != 0


def test_variable_geometry_extra_pool_and_wvd_unopened(tmp_path: Path) -> None:
    pool_dir = _write_synthetic_ovc26_pool(tmp_path / "vargeo", sid="VARGEO")
    sv_df = pd.read_csv(pool_dir / "VARGEO study variants.csv")
    ac_df = pd.read_csv(pool_dir / "VARGEO all cases.csv")

    # Case 1: explicit custom geometry overrides
    sv_df.loc[0, "L_PRI"] = 245.0
    sv_df.loc[0, "L_SEC"] = 360.0
    sv_df.loc[0, "BELL_R"] = 0.35
    sv_df.loc[0, "INJ_X"] = 45.0
    sv_df.loc[0, "L_TAP"] = 40.0

    # Case 2: NaN geometry values with design='P+40' -> campaign defaults
    sv_row2 = sv_df.iloc[0].copy()
    sv_row2["case"] = 2
    sv_row2["design"] = "P+40"
    sv_row2["SPEED"] = 10500
    for c in ("L_PRI", "L_SEC", "BELL_R", "INJ_X", "L_TAP"):
        sv_row2[c] = float("nan")
    ac_row2 = ac_df.iloc[0].copy()
    ac_row2["case"] = 2
    ac_row2["design"] = "P+40"
    ac_row2["SPEED"] = 10500

    pd.concat([sv_df, pd.DataFrame([sv_row2])], ignore_index=True).to_csv(
        pool_dir / "VARGEO study variants.csv", index=False
    )
    pd.concat([ac_df, pd.DataFrame([ac_row2])], ignore_index=True).to_csv(
        pool_dir / "VARGEO all cases.csv", index=False
    )

    # Benign .wvd binary inside runs/ must never be opened or rejected
    (pool_dir / "runs").mkdir()
    (pool_dir / "runs" / "VARGEO_s001.wvd").write_bytes(b"\x00\xff\xfeBINARY_WVD")

    iso_out = tmp_path / "iso_vargeo"
    proc = subprocess.run(
        [
            str(PYTHON_EXE),
            str(SURROGATE_ROOT / "src" / "01_ingest_and_audit.py"),
            "--out-dir",
            str(iso_out),
            "--sources",
            "LS2",
            "--extra-pool",
            str(pool_dir),
        ],
        cwd=str(SURROGATE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    df_long = pd.read_csv(iso_out / "data" / "ovc26_master_long.csv", low_memory=False)
    vg = df_long[df_long["dataset"] == "VARGEO"].sort_values("case").reset_index(drop=True)
    assert len(vg) == 2
    assert vg.loc[0, ["L_PRI", "L_SEC", "BELL_R", "INJ_X", "L_TAP"]].tolist() == [
        245.0,
        360.0,
        0.35,
        45.0,
        40.0,
    ]
    assert vg.loc[1, ["L_PRI", "L_SEC", "BELL_R", "INJ_X", "L_TAP"]].tolist() == [
        270.0,
        377.0,
        0.25,
        24.0,
        65.0,
    ]


def test_d2_ltap_csv_first_and_zero_row_pool_rejection(tmp_path: Path) -> None:
    # 1. design="D2" reads L_TAP from CSV first (35.0) and falls back to 27.0 only on NaN
    d2_pool = _write_synthetic_ovc26_pool(tmp_path / "d2_ltap", sid="D2LTAP")
    sv_df = pd.read_csv(d2_pool / "D2LTAP study variants.csv")
    ac_df = pd.read_csv(d2_pool / "D2LTAP all cases.csv")

    sv_df.loc[0, "design"] = "D2"
    sv_df.loc[0, "L_TAP"] = 35.0
    ac_df.loc[0, "design"] = "D2"

    sv_row2 = sv_df.iloc[0].copy()
    sv_row2["case"] = 2
    sv_row2["SPEED"] = 10500
    sv_row2["L_TAP"] = float("nan")
    ac_row2 = ac_df.iloc[0].copy()
    ac_row2["case"] = 2
    ac_row2["SPEED"] = 10500

    pd.concat([sv_df, pd.DataFrame([sv_row2])], ignore_index=True).to_csv(
        d2_pool / "D2LTAP study variants.csv", index=False
    )
    pd.concat([ac_df, pd.DataFrame([ac_row2])], ignore_index=True).to_csv(
        d2_pool / "D2LTAP all cases.csv", index=False
    )

    df_d2 = ingest_mod.audit_and_ingest_pool(d2_pool, sid="D2LTAP", require_audit_txt=False)
    df_d2 = df_d2.sort_values("case").reset_index(drop=True)
    assert df_d2["L_TAP"].tolist() == [35.0, 27.0]

    # 2. 0-row extra pool raises Ovc26ComplianceError / clean [REJECTED] exit 1 (never IndexError)
    empty_pool = tmp_path / "empty_pool"
    empty_pool.mkdir()
    pd.DataFrame(columns=sv_df.columns).to_csv(
        empty_pool / "EMPTYPOOL study variants.csv", index=False
    )
    pd.DataFrame(columns=ac_df.columns).to_csv(
        empty_pool / "EMPTYPOOL all cases.csv", index=False
    )

    with pytest.raises(ingest_mod.Ovc26ComplianceError, match="zero rows"):
        ingest_mod.audit_and_ingest_pool(empty_pool, sid="EMPTYPOOL", require_audit_txt=False)

    proc_empty = subprocess.run(
        [
            str(PYTHON_EXE),
            str(SURROGATE_ROOT / "src" / "01_ingest_and_audit.py"),
            "--out-dir",
            str(tmp_path / "iso_empty"),
            "--sources",
            "LS2",
            "--extra-pool",
            str(empty_pool),
        ],
        cwd=str(SURROGATE_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert proc_empty.returncode == 1
    assert "[REJECTED]" in proc_empty.stderr
    assert "IndexError" not in proc_empty.stderr
