"""Hardware power & GPU contention guard for Ricardo WAVE solver isolation.

Blocks CUDA / GPU execution whenever an active Ricardo WAVE solver process
(`wave.exe`, `bigwave.exe`, `waverunsolver*`, or `python.exe`/`pythonw.exe`
invoking `waverunsolver` or `wvmx2wvm`) is detected, while ignoring unrelated
Windows audio services (`WavesAudioService.exe`, `WavesSvc64.exe`,
`WavesSysSvc64.exe`), GUI/build tools (`WaveBuild.exe`), and self/pytest runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)

ProcessEntry = str | tuple[str, str] | Mapping[str, Any]

_SOLVER_EXACT_NAMES = frozenset({"wave", "wave.exe", "bigwave", "bigwave.exe"})
_SOLVER_PREFIXES = ("waverunsolver",)
_PYTHON_WRAPPER_NAMES = frozenset({"python", "python.exe", "pythonw", "pythonw.exe"})
_WRAPPER_CMD_RE = re.compile(r"(?i)\b(?:waverunsolver|wvmx2wvm)\b")
_SELF_TEST_GUARD_RE = re.compile(
    r"(?i)(?:"
    r"(?:^|[\s\"'])-m\s+(?:pytest|src\.hw_guard|hw_guard)(?:\s|$)"
    r"|(?:^|[\s\"'\\/])pytest(?:\.exe|-script\.py)?(?:\s|\"|'|$)"
    r"|(?:^|[\s\"'\\/])(?:src[\\/])?hw_guard\.py(?:\s|\"|'|$)"
    r")"
)


class WaveProcessConflictError(RuntimeError):
    """Raised when Ricardo WAVE solver processes are active and GPU usage is unsafe."""


def _default_process_lister() -> list[dict[str, str]]:
    """Enumerate running OS processes with name, pid, and command line."""
    own_pid = str(os.getpid())
    if sys.platform == "win32":
        ps_cmd = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "@(Get-CimInstance Win32_Process | "
            "Select-Object Name,ProcessId,CommandLine) | "
            "ConvertTo-Json -Compress"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=True,
            )
            payload = json.loads((res.stdout or "").strip() or "[]")
            if payload is None:
                payload = []
            elif isinstance(payload, dict):
                payload = [payload]
            out: list[dict[str, str]] = []
            for row in payload:
                if not isinstance(row, Mapping):
                    continue
                name = str(row.get("Name") or "").strip()
                raw_pid = row.get("ProcessId")
                pid = "" if raw_pid is None else str(raw_pid).strip()
                if not name or pid == own_pid:
                    continue
                out.append(
                    {
                        "name": name,
                        "cmdline": str(row.get("CommandLine") or "").strip(),
                        "pid": pid,
                    }
                )
            return out
        except (FileNotFoundError, subprocess.SubprocessError, OSError, json.JSONDecodeError):
            res = subprocess.run(
                ["tasklist", "/FO", "CSV", "/NH"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=True,
            )
            out = []
            for row in csv.reader(ln for ln in (res.stdout or "").splitlines() if ln.strip()):
                if len(row) < 2:
                    continue
                name = row[0].strip()
                pid = row[1].strip()
                if not name or pid == own_pid:
                    continue
                out.append({"name": name, "cmdline": "", "pid": pid})
            return out

    res = subprocess.run(
        ["ps", "-eo", "pid=,comm=,args="],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    out = []
    for ln in res.stdout.splitlines():
        parts = ln.strip().split(None, 2)
        if len(parts) < 2 or parts[0] == own_pid:
            continue
        out.append(
            {
                "pid": parts[0],
                "name": parts[1],
                "cmdline": parts[2] if len(parts) > 2 else "",
            }
        )
    return out


def _normalize_entry(entry: ProcessEntry) -> tuple[str, str]:
    if isinstance(entry, str):
        return entry.strip(), ""
    if isinstance(entry, tuple):
        name = str(entry[0]).strip() if len(entry) > 0 else ""
        cmdline = str(entry[1]).strip() if len(entry) > 1 else ""
        return name, cmdline
    if isinstance(entry, Mapping):
        name = str(entry.get("name") or entry.get("Name") or "").strip()
        cmdline = str(entry.get("cmdline") or entry.get("CommandLine") or "").strip()
        return name, cmdline
    raise TypeError(f"Unsupported process entry type: {type(entry)!r}")


def _match_wave_entry(entry: ProcessEntry) -> str | None:
    name, cmdline = _normalize_entry(entry)
    if not name:
        return None
    base = os.path.basename(name).lower()
    if base in _SOLVER_EXACT_NAMES or any(base.startswith(p) for p in _SOLVER_PREFIXES):
        return name
    if (
        base in _PYTHON_WRAPPER_NAMES
        and cmdline
        and _WRAPPER_CMD_RE.search(cmdline)
        and not _SELF_TEST_GUARD_RE.search(cmdline)
    ):
        return f"{name} (waverunsolver/wvmx2wvm)"
    return None


def _torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def check_wave_processes(
    process_lister: Callable[[], Iterable[ProcessEntry]] | None = None,
) -> list[str]:
    """Return active Ricardo WAVE solver process names (empty list if idle)."""
    lister = process_lister if process_lister is not None else _default_process_lister
    matched: list[str] = []
    for entry in lister():
        hit = _match_wave_entry(entry)
        if hit is not None:
            matched.append(hit)
    return matched


def assert_gpu_safe(
    allow_cpu_fallback: bool = False,
    process_lister: Callable[[], Iterable[ProcessEntry]] | None = None,
    cuda_available: Callable[[], bool] | None = None,
) -> str:
    """Verify no Ricardo WAVE solver is active before selecting compute device.

    Returns ``"cuda"`` or ``"cpu"``; raises ``WaveProcessConflictError`` if WAVE
    is running and ``allow_cpu_fallback`` is ``False``.
    """
    active = check_wave_processes(process_lister=process_lister)
    if active:
        if allow_cpu_fallback:
            logger.warning(
                "Ricardo WAVE solver process(es) active (%s); falling back to CPU.",
                ", ".join(active),
            )
            return "cpu"
        raise WaveProcessConflictError(
            f"Ricardo WAVE solver process(es) active: {', '.join(active)}. "
            "GPU execution blocked; pass allow_cpu_fallback=True or wait for WAVE to finish."
        )

    has_cuda = cuda_available() if cuda_available is not None else _torch_cuda_available()
    return "cuda" if has_cuda else "cpu"


def main(
    argv: list[str] | None = None,
    process_lister: Callable[[], Iterable[ProcessEntry]] | None = None,
    cuda_available: Callable[[], bool] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Check hardware isolation against active Ricardo WAVE solver processes."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON status.",
    )
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="Return 'cpu' instead of failing when a WAVE solver is running.",
    )
    args = parser.parse_args(argv)

    raw_procs: list[ProcessEntry] | None = None

    def _cached_lister() -> list[ProcessEntry]:
        nonlocal raw_procs
        if raw_procs is None:
            lister = process_lister if process_lister is not None else _default_process_lister
            raw_procs = list(lister())
        return raw_procs

    active = check_wave_processes(process_lister=_cached_lister)
    has_cuda = cuda_available() if cuda_available is not None else _torch_cuda_available()
    device: str | None = None
    error: str | None = None
    exit_code = 0
    try:
        device = assert_gpu_safe(
            allow_cpu_fallback=args.allow_cpu_fallback,
            process_lister=_cached_lister,
            cuda_available=lambda: has_cuda,
        )
    except WaveProcessConflictError as exc:
        error = str(exc)
        exit_code = 1

    payload = {
        "wave_running": bool(active),
        "active_processes": active,
        "cuda_available": has_cuda,
        "device": device,
        "safe_for_gpu": (not active) and has_cuda,
        "error": error,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        if error:
            print(f"[BLOCKED] {error}", file=sys.stderr)
        else:
            print(
                f"[OK] wave_running={payload['wave_running']} "
                f"cuda_available={has_cuda} device={device}"
            )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
