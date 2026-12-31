"""Shared PID-file persistence and stale-daemon reaping for subprocess engines.

Used by the Qwen, MOSS, SDXL, and FIBO daemons in backend/generator.py so all
four share a single audited implementation instead of four copy-pasted copies.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path


def read_pid(pid_file: Path) -> int | None:
    try:
        value = int(pid_file.read_text("utf-8").strip())
        return value if value > 1 else None
    except (OSError, UnicodeError, ValueError):
        return None


def write_pid(pid_file: Path, pid: int) -> None:
    pid_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = pid_file.with_name(f".{pid_file.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(str(pid), encoding="utf-8")
        os.replace(tmp, pid_file)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


def remove_pid(pid_file: Path, pid: int | None = None) -> None:
    current = read_pid(pid_file)
    if current is not None and (pid is None or current == pid):
        try:
            pid_file.unlink()
        except OSError:
            pass


def cleanup_stale_daemon(
    pid_file: Path,
    script_name: str,
    *,
    required_flag: str = "--serve",
    kill_fn=None,
    run_fn=None,
) -> bool:
    """Reap a resident engine daemon left behind by a crashed parent.

    Only ever signals a PID whose live command line still contains both
    `script_name` and `required_flag`, preventing accidental kills if the OS
    recycled the PID.
    """
    _kill = kill_fn or os.kill
    _run = run_fn or subprocess.run
    pid = read_pid(pid_file)
    if pid is None or pid == os.getpid():
        return True
    try:
        _kill(pid, 0)
    except ProcessLookupError:
        remove_pid(pid_file, pid)
        return True
    except PermissionError:
        return False
    try:
        result = _run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, timeout=2)
        command = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    if not command:
        try:
            _kill(pid, 0)
            return False
        except ProcessLookupError:
            remove_pid(pid_file, pid)
            return True
    if script_name not in command or (required_flag and required_flag not in command):
        remove_pid(pid_file, pid)
        return True
    try:
        _kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        remove_pid(pid_file, pid)
        return True
    except PermissionError:
        return False
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            _kill(pid, 0)
        except ProcessLookupError:
            remove_pid(pid_file, pid)
            return True
        time.sleep(0.05)
    try:
        _kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    remove_pid(pid_file, pid)
    return True
