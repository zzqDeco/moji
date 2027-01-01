"""Persistent Colab kernel driver that runs moji-colab and keeps the G4 kernel BUSY forever."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

RUN_NAME = os.environ.get("MOJI_RUN_NAME", "g4_transformer_v1")
PRESET = os.environ.get("MOJI_PRESET", "colab_g4_transformer")
RUN_DIR = Path(os.environ.get("MOJI_REMOTE_DIR", f"/content/runs/{RUN_NAME}"))
PID_FILE = RUN_DIR / "moji.pid"
STATUS_FILE = RUN_DIR / "run_status.json"
DRIVE_SYNC_PID_FILE = RUN_DIR / "drive_sync.pid"
DRIVE_SYNC_LOG_FILE = RUN_DIR / "drive_sync.log"
DRIVE_SYNC_SCRIPT = Path("/content/moji/scripts/colab_in_vm_drive_sync.py")
DRIVE_DST_DIR = Path("/content/drive/MyDrive/moji/runs") / RUN_NAME
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
LOG_FILE = RUN_DIR / "train.log"
OFFSET_FILE = RUN_DIR / ".driver_log_offset"
STOP_FILE = RUN_DIR / "STOP_KEEP_ALIVE"
LEASE_SEC = float(os.environ.get("MOJI_DRIVER_LEASE_SEC", "1500"))

CMD = [
    "/usr/bin/python3",
    "-m",
    "moji.colab_runner",
    "--preset",
    PRESET,
    "--save-dir",
    str(RUN_DIR),
    "--stage1-updates",
    "0",
    "--stage2-updates",
    "4000",
    "--final-eval-seeds",
    "500",
    "--auto-resume",
    "--keep-alive",
    "log_interval=2",
]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


PAUSE_FILE = RUN_DIR / "PAUSE_TRAINING"


def _stop_pid(pid: int) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                return
        deadline = time.monotonic() + (10.0 if sig == signal.SIGTERM else 3.0)
        while time.monotonic() < deadline:
            if not _pid_alive(pid):
                return
            time.sleep(0.25)


def _gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        )
        return out.strip().replace("\n", " | ")
    except Exception:
        return "n/a"


def _ensure_process() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if PAUSE_FILE.exists():
        if PID_FILE.exists():
            try:
                existing_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
                if _pid_alive(existing_pid):
                    print(f"[colab-driver] Stopping moji-colab PID {existing_pid} due to {PAUSE_FILE}...", flush=True)
                    _stop_pid(existing_pid)
            except ValueError:
                pass
            PID_FILE.unlink(missing_ok=True)
        print(
            f"[colab-driver] Training paused via {PAUSE_FILE}; holding pure keep-alive without launching training.",
            flush=True,
        )
        return -1

    if PID_FILE.exists():
        try:
            existing_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if _pid_alive(existing_pid):
                print(f"[colab-driver] Attached to existing moji-colab PID {existing_pid}", flush=True)
                return existing_pid
        except ValueError:
            pass

    if STATUS_FILE.is_file():
        try:
            status_data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
            if isinstance(status_data, dict) and status_data.get("status") == "completed":
                print(
                    "[colab-driver] Training already completed per run_status.json; "
                    "holding pure keep-alive without relaunching.",
                    flush=True,
                )
                return 0
        except Exception:
            pass

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    env.setdefault("MOJI_XLA_CACHE_DIR", "/tmp/moji_xla_cache")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"/content/moji/src:{existing_pp}" if existing_pp else "/content/moji/src"

    with open(LOG_FILE, "a", encoding="utf-8") as log_fp:
        proc = subprocess.Popen(
            CMD,
            cwd="/content/moji",
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    PID_FILE.write_text(f"{proc.pid}\n", encoding="utf-8")
    print(f"[colab-driver] Launched moji-colab PID {proc.pid}: {' '.join(CMD)}", flush=True)
    return proc.pid


def _ensure_drive_sync_process() -> int | None:
    if not DRIVE_MYDRIVE.is_dir() or not DRIVE_SYNC_SCRIPT.is_file():
        return None
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    script_mtime = int(DRIVE_SYNC_SCRIPT.stat().st_mtime)
    if DRIVE_SYNC_PID_FILE.exists():
        try:
            parts = DRIVE_SYNC_PID_FILE.read_text(encoding="utf-8").split()
            if parts:
                existing_pid = int(parts[0])
                recorded_mtime = int(parts[1]) if len(parts) > 1 else None
                recorded_run = parts[2] if len(parts) > 2 else None
                if _pid_alive(existing_pid):
                    if recorded_mtime == script_mtime and recorded_run == RUN_NAME:
                        return existing_pid
                    try:
                        os.kill(existing_pid, signal.SIGTERM)
                    except OSError:
                        pass
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and _pid_alive(existing_pid):
                        time.sleep(0.2)
        except ValueError:
            pass
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with open(DRIVE_SYNC_LOG_FILE, "a", encoding="utf-8") as fp:
        proc = subprocess.Popen(
            [
                "python3",
                str(DRIVE_SYNC_SCRIPT),
                "--src-dir",
                str(RUN_DIR),
                "--dst-dir",
                str(DRIVE_DST_DIR),
            ],
            cwd="/content",
            env=env,
            stdout=fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    DRIVE_SYNC_PID_FILE.write_text(f"{proc.pid} {script_mtime} {RUN_NAME}\n", encoding="utf-8")
    print(f"[colab-driver] Started in-VM Drive sync daemon PID {proc.pid}", flush=True)
    return proc.pid


def main() -> None:
    pid = _ensure_process()
    _ensure_drive_sync_process()
    offset = 0
    if OFFSET_FILE.exists():
        try:
            offset = int(OFFSET_FILE.read_text(encoding="utf-8").strip())
        except ValueError:
            offset = 0
    if LOG_FILE.exists():
        size = LOG_FILE.stat().st_size
        if offset <= 0 or offset > size:
            offset = max(0, size - 4096)

    lease_start = time.monotonic()
    last_emit = time.monotonic()
    while not STOP_FILE.exists():
        if LEASE_SEC > 0 and (time.monotonic() - lease_start) >= LEASE_SEC:
            print(
                f"[colab-driver] Completed {int(LEASE_SEC)}s WebSocket lease; "
                f"rotating connection with fresh proxy token (PID {pid} continues uninterrupted).",
                flush=True,
            )
            return

        emitted = False
        if LOG_FILE.exists():
            with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as fp:
                fp.seek(offset)
                chunk = fp.read()
                if chunk:
                    print(chunk, end="", flush=True)
                    offset = fp.tell()
                    OFFSET_FILE.write_text(f"{offset}\n", encoding="utf-8")
                    emitted = True
                    last_emit = time.monotonic()

        now = time.monotonic()
        if not emitted and (now - last_emit) >= 25.0:
            if PAUSE_FILE.exists() and pid > 0 and _pid_alive(pid):
                print(f"[colab-driver] Stopping moji-colab PID {pid} due to {PAUSE_FILE}...", flush=True)
                _stop_pid(pid)
                PID_FILE.unlink(missing_ok=True)
                pid = -1
            _ensure_drive_sync_process()
            iso = datetime.now(timezone.utc).isoformat()
            train_state = (
                "paused"
                if pid == -1
                else ("completed" if pid == 0 else (f"{pid}(alive)" if _pid_alive(pid) else f"{pid}(exited)"))
            )
            print(f"[colab-driver {iso}] train={train_state} gpu=[{_gpu_summary()}]", flush=True)
            last_emit = now

        time.sleep(2.0)

    print(f"[colab-driver] Detected {STOP_FILE}; exiting kernel driver.", flush=True)


if __name__ == "__main__":
    main()
