"""Persistent Colab kernel driver that runs moji-colab and keeps the G4 kernel BUSY forever."""

from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

RUN_DIR = Path("/content/runs/g4_oracle_v1")
PID_FILE = RUN_DIR / "moji.pid"
LOG_FILE = RUN_DIR / "train.log"
OFFSET_FILE = RUN_DIR / ".driver_log_offset"
STOP_FILE = RUN_DIR / "STOP_KEEP_ALIVE"
LEASE_SEC = float(os.environ.get("MOJI_DRIVER_LEASE_SEC", "1500"))

CMD = [
    "moji-colab",
    "--preset",
    "colab_g4",
    "--save-dir",
    str(RUN_DIR),
    "--stage1-updates",
    "400",
    "--stage2-updates",
    "3000",
    "--final-eval-seeds",
    "500",
    "--keep-alive",
    "log_interval=5",
]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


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
    if PID_FILE.exists():
        try:
            existing_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if _pid_alive(existing_pid):
                print(f"[colab-driver] Attached to existing moji-colab PID {existing_pid}", flush=True)
                return existing_pid
        except ValueError:
            pass

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    env.setdefault("MOJI_XLA_CACHE_DIR", "/tmp/moji_xla_cache")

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


def main() -> None:
    pid = _ensure_process()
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
            iso = datetime.now(timezone.utc).isoformat()
            alive = "alive" if _pid_alive(pid) else "exited"
            print(f"[colab-driver {iso}] pid={pid}({alive}) gpu=[{_gpu_summary()}]", flush=True)
            last_emit = now

        time.sleep(2.0)

    print(f"[colab-driver] Detected {STOP_FILE}; exiting kernel driver.", flush=True)


if __name__ == "__main__":
    main()
