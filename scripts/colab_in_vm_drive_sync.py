#!/usr/bin/env python3
"""Pure-stdlib in-VM daemon that mirrors Colab local NVMe runs directly to /content/drive/MyDrive."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import threading
from datetime import datetime, timezone
from pathlib import Path

_STOP_EVENT = threading.Event()


def _handle_stop(signum: int, frame: object) -> None:
    del signum, frame
    _STOP_EVENT.set()

IMMUTABLE_RE = re.compile(r"^(ckpt|actor)_\d+\.(msgpack|json)$")
TOP_LEVEL_FILES = (
    "run_status.json",
    "heartbeat.json",
    "train.log",
    "final_eval.json",
    "replay.html",
)
SUBDIRS = ("stage1", "stage2")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.invm_sync.tmp")
    with open(src, "rb") as fsrc, open(tmp, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=4 * 1024 * 1024)
        fdst.flush()
        os.fsync(fdst.fileno())
    os.replace(tmp, dst)


def sync_once(src_dir: Path, dst_dir: Path, seen_mutable: dict[str, tuple[int, int]]) -> tuple[int, int]:
    """Copy new/updated checkpoints & logs from `src_dir` directly into mounted `dst_dir`."""
    copied = 0
    skipped = 0

    for name in TOP_LEVEL_FILES:
        src = src_dir / name
        if not src.is_file():
            continue
        st = src.stat()
        sig = (st.st_mtime_ns, st.st_size)
        if seen_mutable.get(name) == sig and (dst_dir / name).is_file():
            skipped += 1
            continue
        _copy_atomic(src, dst_dir / name)
        seen_mutable[name] = sig
        copied += 1

    for sub in SUBDIRS:
        src_sub = src_dir / sub
        if not src_sub.is_dir():
            continue
        dst_sub = dst_dir / sub
        # Copy ckpt_latest.* last so opt_latest/env_latest/actor_latest are already fsynced on Drive.
        for src in sorted(src_sub.iterdir(), key=lambda p: (p.name.startswith("ckpt_latest."), p.name)):
            name = src.name
            if not src.is_file() or name.startswith("."):
                continue
            if not (name.endswith(".msgpack") or name.endswith(".json")):
                continue
            dst = dst_sub / name
            st = src.stat()
            if st.st_size <= 0:
                continue
            if IMMUTABLE_RE.match(name) and dst.is_file() and dst.stat().st_size == st.st_size:
                skipped += 1
                continue
            rel = f"{sub}/{name}"
            sig = (st.st_mtime_ns, st.st_size)
            if not IMMUTABLE_RE.match(name) and seen_mutable.get(rel) == sig and dst.is_file():
                skipped += 1
                continue
            _copy_atomic(src, dst)
            seen_mutable[rel] = sig
            copied += 1

    return copied, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirror Colab local run dir directly to /content/drive/MyDrive.")
    parser.add_argument("--src-dir", default="/content/runs/g4_oracle_v1")
    parser.add_argument("--dst-dir", default="/content/drive/MyDrive/moji/runs/g4_oracle_v1")
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    drive_root = Path("/content/drive/MyDrive")
    stop_file = src_dir / "STOP_KEEP_ALIVE"
    seen_mutable: dict[str, tuple[int, int]] = {}

    while not _STOP_EVENT.is_set():
        if not drive_root.is_dir():
            print(f"[in-vm-drive-sync {_utc_now()}] /content/drive/MyDrive not mounted yet; waiting...", flush=True)
            if args.once:
                raise SystemExit(1)
        else:
            try:
                copied, skipped = sync_once(src_dir, dst_dir, seen_mutable)
                if copied > 0 or args.once:
                    print(
                        f"[in-vm-drive-sync {_utc_now()}] copied={copied} skipped={skipped} dst={dst_dir}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[in-vm-drive-sync {_utc_now()}] error={exc!r}", flush=True)
                if args.once:
                    raise

        if args.once or _STOP_EVENT.is_set() or stop_file.exists():
            break
        _STOP_EVENT.wait(args.interval)


if __name__ == "__main__":
    main()
