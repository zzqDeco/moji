#!/usr/bin/env python3
"""Incremental Colab -> Local -> Google Drive checkpoint/log archiver (one-shot or daemon)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
IMMUTABLE_RE = re.compile(r"^(ckpt|actor)_\d+\.(msgpack|json)$")
TOP_LEVEL_FILES = {
    "run_status.json",
    "heartbeat.json",
    "train.log",
    "final_eval.json",
    "replay.html",
}
SUBDIRS = ("stage1", "stage2")
TOKEN_REFRESH_MARGIN = timedelta(minutes=20)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run_gdrive(args: list[str], *, expect_json: bool = True) -> Any:
    cmd = ["gdrive", *args]
    if expect_json and "--json" not in cmd:
        cmd.append("--json")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Command {' '.join(cmd)} failed (rc={proc.returncode}): {msg}")
    out = proc.stdout.strip()
    if not expect_json:
        return out
    return json.loads(out) if out else {}


def _extract_id(obj: Any) -> str:
    if isinstance(obj, dict):
        for key in ("id", "file_id", "fileId"):
            if key in obj and obj[key]:
                return str(obj[key])
    if isinstance(obj, list) and obj:
        return _extract_id(obj[0])
    raise ValueError(f"Could not extract Drive ID from response: {obj!r}")


def _ensure_drive_folder(name: str, parent_id: str | None) -> str:
    search_args = ["readonly", "search", "--name-exact", name, "--type", "folder"]
    if parent_id:
        search_args.extend(["--parent-id", parent_id])
    else:
        search_args.extend(["--parent-id", "root"])
    found = _run_gdrive(search_args, expect_json=True)
    if isinstance(found, list) and found:
        return _extract_id(found[0])

    mkdir_args = ["mutate", "mkdir", name]
    if parent_id:
        mkdir_args.extend(["--parent", parent_id])
    _run_gdrive(mkdir_args, expect_json=False)
    found_after = _run_gdrive(search_args, expect_json=True)
    return _extract_id(found_after)


def _find_drive_file(name: str, parent_id: str) -> str | None:
    found = _run_gdrive(
        ["readonly", "search", "--name-exact", name, "--parent-id", parent_id],
        expect_json=True,
    )
    if isinstance(found, list) and found:
        return _extract_id(found[0])
    return None


def _get_fresh_colab_session(session_name: str, cached: Any = None) -> Any:
    from colab_cli.common import state
    from colab_cli.state import SessionState

    base = cached if cached is not None else state.get_session(session_name)
    now = datetime.now(timezone.utc)
    if base.token_expires_at is not None and (base.token_expires_at - now) >= TOKEN_REFRESH_MARGIN:
        return base

    for assignment in state.client.list_assignments():
        if assignment.endpoint == base.endpoint:
            info = assignment.runtime_proxy_info
            return SessionState(
                name=base.name,
                token=info.token,
                url=info.url,
                endpoint=base.endpoint,
                token_expires_at=info.expires_at(),
                variant=base.variant,
                accelerator=base.accelerator,
                machine_shape=base.machine_shape,
            )
    raise RuntimeError(f"Colab assignment {base.endpoint} for session {session_name!r} no longer active")


def pull_from_colab(
    session_name: str,
    remote_dir: str,
    local_dir: Path,
    cached_session: Any = None,
) -> tuple[Any, int, int]:
    """Pull all new checkpoints and updated logs from Colab VM into `local_dir` atomically."""
    try:
        from colab_cli.contents import ContentsClient
    except ImportError:  # pragma: no cover - newer google-colab-cli layout
        from colab_cli.commands.automation import ContentsClient

    sess = _get_fresh_colab_session(session_name, cached=cached_session)
    contents = ContentsClient(sess)
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0

    def _download_atomic(remote_path: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(f".{local_path.name}.gdrive_sync.tmp")
        contents.download(remote_path, str(tmp))
        os.replace(tmp, local_path)

    # Top-level logs & metadata.
    try:
        top_listing = contents.list_dir(remote_dir)
        for item in top_listing.get("content", []):
            name = item.get("name", "")
            if item.get("type") != "file" or name not in TOP_LEVEL_FILES:
                continue
            _download_atomic(f"{remote_dir}/{name}", local_dir / name)
            downloaded += 1
    except FileNotFoundError:
        pass

    # Stage checkpoints (`ckpt_*.msgpack`, `actor_*.msgpack`, `opt_latest.msgpack`, and `.json`).
    for sub in SUBDIRS:
        remote_sub = f"{remote_dir}/{sub}"
        try:
            sub_listing = contents.list_dir(remote_sub)
        except FileNotFoundError:
            continue
        for item in sub_listing.get("content", []):
            name = item.get("name", "")
            if item.get("type") != "file" or name.startswith("."):
                continue
            if not (name.endswith(".msgpack") or name.endswith(".json")):
                continue
            local_path = local_dir / sub / name
            remote_size = item.get("size")
            if (
                IMMUTABLE_RE.match(name)
                and local_path.exists()
                and isinstance(remote_size, int)
                and remote_size > 0
                and local_path.stat().st_size == remote_size
            ):
                skipped += 1
                continue
            _download_atomic(f"{remote_sub}/{name}", local_path)
            downloaded += 1

    return sess, downloaded, skipped


def push_to_gdrive(
    local_dir: Path,
    drive_root: str,
    run_name: str,
) -> tuple[int, int, str]:
    """Incrementally mirror `local_dir` to `My Drive/<drive_root>/runs/<run_name>`."""
    manifest_path = local_dir / ".gdrive_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"folders": {}, "files": {}}

    folders: dict[str, str] = manifest.setdefault("folders", {})
    files_map: dict[str, dict[str, Any]] = manifest.setdefault("files", {})

    if "root" not in folders:
        folders["root"] = _ensure_drive_folder(drive_root, None)
    if "runs" not in folders:
        folders["runs"] = _ensure_drive_folder("runs", folders["root"])
    if "run" not in folders:
        folders["run"] = _ensure_drive_folder(run_name, folders["runs"])
    if "folder_url" not in manifest:
        manifest["folder_url"] = _run_gdrive(["readonly", "url", folders["run"]], expect_json=False)
    _write_json_atomic(manifest_path, manifest)

    uploaded = 0
    updated = 0

    def _sync_file(local_path: Path, rel_key: str, parent_id: str) -> None:
        nonlocal uploaded, updated
        size = local_path.stat().st_size
        if size <= 0:
            return
        digest = _sha256_file(local_path)
        prev = files_map.get(rel_key)
        if prev and prev.get("sha256") == digest and prev.get("size") == size:
            return

        file_id = prev.get("id") if prev else _find_drive_file(local_path.name, parent_id)
        if file_id:
            _run_gdrive(["mutate", "update", file_id, str(local_path)], expect_json=False)
            updated += 1
        else:
            _run_gdrive(["mutate", "upload", str(local_path), "--parent", parent_id], expect_json=False)
            file_id = _find_drive_file(local_path.name, parent_id)
            if not file_id:
                raise RuntimeError(f"Uploaded {local_path.name} but could not resolve its Drive file ID")
            uploaded += 1

        files_map[rel_key] = {
            "id": file_id,
            "sha256": digest,
            "size": size,
            "synced_at": _utc_now(),
        }
        _write_json_atomic(manifest_path, manifest)

    # Top-level files
    for name in sorted(TOP_LEVEL_FILES):
        p = local_dir / name
        if p.is_file():
            _sync_file(p, name, folders["run"])

    # Stage subdirectories
    for sub in SUBDIRS:
        sub_dir = local_dir / sub
        if not sub_dir.is_dir():
            continue
        candidates = sorted(
            p
            for p in sub_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and (p.name.endswith(".msgpack") or p.name.endswith(".json"))
        )
        if not candidates:
            continue
        if sub not in folders:
            folders[sub] = _ensure_drive_folder(sub, folders["run"])
            _write_json_atomic(manifest_path, manifest)
        for p in candidates:
            _sync_file(p, f"{sub}/{p.name}", folders[sub])

    return uploaded, updated, str(manifest.get("folder_url", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Colab training checkpoints/logs to local workspace and Google Drive.")
    parser.add_argument("--session", default=os.environ.get("COLAB_SESSION", "g4"))
    parser.add_argument("--remote-dir", default=os.environ.get("MOJI_REMOTE_DIR", "/content/runs/g4_oracle_v1"))
    parser.add_argument(
        "--local-dir",
        default=os.environ.get("MOJI_LOCAL_DIR", str(REPO_ROOT / "runs" / "g4_oracle_v1")),
    )
    parser.add_argument("--drive-root", default=os.environ.get("MOJI_DRIVE_ROOT", "moji"))
    parser.add_argument("--run-name", default=None, help="Drive subfolder under runs/ (defaults to local-dir basename).")
    parser.add_argument("--no-colab", action="store_true", help="Skip Colab pull and only sync local-dir -> Drive.")
    parser.add_argument("--once", action="store_true", help="Run a single sync cycle and exit.")
    parser.add_argument("--daemon", action="store_true", help="Run continuously every --interval seconds.")
    parser.add_argument("--interval", type=float, default=180.0, help="Sync interval in seconds in --daemon mode.")
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    run_name = args.run_name or local_dir.name
    stop_file = local_dir / "STOP_KEEP_ALIVE"
    run_once = args.once or not args.daemon
    cached_session = None

    while True:
        try:
            dl, sk = 0, 0
            if not args.no_colab:
                cached_session, dl, sk = pull_from_colab(
                    args.session,
                    args.remote_dir,
                    local_dir,
                    cached_session=cached_session,
                )
            up, upd, folder_url = push_to_gdrive(local_dir, args.drive_root, run_name)
            print(
                f"[gdrive-sync {_utc_now()}] colab_pull(new={dl}, cached={sk}) "
                f"gdrive_push(uploaded={up}, updated={upd}) url={folder_url}",
                flush=True,
            )
        except Exception as exc:
            print(f"[gdrive-sync {_utc_now()}] error={exc!r}", flush=True)
            if run_once:
                sys.exit(1)

        if run_once or stop_file.exists():
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
