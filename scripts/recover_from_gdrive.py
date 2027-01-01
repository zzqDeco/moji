#!/usr/bin/env python3
"""One-command recovery from Google Drive -> Local workspace (and optionally -> fresh Colab VM)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
NUM_ACTOR_RE = re.compile(r"^actor_(\d+)\.msgpack$")
NUM_CKPT_RE = re.compile(r"^ckpt_(\d+)\.msgpack$")


def _run_gdrive(args: list[str], *, expect_json: bool = True) -> Any:
    cmd = ["gdrive", *args]
    if expect_json and "--json" not in cmd:
        cmd.append("--json")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command {' '.join(cmd)} failed: {(proc.stderr or proc.stdout).strip()}")
    out = proc.stdout.strip()
    return json.loads(out) if (expect_json and out) else out


def _find_folder(name: str, parent_id: str) -> str | None:
    found = _run_gdrive(
        ["readonly", "search", "--name-exact", name, "--parent-id", parent_id, "--type", "folder"],
        expect_json=True,
    )
    if isinstance(found, list) and found:
        return str(found[0]["id"])
    return None


def _download_folder(folder_id: str, target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    items = _run_gdrive(["readonly", "ls", folder_id, "--max", "500"], expect_json=True)
    downloaded = 0
    for item in items:
        name = item.get("name", "")
        mime = item.get("mimeType", "")
        item_id = item.get("id", "")
        if not name or not item_id:
            continue
        if mime == "application/vnd.google-apps.folder":
            downloaded += _download_folder(item_id, target_dir / name)
            continue
        dest = target_dir / name
        remote_size = int(item["size"]) if item.get("size") else None
        if dest.exists() and remote_size is not None and dest.stat().st_size == remote_size:
            continue
        tmp = dest.with_name(f".{dest.name}.recover.tmp")
        _run_gdrive(["readonly", "download", item_id, "--out", str(tmp)], expect_json=False)
        os.replace(tmp, dest)
        downloaded += 1
        print(f"[recover] Downloaded {dest}", flush=True)
    return downloaded


def _upload_resume_set_to_colab(local_dir: Path, session_name: str, remote_dir: str, pool_size: int) -> None:
    from colab_cli.common import state

    try:
        from colab_cli.contents import ContentsClient
    except ImportError:  # pragma: no cover - newer google-colab-cli layout
        from colab_cli.commands.automation import ContentsClient

    sess = state.get_session(session_name)
    contents = ContentsClient(sess)

    # Ensure remote stage2 directory exists via quick mkdir if needed (ContentsClient uploads files directly).
    stage2_local = local_dir / "stage2"
    if not stage2_local.is_dir():
        raise FileNotFoundError(f"No stage2 directory found in {local_dir}")

    # Pick latest numbered ckpt, optional opt_latest, actor_latest, and up to `pool_size` latest numbered actors.
    ckpts: list[tuple[int, Path]] = []
    actors: list[tuple[int, Path]] = []
    for p in stage2_local.iterdir():
        m_c = NUM_CKPT_RE.match(p.name)
        if m_c:
            ckpts.append((int(m_c.group(1)), p))
        m_a = NUM_ACTOR_RE.match(p.name)
        if m_a:
            actors.append((int(m_a.group(1)), p))

    to_upload: list[Path] = []
    if ckpts:
        ckpts.sort(key=lambda x: x[0])
        latest_ckpt = ckpts[-1][1]
        to_upload.append(latest_ckpt)
        if latest_ckpt.with_suffix(".json").exists():
            to_upload.append(latest_ckpt.with_suffix(".json"))

    for fixed in (
        "ckpt_latest.msgpack",
        "ckpt_latest.json",
        "opt_latest.msgpack",
        "opt_latest.json",
        "actor_latest.msgpack",
        "actor_latest.json",
    ):
        fp = stage2_local / fixed
        if fp.exists():
            to_upload.append(fp)

    actors.sort(key=lambda x: x[0])
    for _, ap in actors[-pool_size:]:
        to_upload.append(ap)
        if ap.with_suffix(".json").exists():
            to_upload.append(ap.with_suffix(".json"))

    # Create remote directory via colab exec mkdir -p first.
    subprocess.run(
        ["colab", "exec", "-s", session_name],
        input=f"import os; os.makedirs({f'{remote_dir}/stage2'!r}, exist_ok=True)\n",
        text=True,
        check=True,
    )
    for local_file in to_upload:
        remote_path = f"{remote_dir}/stage2/{local_file.name}"
        contents.upload(str(local_file), remote_path)
        print(f"[recover] Uploaded -> {session_name}:{remote_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover moji training archive from Google Drive.")
    parser.add_argument("--run-name", default="g4_oracle_v1")
    parser.add_argument("--drive-root", default="moji")
    parser.add_argument("--local-dir", default=None, help="Local destination (default: runs/<run-name>).")
    parser.add_argument("--upload-to-colab", action="store_true", help="Upload latest resume bundle to a Colab session.")
    parser.add_argument("--session", default="g4")
    parser.add_argument("--remote-dir", default=None, help="Remote Colab run dir (default: /content/runs/<run-name>).")
    parser.add_argument("--pool-size", type=int, default=16)
    args = parser.parse_args()

    local_dir = Path(args.local_dir) if args.local_dir else REPO_ROOT / "runs" / args.run_name
    remote_dir = args.remote_dir or f"/content/runs/{args.run_name}"

    root_id = _find_folder(args.drive_root, "root")
    if not root_id:
        raise FileNotFoundError(f"Drive root folder {args.drive_root!r} not found")
    runs_id = _find_folder("runs", root_id)
    if not runs_id:
        raise FileNotFoundError(f"Drive folder '{args.drive_root}/runs' not found")
    run_id = _find_folder(args.run_name, runs_id)
    if not run_id:
        raise FileNotFoundError(f"Drive folder '{args.drive_root}/runs/{args.run_name}' not found")

    n_dl = _download_folder(run_id, local_dir)
    print(f"[recover] Local archive ready at {local_dir} ({n_dl} files downloaded from Google Drive)", flush=True)

    if args.upload_to_colab:
        _upload_resume_set_to_colab(local_dir, args.session, remote_dir, args.pool_size)
        print(
            f"[recover] Ready to resume on Colab session '{args.session}':\n"
            f"  moji-colab --preset colab_g4 --save-dir {remote_dir} "
            f"--stage1-updates 0 --stage2-updates 4000 --auto-resume --keep-alive",
            flush=True,
        )


if __name__ == "__main__":
    main()
