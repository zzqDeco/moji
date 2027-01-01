#!/usr/bin/env python3
"""Multi-layer Colab keep-alive supervisor: TFE HTTP pings, proxy refresh, rotating WebSockets, and auto-sync."""

from __future__ import annotations

import os
import re
import selectors
import signal
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin

from colab_cli.common import state
from colab_cli.state import SessionState

try:
    from colab_cli.contents import ContentsClient
except ImportError:  # pragma: no cover - newer google-colab-cli layout
    from colab_cli.commands.automation import ContentsClient

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSION_NAME = os.environ.get("COLAB_SESSION", "g4")
RUN_NAME = os.environ.get("MOJI_RUN_NAME", "g4_transformer_v1")
PRESET = os.environ.get("MOJI_PRESET", "colab_g4_transformer")
REMOTE_DIR = os.environ.get("MOJI_REMOTE_DIR", f"/content/runs/{RUN_NAME}")
LOCAL_DIR = Path(os.environ.get("MOJI_LOCAL_DIR", str(REPO_ROOT / "runs" / RUN_NAME)))
DRIVER_SCRIPT = Path(os.environ.get("MOJI_DRIVER_SCRIPT", str(REPO_ROOT / "scripts" / "colab_kernel_driver.py")))
ENABLE_LOCAL_SYNC = os.environ.get("MOJI_LOCAL_SYNC", "0").strip().lower() in ("1", "true", "yes")
ROOT_STOP_FILE = Path(os.environ.get("MOJI_STOP_FILE", str(REPO_ROOT / "STOP_KEEP_ALIVE")))
STOP_FILE = LOCAL_DIR / "STOP_KEEP_ALIVE"


def _should_stop() -> bool:
    return ROOT_STOP_FILE.exists() or STOP_FILE.exists()

HTTP_PING_INTERVAL_SEC = float(os.environ.get("MOJI_HTTP_PING_INTERVAL", "45"))
TOKEN_REFRESH_MARGIN = timedelta(minutes=20)
SYNC_EVERY_TICKS = 6
WS_LEASE_SEC = int(os.environ.get("MOJI_DRIVER_LEASE_SEC", "1500"))
WS_IDLE_WATCHDOG_SEC = float(os.environ.get("MOJI_WS_IDLE_WATCHDOG_SEC", "150"))
PASSIVE_KEEPALIVE = os.environ.get("MOJI_PASSIVE_KEEPALIVE", "0").strip().lower() in ("1", "true", "yes")
PASSIVE_WS_INTERVAL_SEC = float(os.environ.get("MOJI_PASSIVE_WS_INTERVAL", "180"))

IMMUTABLE_RE = re.compile(r"^(ckpt|actor)_\d+\.(msgpack|json)$")
TOP_LEVEL_FILES = {
    "run_status.json",
    "heartbeat.json",
    "final_eval.json",
    "replay.html",
    "train.log",
    "drive_sync.log",
}
SUBDIRS = ("stage1", "stage2")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _download_atomic(contents: ContentsClient, remote_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_name(f".{local_path.name}.keepalive_sync.tmp")
    contents.download(remote_path, str(tmp))
    os.replace(tmp, local_path)


def _sync_artifacts(mem_session: SessionState) -> None:
    contents = ContentsClient(mem_session)
    downloaded = 0
    skipped = 0
    try:
        top_listing = contents.list_dir(REMOTE_DIR)
        for item in top_listing.get("content", []):
            name = item.get("name", "")
            if item.get("type") != "file" or name not in TOP_LEVEL_FILES:
                continue
            try:
                _download_atomic(contents, f"{REMOTE_DIR}/{name}", LOCAL_DIR / name)
                downloaded += 1
            except Exception:
                continue
    except Exception:
        pass

    for sub in SUBDIRS:
        remote_sub = f"{REMOTE_DIR}/{sub}"
        try:
            sub_listing = contents.list_dir(remote_sub)
        except Exception:
            continue
        for item in sub_listing.get("content", []):
            name = item.get("name", "")
            if item.get("type") != "file" or name.startswith("."):
                continue
            if not (name.endswith(".msgpack") or name.endswith(".json")):
                continue
            local_path = LOCAL_DIR / sub / name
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
            try:
                _download_atomic(contents, f"{remote_sub}/{name}", local_path)
                downloaded += 1
            except Exception:
                continue
    print(
        f"[keepalive-sync {_utc_now()}] Synced local mirror {LOCAL_DIR} (new={downloaded}, cached={skipped})",
        flush=True,
    )


def _refresh_in_memory(
    endpoint: str,
    proxy_url: str,
    proxy_token: str,
    token_expires_at: datetime | None,
) -> tuple[str, str, datetime | None]:
    now = datetime.now(timezone.utc)
    needs_refresh = token_expires_at is None or (token_expires_at - now) < TOKEN_REFRESH_MARGIN
    if not needs_refresh:
        return proxy_url, proxy_token, token_expires_at

    assignments = state.client.list_assignments()
    for a in assignments:
        if a.endpoint == endpoint:
            info = a.runtime_proxy_info
            return info.url, info.token, info.expires_at()
    raise RuntimeError(f"Assignment {endpoint} no longer present in list_assignments()")


def http_keepalive_loop(stop_event: threading.Event) -> None:
    """Continuously ping Colab Tunnel Frontend and runtime proxy APIs using fresh in-memory tokens."""
    initial = state.get_session(SESSION_NAME)
    endpoint = initial.endpoint
    proxy_url = initial.url
    proxy_token = initial.token
    token_expires_at = initial.token_expires_at
    colab_domain = state.client.colab_domain
    tick = 0

    while not stop_event.is_set() and not _should_stop():
        tick += 1
        try:
            proxy_url, proxy_token, token_expires_at = _refresh_in_memory(
                endpoint, proxy_url, proxy_token, token_expires_at
            )
            tfe_url = urljoin(colab_domain, f"/tun/m/{endpoint}/keep-alive/")
            r_tfe = state.client.session.request(
                "GET",
                tfe_url,
                headers={
                    "X-Colab-Tunnel": "Google",
                    "X-Colab-Client-Agent": "colab-cli",
                    "Accept": "application/json",
                },
                params={"authuser": "0"},
                timeout=15,
            )

            proxy_headers = {
                "X-Colab-Runtime-Proxy-Token": proxy_token,
                "X-Colab-Client-Agent": "colab-cli",
            }
            r_kernels = state.client.session.request(
                "GET",
                urljoin(proxy_url.rstrip("/") + "/", "api/kernels"),
                headers=proxy_headers,
                timeout=15,
            )
            r_sessions = state.client.session.request(
                "GET",
                urljoin(proxy_url.rstrip("/") + "/", "api/sessions"),
                headers=proxy_headers,
                timeout=15,
            )

            ttl_min = (
                (token_expires_at - datetime.now(timezone.utc)).total_seconds() / 60.0
                if token_expires_at is not None
                else -1.0
            )
            print(
                f"[keepalive-http {_utc_now()}] tfe={r_tfe.status_code} "
                f"kernels={r_kernels.status_code} sessions={r_sessions.status_code} "
                f"token_ttl={ttl_min:.1f}m",
                flush=True,
            )

            if ENABLE_LOCAL_SYNC and tick % SYNC_EVERY_TICKS == 0:
                mem_session = SessionState(
                    name=SESSION_NAME,
                    token=proxy_token,
                    url=proxy_url,
                    endpoint=endpoint,
                    token_expires_at=token_expires_at,
                    variant=initial.variant,
                    accelerator=initial.accelerator,
                    machine_shape=initial.machine_shape,
                )
                _sync_artifacts(mem_session)
        except Exception as exc:
            print(f"[keepalive-http {_utc_now()}] error={exc!r}", flush=True)

        stop_event.wait(HTTP_PING_INTERVAL_SEC)


def _clear_busy_kernel_before_lease() -> None:
    """Interrupt any orphaned log-tail cell if the remote kernel is still busy before a new lease."""
    try:
        sess = state.get_session(SESSION_NAME)
        if not sess.kernel_id:
            return
        headers = {
            "X-Colab-Runtime-Proxy-Token": sess.token,
            "X-Colab-Client-Agent": "colab-cli",
        }
        k_url = urljoin(sess.url.rstrip("/") + "/", f"api/kernels/{sess.kernel_id}")
        r = state.client.session.get(k_url, headers=headers, timeout=10)
        if r.status_code == 200 and r.json().get("execution_state") == "busy":
            ir = state.client.session.post(f"{k_url}/interrupt", headers=headers, timeout=10)
            print(
                f"[keepalive-ws {_utc_now()}] Cleared orphaned busy kernel cell "
                f"(interrupt={ir.status_code}); waiting 1s...",
                flush=True,
            )
            time.sleep(1.0)
    except Exception as exc:
        print(f"[keepalive-ws {_utc_now()}] Pre-lease kernel check note: {exc!r}", flush=True)


def websocket_supervisor_loop() -> None:
    """Keep rotating 25-minute colab exec WebSocket leases alive with refreshed proxy tokens."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    while not _should_stop():
        # Refresh sessions.json on disk cleanly before opening a new WebSocket lease.
        status_proc = subprocess.run(
            ["colab", "status", "-s", SESSION_NAME],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if status_proc.stdout.strip():
            print(status_proc.stdout.strip(), flush=True)
        if status_proc.stderr.strip():
            print(status_proc.stderr.strip(), flush=True)
        if status_proc.returncode != 0:
            print(
                f"[keepalive-ws {_utc_now()}] colab status failed (rc={status_proc.returncode}); "
                "retrying token refresh in 10s before opening WebSocket...",
                flush=True,
            )
            time.sleep(10.0)
            continue

        _clear_busy_kernel_before_lease()

        cmd = [
            "colab",
            "exec",
            "-s",
            SESSION_NAME,
            "--timeout",
            "120",
            "--env",
            f"MOJI_DRIVER_LEASE_SEC={WS_LEASE_SEC}",
            "--env",
            f"MOJI_RUN_NAME={RUN_NAME}",
            "--env",
            f"MOJI_PRESET={PRESET}",
            "-f",
            str(DRIVER_SCRIPT),
        ]
        print(f"[keepalive-ws {_utc_now()}] Opening {WS_LEASE_SEC}s WebSocket lease...", flush=True)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert proc.stdout is not None
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        lease_started = time.monotonic()
        last_output = lease_started
        error_seen_at: float | None = None
        try:
            while True:
                if _should_stop():
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    break
                events = sel.select(timeout=5.0)
                now = time.monotonic()
                if events:
                    line = proc.stdout.readline()
                    if line == "":
                        break
                    print(line, end="", flush=True)
                    last_output = now
                    if (
                        error_seen_at is None
                        and (
                            "RuntimeError: Connection was lost." in line
                            or "Traceback (most recent call last)" in line
                        )
                    ):
                        error_seen_at = now
                if proc.poll() is not None:
                    rest = proc.stdout.read()
                    if rest:
                        print(rest, end="", flush=True)
                    break
                if error_seen_at is not None and (now - error_seen_at) >= 5.0:
                    print(
                        f"[keepalive-ws {_utc_now()}] Watchdog killing hung colab exec pid={proc.pid} "
                        "after connection error...",
                        flush=True,
                    )
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
                if (now - last_output) >= WS_IDLE_WATCHDOG_SEC:
                    print(
                        f"[keepalive-ws {_utc_now()}] Watchdog killing idle colab exec pid={proc.pid} "
                        f"(no output for {now - last_output:.0f}s)...",
                        flush=True,
                    )
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
                if (now - lease_started) >= (WS_LEASE_SEC + 180.0):
                    print(
                        f"[keepalive-ws {_utc_now()}] Watchdog killing overdue colab exec pid={proc.pid} "
                        f"(elapsed {now - lease_started:.0f}s)...",
                        flush=True,
                    )
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
        finally:
            sel.close()
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = proc.wait()
        if _should_stop():
            break
        print(
            f"[keepalive-ws {_utc_now()}] Lease ended (rc={rc}); reconnecting with fresh token in 3s...",
            flush=True,
        )
        time.sleep(3.0)


def passive_websocket_keepalive_loop(stop_event: threading.Event) -> None:
    """Non-intrusive keep-alive while the user is using the VM: never interrupts busy kernels or uses GPU."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    while not stop_event.is_set() and not _should_stop():
        try:
            status_proc = subprocess.run(
                ["colab", "status", "-s", SESSION_NAME],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if status_proc.returncode != 0:
                print(
                    f"[keepalive-passive {_utc_now()}] colab status failed (rc={status_proc.returncode}); "
                    "retrying on next tick...",
                    flush=True,
                )
            else:
                sess = state.get_session(SESSION_NAME)
                exec_state = "unknown"
                if sess.kernel_id:
                    headers = {
                        "X-Colab-Runtime-Proxy-Token": sess.token,
                        "X-Colab-Client-Agent": "colab-cli",
                    }
                    k_url = urljoin(sess.url.rstrip("/") + "/", f"api/kernels/{sess.kernel_id}")
                    r = state.client.session.get(k_url, headers=headers, timeout=10)
                    if r.status_code == 200:
                        exec_state = str(r.json().get("execution_state", "unknown"))
                if exec_state != "idle":
                    print(
                        f"[keepalive-passive {_utc_now()}] Kernel state={exec_state} (user active); "
                        "skipping WS pulse without interrupting.",
                        flush=True,
                    )
                else:
                    pulse = subprocess.run(
                        ["colab", "exec", "-s", SESSION_NAME, "--timeout", "30"],
                        input="import time; print(f'[keepalive-passive-ws] ok ts={int(time.time())}')\n",
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=40,
                        check=False,
                    )
                    out = (pulse.stdout or "").strip() or (pulse.stderr or "").strip()
                    print(
                        f"[keepalive-passive {_utc_now()}] rc={pulse.returncode} {out}",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[keepalive-passive {_utc_now()}] error={exc!r}", flush=True)
        stop_event.wait(PASSIVE_WS_INTERVAL_SEC)


def main() -> None:
    if ENABLE_LOCAL_SYNC:
        LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    stop_event = threading.Event()
    http_thread = threading.Thread(target=http_keepalive_loop, args=(stop_event,), daemon=True)
    http_thread.start()
    try:
        if PASSIVE_KEEPALIVE:
            print(
                f"[keepalive {_utc_now()}] Running in PASSIVE mode "
                f"(HTTP={HTTP_PING_INTERVAL_SEC:.0f}s, idle-only WS={PASSIVE_WS_INTERVAL_SEC:.0f}s; "
                "never interrupts busy kernels or allocates GPU VRAM).",
                flush=True,
            )
            passive_websocket_keepalive_loop(stop_event)
        else:
            websocket_supervisor_loop()
    except KeyboardInterrupt:
        print(f"\n[keepalive {_utc_now()}] Interrupted by user; shutting down supervisor.", flush=True)
    finally:
        stop_event.set()
        http_thread.join(timeout=5)


if __name__ == "__main__":
    main()
