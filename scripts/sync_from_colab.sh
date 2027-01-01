#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${COLAB_SESSION:-g4}"
REMOTE_DIR="${REMOTE_DIR:-/content/runs/g4_oracle_v1}"
LOCAL_DIR="${LOCAL_DIR:-${REPO_ROOT}/runs/g4_oracle_v1}"

mkdir -p "${LOCAL_DIR}/stage1" "${LOCAL_DIR}/stage2"

sync_one() {
  local rel="$1"
  colab download -s "${SESSION}" "${REMOTE_DIR}/${rel}" "${LOCAL_DIR}/${rel}" 2>/dev/null \
    && echo "Downloaded ${rel}" \
    || echo "Skipped ${rel} (not yet created)"
}

sync_one "run_status.json"
sync_one "heartbeat.json"
sync_one "final_eval.json"
sync_one "replay.html"
sync_one "train.log"
sync_one "stage1/actor_latest.msgpack"
sync_one "stage1/actor_latest.json"
sync_one "stage2/actor_latest.msgpack"
sync_one "stage2/actor_latest.json"

echo "Local sync complete: ${LOCAL_DIR}"
