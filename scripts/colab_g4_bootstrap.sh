#!/usr/bin/env bash
set -euo pipefail

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export MOJI_XLA_CACHE_DIR="${MOJI_XLA_CACHE_DIR:-/tmp/moji_xla_cache}"
SAVE_DIR="${SAVE_DIR:-/content/drive/MyDrive/moji/runs/g4_oracle_v1}"

echo "=== GPU Info ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,driver_version --format=csv,noheader || true

echo "=== Checking pre-installed JAX GPU backend ==="
HAS_GPU=$(python3 - <<'PY'
try:
    import jax
    print("yes" if jax.default_backend() in ("gpu", "tpu") else "no")
except Exception:
    print("no")
PY
)

if [[ "${HAS_GPU}" != "yes" ]]; then
  echo "JAX GPU backend not detected; installing jax[cuda12]..."
  pip install -q "jax[cuda12]>=0.4.28"
else
  echo "Preserving Colab's pre-installed Blackwell-compatible JAX GPU build."
fi

python3 -c "import jax; print('JAX:', jax.__version__, 'backend:', jax.default_backend(), 'devices:', jax.devices())"

echo "=== Installing moji dependencies (without overwriting CUDA JAX) ==="
pip install -q "mahjax==0.4.1" "flax>=0.10.0" "optax>=0.2.2" "omegaconf>=2.3.0" "pydantic>=2.6.0"
pip install -q --no-deps -e .

echo "=== Launching moji-colab (preset=colab_g4, keep-alive enabled) ==="
exec moji-colab \
  --preset colab_g4 \
  --save-dir "${SAVE_DIR}" \
  --stage1-updates "${STAGE1_UPDATES:-400}" \
  --stage2-updates "${STAGE2_UPDATES:-3000}" \
  --final-eval-seeds "${FINAL_EVAL_SEEDS:-500}" \
  --keep-alive \
  "$@"
