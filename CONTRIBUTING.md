# Contributing to moji

Thank you for contributing to **moji**! This repository maintains strict numerical, zero-leakage, and reproducibility standards for pure-RL Riichi Mahjong research.

## Branch Management

- **`main`** always holds tested, production-verified code with green GitHub Actions CI.
- All changes are developed on semantic feature branches and merged via Pull Request:
  - `feat/<topic>` — new architectures, algorithms, or tooling (e.g. `feat/seq-transformer-v2`)
  - `perf/<topic>` — mathematically lossless GPU/XLA throughput optimizations (e.g. `perf/blackwell-kernels`)
  - `fix/<topic>` — bug fixes
  - `chore/<topic>` — CI, documentation, packaging, or repo maintenance
- Experimental architectures remain on their feature branch (with an open PR against `main`) until verified by unit tests and real GPU training runs.

## Engineering Invariants

Before opening or merging a PR, verify every invariant that applies to your change:

1. **Zero Hidden-Information Leakage**: Public feature extractors (`extract_public_features`, `extract_compact_public_features`) and Actor forward passes must depend strictly on legal public observations and the acting player's own hand. Mutating opponents' concealed hands or another decision's private query token must produce zero change in policy logits.
2. **Exact 3-Way Equivalence for Sequence Models**: Any modification to `src/moji/transformer.py` or `src/moji/deltanet.py` must preserve numerical equivalence (`atol=1e-4` in `float32`) across:
   - Incremental KV-cached / recurrent rollout,
   - Parallel packed-chunk / chunkwise SGD prefill, and
   - Stateless single-observation inference (`moji-eval` / `moji-ui`).
3. **Checkpoint Compatibility**: Preserve existing Flax parameter trees for lossless optimizations, and add backward-compatible defaults in `TrainConfig` and `src/moji/checkpoint.py` so previously saved `.msgpack` checkpoints remain loadable.
4. **Portability**: Never hardcode machine-specific paths, credentials, tokens, or personal directories in tracked scripts. Derive defaults from `Path(__file__).resolve().parents[1]` and environment variables.

## Local Quality Gates

```bash
uv sync --extra dev
uv run ruff check src/ scripts/ tests/
bash -n scripts/colab_g4_bootstrap.sh scripts/sync_from_colab.sh
uv run pytest -v
```
