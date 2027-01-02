# moji

[![CI](https://github.com/zzqDeco/moji/actions/workflows/ci.yml/badge.svg)](https://github.com/zzqDeco/moji/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![JAX](https://img.shields.io/badge/JAX-Flax%20%7C%20Optax-9cf.svg)](https://github.com/jax-ml/jax)

**A Pure Reinforcement Learning Framework for Four-Player Japanese Riichi Mahjong in JAX**

`moji` is an end-to-end self-play reinforcement learning framework for four-player Japanese Riichi Mahjong built on **JAX**, **[Mahjax](https://github.com/nissymori/mahjax) (`0.4.1`)**, **Flax**, and **Optax**. Trained strictly *tabula rasa* without human game logs or supervised pretraining, `moji` combines hardware-resident vectorized simulation, asymmetric privileged value estimation with provable zero hidden-information leakage, distributional HL-Gauss critics, historical opponent-pool self-play, and modern sequence architectures engineered for high throughput on NVIDIA Tensor Core GPUs.

---

## Architectural Overview

`moji` provides three interchangeable neural backbones under a unified `ModelBundle` interface (`arch=resnet | seq_transformer | hybrid_deltanet`) to enable controlled ablation studies across spatial, causal-attention, and linear-recurrent inductive biases.

### 1. Spatial 1D `TileConv` ResNet (`arch=resnet`)
- Processes `(34, 889)` tile-aligned public and private-hand feature tensors using intra-suit width-3 convolutions (`TileConv`, preserving suit boundaries across *manzu*, *pinzu*, and *souzu* while isolating honor tiles) with Squeeze-and-Excitation residual blocks.

### 2. Causal Sequence Transformer with Incremental KV Caching (`arch=seq_transformer`)
- Models a round (*kyoku*) as an ordered stream of public table events queried by private decision tokens using Pre-RMSNorm **Grouped-Query Attention (GQA)**, per-head QK-RMSNorm, SwiGLU feed-forward networks, and **2D `(Temporal Step, Mod-4 Cyclic Seat Wind)` Rotary Position Embeddings (RoPE)** constructed from exact fourth-roots-of-unity tables (`0`-ULP relative-wind rotation invariance).
- **Three Mathematically Equivalent Execution Modes (`atol = 1e-4` in `float32`)**:
  1. **Incremental KV-Cached Rollout**: Maintains one head-first `(B, num_kv_heads, 128, head_dim)` public event KV cache per table, performing fused $O(1)$ public-event appends and $O(1)$ private decision queries without writing private hand representations into shared table state.
  2. **2D-Masked Chunk Prefill (`seq_ppo.py`)**: Packs `seq_chunk_len`-step sub-trajectories into fixed-shape `[PublicEvents, DecisionQueries]` sequences (`S = 256` for `C = 64`) governed by a structured 2D causal public/private mask that handles mid-round prefixes, `PASS` transitions, and intra-chunk round resets with zero cross-query information leakage.
  3. **Stateless Single-Observation Inference**: Reconstructs the canonical objective-wind event sequence from a single Mahjax observation dictionary for standalone evaluation (`moji-eval`) and interactive play (`moji-ui`).
- **`SeqTransformer v2` (`colab_g4_transformer_v2`)**: Scales `CompactTileStem` to `5 blocks × 192 channels` with a normalized 544-dim per-tile skip pathway (`tile_skip=True`), introduces a **34-Tile 2D-RoPE Cross-Attention Readout** over top-layer public event KVs with a fused `(E + 1)` learnable **Attention Sink** (`tile_cross_attn=True`, guaranteeing exact zero context at `round_step == 0`), and pairs single-pass `num_micro=1` updates (`minibatch_size=4096`, `microbatch_size=4096`) with linear entropy annealing (`ent_schedule="linear"`) and linear recency-weighted opponent sampling (`pool_sampling="linear"`).
- **GPU Kernel Engineering**: Replaces multi-table discrete lookup embeddings with a single fused one-hot GEMM (`OneHotEmbed`) to eliminate backward `atomicAdd` scatter-add contention, utilizes native cuDNN 1D `TileConv`, fuses QKV and SwiGLU projections, and aligns attention reductions for XLA Triton Softmax fusion.

### 3. Chunkwise Gated DeltaNet + `TileConv` Hybrid (`arch=hybrid_deltanet`)
- Replaces quadratic attention over action histories with a fast-weight associative memory updated via the gated delta rule:

$$S_{t+1} = \alpha_t S_t \left(I - \beta_t \hat{k}_t \hat{k}_t^\top\right) + \beta_t v_t \hat{k}_t^\top$$

- Pairs 16-token WY-representation chunkwise parallel scans during PPO SGD (`gated_deltanet_chunked`) with $O(1)$ recurrent state updates (`gated_deltanet_recurrent_step`), followed by 34 learned per-tile associative queries fused with compact `(34, 313)` non-river features into a `TileConv` residual trunk.

---

## Reinforcement Learning Methodology

1. **Asymmetric Privileged Value Estimation (`critic_mode=fused_oracle`)**
   - **Actor**: Operates strictly on legal public observations and the acting seat's private hand (`(34, 889)` for ResNet; `(34, 313)` plus `action_history` for sequence architectures).
   - **Oracle Critic Branch**: Encodes 19 privileged hidden-state channels during training (opponents' concealed tile counts, unseen red fives, and live wall counts) with per-sample `oracle_dropout=0.25` so the shared public trunk learns to infer hidden information rather than relying exclusively on privileged inputs.
   - **Zero-Leakage Guarantees**: Public extractors (`extract_public_features`, `extract_compact_public_features`) access an explicit allowlist of 26 public observation fields; unit tests verify exact invariance of policy logits under adversarial perturbations of concealed hands and sibling decision queries. `critic_mode=shared` and legacy dual-trunk `critic_mode=oracle` (`arch=resnet`) are also supported.

2. **Cold-Start Action Priors & Two-Stage Curriculum**
   - Initializes policy output biases (`PASS = +1.5`, `TSUMO/RON = +2.0`, `RIICHI = +0.5`) to prevent early random open-call deadlocks (*open hands lacking valid yaku*).
   - Supports cross-stage actor transfer (`resume_from=.../actor_latest.msgpack`) from single-round net-point warmup (`round_mode=single`) to full *hanchan* placement optimization (`round_mode=half`), under either point-plus-*uma* returns (`objective=score_plus_uma`, default Tenhou `[350, 50, -150, -250]`) or pure rank payoffs (`objective=placement_only`, e.g., Tenhou 7-dan `[0.90, 0.45, 0.0, -1.35]`).

3. **Zero-Recompilation Historical Opponent Pool**
   - Maintains a host-RAM ring buffer of historical actor snapshots (`pool_size=16`, `pool_snapshot_interval=50`).
   - Assigns `pool_fraction` of parallel environments to balanced `2 Learner vs. 2 Historical Opponent` seat permutations, supporting both `"uniform"` and `"linear"` recency-weighted opponent sampling while passing `use_opp` as a device boolean scalar to avoid `jax.pmap` recompilation when the pool activates.

4. **Distributional HL-Gauss Critic & Variance-Reduced Duplicate Evaluation**
   - Parameterizes value estimation via a 193-bin Histogram Loss with Gaussian target smoothing (HL-Gauss) over `[-3.0, 3.0]` scaled returns, capturing heavy-tailed Riichi Mahjong score distributions more reliably than mean-squared regression.
   - **Duplicate Mahjong (`moji-eval`)**: Clones each wall seed across 4 tables in which the focal policy occupies East, South, West, and North respectively (with deterministic per-`(round, honba)` sub-wall derivation), substantially reducing deal variance and reporting average placement, net points, Tenhou 7-dan rank efficiency, and 95% confidence intervals.

---

## Installation

### Local Development (macOS / CPU Testing, Evaluation & Interactive UI)

```bash
uv sync --extra dev
```

### Linux NVIDIA GPU Server (CUDA 12 `bfloat16` Training)

```bash
uv sync --extra cuda12
```

*(Base dependencies intentionally omit `jax-cuda12-plugin` so local macOS/CPU environments resolve cleanly; add `--extra cuda12` on Linux GPU hosts.)*

---

## Usage

### 1. Local Verification & Smoke Runs

```bash
uv run pytest -v

# Spatial ResNet baseline
uv run moji-train preset=smoke num_updates=4

# Route 1: KV-Cached Causal Sequence Transformer
uv run moji-train preset=smoke_transformer num_updates=4 checkpoint_dir=checkpoints/smoke_tr

# Route 2: Chunkwise Gated DeltaNet + TileConv Hybrid
uv run moji-train preset=smoke_deltanet num_updates=4 checkpoint_dir=checkpoints/smoke_dn

# Quick Duplicate Mahjong evaluation
uv run moji-eval --checkpoint checkpoints/actor_latest.msgpack --opponent rule_based --round-mode single --seeds 4
```

### 2. Dedicated Single-GPU & Multi-GPU Training

```bash
# Stage 1: Single-round net-score warmup (tile efficiency, yaku completion, basic defense)
uv run moji-train preset=stage1_single checkpoint_dir=checkpoints/stage1

# Stage 2: Transfer Actor weights into full hanchan placement optimization
uv run moji-train preset=single_gpu resume_from=checkpoints/stage1/actor_latest.msgpack checkpoint_dir=checkpoints/stage2

# Multi-GPU data-parallel training (jax.pmap across all local devices)
uv run moji-train preset=multi_gpu checkpoint_dir=checkpoints/multi_run

# Optional: Pure placement-utility objective (e.g., Tenhou 7-dan fourth-place avoidance)
uv run moji-train preset=single_gpu objective=placement_only placement_rewards=[0.90,0.45,0.0,-1.35] checkpoint_dir=checkpoints/dan7
```

Common OmegaConf CLI overrides include `env=red_4p|no_red_4p`, `arch=resnet|seq_transformer|hybrid_deltanet`, `critic_mode=fused_oracle|shared`, `pool_fraction=0.25`, `pool_sampling=uniform|linear`, `num_envs=...`, `num_steps=...`, `minibatch_size=...`, `microbatch_size=...`, `ppo_epochs=...`, `lr=...`, `ent_coef=...`, `ent_schedule=step|linear`, `eval_interval=...`, and `save_interval=...`.

### 3. Cloud / Google Colab Training & Zero-Loss Preemption Recovery

`moji-colab` detects the available accelerator (**NVIDIA RTX PRO 6000 Blackwell G4 96 GB**, **A100**, **L4**, or **T4**), orchestrates single- or two-stage training, runs final Duplicate Mahjong evaluation, exports an HTML replay, and optionally maintains a lightweight post-run heartbeat.

| Preset | Architecture (`arch`) | Parallel Envs (`num_envs`) | Steps / Update | Backbone Specification | Precision |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `colab_g4` | `resnet` | 8,192 | 2.10M | `320ch × 10` `TileConv` + `128ch × 2` Oracle | `bfloat16` |
| `colab_g4_transformer` | `seq_transformer` (`v1`) | 8,192 | 2.10M | `d=256, 6L, 8Q/2KV GQA` + `128ch × 3` Stem (`C=64`) | `bfloat16` |
| `colab_g4_transformer_v2` | `seq_transformer` (`v2`) | 8,192 | 2.10M | `d=256, 6L` + `192ch × 5` Stem + Tile-Skip + 34-Tile Cross-Readout (Fused Sink) | `bfloat16` |
| `colab_g4_deltanet` | `hybrid_deltanet` | 8,192 | 2.10M | `2L × 256d (8H)` Gated DeltaNet + `288ch × 8` `TileConv` | `bfloat16` |
| `colab_a100` | `resnet` | 4,096 | 1.05M | `256ch × 9` `TileConv` | `bfloat16` |
| `colab_l4` | `resnet` | 2,048 | 524K | `256ch × 9` `TileConv` | `bfloat16` |
| `colab_t4` | `resnet` | 1,024 | 131K | `192ch × 6` `TileConv` | `float32` |

On Colab G4 (Blackwell `sm_120`), launch with the bootstrap script (which preserves the runtime's `sm_120`-compatible JAX build and configures persistent XLA compilation caching):

```bash
bash scripts/colab_g4_bootstrap.sh
```

Or invoke `moji-colab` directly:

```bash
pip install -e ".[cuda12]"

moji-colab \
  --preset colab_g4_transformer_v2 \
  --save-dir /content/drive/MyDrive/moji/runs/exp_v2 \
  --stage1-updates 0 \
  --stage2-updates 4000 \
  --final-eval-seeds 500 \
  --keep-alive
```

- **Transactional Rolling Checkpoints & Exact Resume (`--auto-resume`)**:
  - Every `rolling_save_interval` updates (default `10`), and immediately upon `SIGTERM`, `SIGINT`, or detection of a `PAUSE_TRAINING` sentinel file, `moji-train` atomically commits a complete resume bundle in strict order: `opt_latest` $\rightarrow$ `env_latest` (live states of all 8,192 tables) $\rightarrow$ `actor_latest` $\rightarrow$ `ckpt_latest` (atomic commit marker). Per-update host synchronization bounds graceful pause latency to at most one update with zero lost steps.
  - On resume, `moji` restores full parameters, AdamW moments (`ScaleByAdamState`), schedule counters (`ScaleByScheduleState`, aligned even across `minibatch_size` adjustments), live environment states, deterministic PRNG streams, and historical opponent-pool snapshots (including rolling `actor_latest`).
  - Auxiliary operational scripts in `scripts/` support incremental NVMe-to-Google-Drive mirroring (`colab_in_vm_drive_sync.py`) and dual-channel HTTP/WebSocket runtime lease keep-alive (`colab_keepalive_daemon.py`, including non-intrusive `MOJI_PASSIVE_KEEPALIVE=1` mode). Create `STOP_KEEP_ALIVE` in `--save-dir` to terminate post-run keep-alive cleanly.

### 4. Duplicate Evaluation & Interactive Browser Play

```bash
# 250 duplicate wall seeds = 1,000 hanchan games against Mahjax's rule-based baseline
uv run moji-eval \
  --checkpoint checkpoints/stage2/actor_latest.msgpack \
  --opponent rule_based \
  --round-mode half \
  --seeds 250 \
  --export-html replay.html

# Evaluate against the pretrained Mahjax baseline (downloads weights on first run)
uv run moji-eval \
  --checkpoint checkpoints/stage2/actor_latest.msgpack \
  --opponent mahjax_baseline \
  --seeds 250

# Play interactively against a trained checkpoint at http://127.0.0.1:8000
uv run moji-ui --checkpoint checkpoints/stage2/actor_latest.msgpack --port 8000
```

---

## Repository Structure

```text
src/moji/
├── config.py        # Pydantic configuration schema, hardware presets, and batching validators
├── features.py      # Full (34, 889), compact (34, 313), round-header (6,), and Oracle (34, 19) extractors
├── network.py       # 1D TileConv ResNet, FusedOracleActorCritic, and unified ModelBundle factory
├── transformer.py   # Route 1: GQA + QK-RMSNorm + 2D Wind-Cyclic RoPE + SwiGLU & 34-Tile Cross-Readout
├── deltanet.py      # Route 2: 16-token WY chunkwise Gated DeltaNet + 34-tile associative readout hybrid
├── ppo.py           # Step-level PPO (resnet & hybrid_deltanet), GAE, HL-Gauss, and opponent-pool masking
├── seq_ppo.py       # Sequence-level PPO: incremental KV-cached rollout + 2D-masked chunk prefill SGD
├── checkpoint.py    # Atomic checkpoint serialization, rolling preemption bundles, and cross-stage transfer
├── train.py         # moji-train CLI training loop, schedule alignment, and opponent-pool sampling
├── colab_runner.py  # moji-colab CLI multi-stage runner, auto-resume orchestrator, and GPU heartbeat
├── evaluate.py      # moji-eval CLI Duplicate Mahjong evaluator and interactive HTML replay exporter
└── ui.py            # moji-ui CLI local web server for human-vs-AI play
scripts/
├── colab_g4_bootstrap.sh      # One-command Blackwell G4 environment setup and training launcher
├── colab_in_vm_drive_sync.py  # Incremental NVMe-to-Google-Drive checkpoint synchronization daemon
└── colab_keepalive_daemon.py  # Local dual-channel HTTP + WebSocket Colab runtime keep-alive daemon
tests/
├── test_features_and_network.py
├── test_transformer.py
├── test_deltanet.py
├── test_ppo_and_eval.py
└── test_colab_runner.py
```

---

## Training Diagnostics

- `explained_variance`: Fraction of return variance explained by the value head; expected to rise steadily from `~0` toward `0.85+` under `fused_oracle`.
- `entropy`: Policy entropy over legal actions; maintained during early exploration and annealed smoothly toward `ent_coef_final` without premature collapse.
- `kl`: Approximate per-update KL divergence; healthy updates typically remain within `0.005–0.025`.
- `eval@N vs rule_based`: Reports Duplicate Mahjong `avg_place` (`< 2.500` outperforms `rule_based`; `< 1.700` indicates strong *hanchan* dominance), net point differential (`pts`), placement distribution (`1/2/3/4`), and Tenhou 7-dan rank efficiency (`7dan`).

---

## Development & Contributing

All pull requests are validated via GitHub Actions CI (`.github/workflows/ci.yml`) running `ruff check src/ scripts/ tests/` and the full `pytest` suite (including zero-leakage and 3-way sequence equivalence checks). See [CONTRIBUTING.md](CONTRIBUTING.md) for branch conventions and engineering invariants.

## License

Released under the [MIT License](LICENSE).
