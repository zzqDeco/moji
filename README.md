# moji — 纯强化学习（Zero-Human-Data）日本麻将 AI 训练框架

基于 **JAX + [Mahjax](https://github.com/nissymori/mahjax) (`0.4.1`) + Flax + Optax** 的纯自我对弈强化学习日本麻将训练框架。完全不使用人类牌谱，支持 **Mac 本地开发/评估/对战** 与 **远程 NVIDIA GPU 单卡/多卡全速训练**。

---

## 核心设计（破解纯 RL 日麻难点 & 三架构对比实验）

1. **三种可切换主干架构（统一通过 `arch=...` 切换，方便公平消融对比）**
   - **`arch=resnet`（Baseline）**：1D 牌型 `TileConv` ResNet（`FusedOracleActorCritic` 共享公牌主干 + 19ch 全知 Oracle 侧支 + `oracle_dropout=0.25`），处理 `(34, 889)` 含静态牌河的牌型张量。
   - **`arch=seq_transformer`（路线 1：现代 LLM 因果序列 Transformer + KV Cache + 2D 掩码 Prefill PPO）**：
     - 采用 Pre-RMSNorm + **GQA (Grouped-Query Attention)** + QK-RMSNorm + **2D `(时间步, Mod-4 循环自风)` RoPE** + SwiGLU。
     - **Rollout 阶段**：每桌维护单份 head-first `(B, num_kv_heads, 128, head_dim)` 公牌事件流 **KV Cache**，每步仅 $O(1)$ 单遍融合追加 `0/1` 个新公牌事件并查询 `1` 个私有决策 Token（绝不写入共享缓存）。
     - **SGD 阶段（`seq_ppo.py`）**：将连续 `seq_chunk_len` 步打包为 `[公牌事件池, 私有决策查询]` 定长块，使用 **2D 公私隔离因果掩码**单次并行 Prefill 前反向，与 KV Cache 增量推理及单步评估保持数学等价（`float32` 误差 `< 1e-4`）。
     - **Blackwell / GPU 内核优化**：采用 `OneHotEmbed` 单次 Tensor Core GEMM 消除小词表 `nn.Embed` 反向 `atomicAdd` 写争用、原生 cuDNN 1D `TileConv` 消除 `3×` 显存拼接膨胀、同输入 QKV / SwiGLU 横向融合 GEMM 以及 1× 预计算 2D RoPE，在 RTX PRO 6000 Blackwell G4 上稳态吞吐达 **`~145,000 steps/s`（`~14.5 s/upd`）**。
     - **`v2` 架构升级（`colab_g4_transformer_v2`）**：将 `CompactTileStem` 扩充至 `5 blocks × 192 ch` 并引入归一化逐牌残差直连（`tile_skip=True`），新增复用顶层公开 KV 的 **34 牌 2D-RoPE 交叉历史读出 + 融合 `E+1` 可学习 Attention Sink**（`tile_cross_attn=True`，`round_step == 0` 严格归零且保持三路 `atol=1e-4` 等价），配合 `minibatch_size=4096`（`microbatch_size=4096` 单遍无累加，每轮 512 次梯度更新）、线性熵退火（`ent_schedule="linear"`）与近因加权历史对手池（`pool_sampling="linear"`），同时完全向后兼容 `v1` 断点。
   - **`arch=hybrid_deltanet`（路线 2：分块并行 Gated DeltaNet 循环线性 KV + `TileConv` 混合架构）**：
     - 采用 **Gated DeltaNet** 快权重联想记忆 $S_{t+1} = \alpha_t S_t (I - \beta_t \hat{k}_t \hat{k}_t^\top) + \beta_t v_t \hat{k}_t^\top$，实现 16-token WY 精确分块并行扫描（`gated_deltanet_chunked`）与 $O(1)$ 增量单步递推（`gated_deltanet_recurrent_step`），再用 34 个可学习牌型查询向量从快权重记忆读出每张牌的时序上下文，拼接 `(34, 313)` 紧凑非牌河特征送入 `TileConv` ResNet。

2. **非对称全知价值网络（Fused Oracle Critic，默认 `critic_mode=fused_oracle`）**
   - **Actor（策略网络）**：严格只读取合法公开信息与自身手牌（ResNet 为 `(34, 889)`，路线 1/2 为 `(34, 313)` + `action_history`）。
   - **Oracle 侧支**：仅在训练时调用 `env.observe_privileged(state)`，额外编码 **19 个隐藏信息通道**（三家暗牌张数 `12` + 三家赤宝牌 `3` + 牌山精确剩余枚数 `4`），在 SGD 中以 `oracle_dropout=0.25` 整样本随机丢弃，迫使共享公牌主干学会从公开历史推理对手手牌。
   - **零泄漏保证**：`extract_public_features` 与 `extract_compact_public_features` 只显式读取 26 个公开字段，并由单元测试验证篡改暗牌或同块中其他玩家的私有决策对 Actor 输出零影响。
   - 同时支持 `critic_mode=shared`（纯公开共享主干）以及 `arch=resnet` 下的历史双塔 `critic_mode=oracle`。

2. **冷启动动作先验偏置 + 两阶段课程学习**
   - 初始化策略输出头偏置：`PASS = +1.5`、`TSUMO/RON = +2.0`、`RIICHI = +0.5`，防止早期随机副露导致“有形无役”死锁。
   - 支持 `--resume-from` 跨阶段迁移（如从单局 `stage1_single` 的 `actor_latest.msgpack` 迁移到半庄 `single_gpu` / `multi_gpu`，保留已学牌效并重置半庄 Critic）。
   - 支持两种优化目标：`objective=score_plus_uma`（点数 + 顺位点，默认天凤 `[350, 50, -150, -250]`）与 `objective=placement_only`（纯顺位分，如天凤七段 `[0.90, 0.45, 0.0, -1.35]`）。

3. **历史对手池自博弈（Zero-Recompilation Opponent Pool）**
   - 维护 CPU 内存中的历史快照环形池（默认 `pool_size=16`，每 `pool_snapshot_interval` 步保存一次）。
   - `pool_fraction` 比例的对局采用 6 种均衡的 `2 Learner vs 2 Opponent` 座位排布，避免陷入石头剪刀布策略循环；`use_opp` 作为 JAX `bool` 标量传入，池激活时不触发 `pmap` 重编译。

4. **HL-Gauss 分布型价值头 + 复式麻将评估**
   - Critic 使用 193-bin 的 HL-Gauss 分类交叉熵损失，比均方误差更能适应日麻长尾点数分布。
   - `moji-eval` 实现 **复式麻将（Duplicate Mahjong）**：同一批起始牌山（及按 `(round, honba)` 确定性派生的后续各局牌山）克隆 4 桌，让待测 AI 分别坐东南西北各打一遍，显著降低发牌方差。

---

## 环境安装

### 本地 Mac（CPU 开发、测试、评估与人机对战）

```bash
uv sync --extra dev
```

### 远程 Linux NVIDIA GPU 服务器（CUDA 12 全速 `bfloat16` 训练）

```bash
uv sync --extra cuda12
```

*(项目默认依赖不含 `jax-cuda12-plugin`，因此在 Mac 上不会出现轮子解析错误；在 GPU 机器上加上 `--extra cuda12` 即可启用 CUDA。)*

---

## 快速上手

### 1. 本地冒烟测试（几秒钟跑通三种架构的训练 → 保存 → 评估闭环）

```bash
uv run pytest -v
# Baseline ResNet
uv run moji-train preset=smoke num_updates=4
# 路线 1：KV-Cached Causal Transformer
uv run moji-train preset=smoke_transformer num_updates=4 checkpoint_dir=checkpoints/smoke_tr
# 路线 2：Gated DeltaNet + TileConv Hybrid
uv run moji-train preset=smoke_deltanet num_updates=4 checkpoint_dir=checkpoints/smoke_dn

uv run moji-eval --checkpoint checkpoints/actor_latest.msgpack --opponent rule_based --round-mode single --seeds 4
```

### 2. Google Colab GPU 训练（已针对 G4 RTX PRO 6000 Blackwell 96GB 优化 + 完训防回收保活）

提供 `moji-colab` 一键脚本，自动识别 **G4 (RTX PRO 6000 Blackwell 96GB) / A100 / L4 / T4** 并选择对应 preset，依次执行 Stage 1（单局预热）→ Stage 2（半庄顺位）→ 复式麻将终局评估 → 导出 `replay.html`，**并在训练完成或意外报错后自动进入 GPU/内核保活心跳循环**，防止 Colab 闲置回收机器：

| Preset | 架构 (`arch`) | 并行对局 (`num_envs`) | 单轮步数 | 主干规模 | 精度 |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `colab_g4` | **`resnet` (Baseline)** | **8,192** | **2.10M** | **320ch × 10 `TileConv` + 128×2 Oracle** | `bfloat16` |
| `colab_g4_transformer` | **`seq_transformer` (路线 1 v1)** | **8,192** | **2.10M** | **d=256, 6L, 8Q/2KV GQA + 128×3 Stem, C=64** | `bfloat16` |
| `colab_g4_transformer_v2` | **`seq_transformer` (路线 1 v2)** | **8,192** | **2.10M** | **d=256, 6L + 192×5 Stem + Tile-Skip + 34-Tile Cross-Readout (Sink)** | `bfloat16` |
| `colab_g4_deltanet` | **`hybrid_deltanet` (路线 2)** | **8,192** | **2.10M** | **2L×256d (8H) DeltaNet + 288ch×8 `TileConv`** | `bfloat16` |
| `colab_a100` | `resnet` | 4,096 | 1.05M | 256ch × 9 blocks | `bfloat16` |
| `colab_l4` | `resnet` | 2,048 | 524K | 256ch × 9 blocks | `bfloat16` |
| `colab_t4` | `resnet` | 1,024 | 131K | 192ch × 6 blocks | `float32` |

在 Colab G4 上推荐直接使用引导脚本（自动保留 Colab 预装的 Blackwell `sm_120` 兼容 JAX 构建，并开启 XLA 缓存、显存 90% 预分配及 OOM 自动退避）：

```bash
bash scripts/colab_g4_bootstrap.sh
```

或手动运行：

```bash
# 启用 CUDA 12（若预装 JAX 已识别 GPU 可跳过）
pip install -e ".[cuda12]"

# 一键启动两阶段训练 + Google Drive 持久化 + 完训自动保活
moji-colab \
  --preset auto \
  --save-dir /content/drive/MyDrive/moji/runs/exp1 \
  --stage1-updates 400 \
  --stage2-updates 3000 \
  --final-eval-seeds 500 \
  --keep-alive
```

- 保活期间每隔 `--keep-alive-interval`（默认 `45s`）执行一次极轻量的 JAX GPU 矩阵脉冲，原子更新 `save_dir/heartbeat.json` 并向 Jupyter 输出心跳日志。
- **随时零丢步暂停、断线防丢档与自动续训（`--auto-resume` 默认开启）**：
  - 每隔 `rolling_save_interval`（默认 `10` 步）以及收到 `SIGTERM` / `SIGINT` / 检测到 `PAUSE_TRAINING` 标志文件时，按严格事务顺序原子落盘完整续训包：`opt_latest` → `env_latest`（8,192 桌实时牌局状态）→ `actor_latest` → `ckpt_latest`（最后写入作为原子提交点），配合每步主机同步，确保任何时刻暂停均在 1 个 update 内完成且 **0 步丢失**。
  - 续训时 `moji-colab --auto-resume` 自动检测 `save_dir/stage2` 最新完整 Checkpoint，跳过已完成阶段并精确对齐 `train_state.step`、`opt_state`、`env_state`、确定性 RNG、学习率/熵切换节点（`switch_at`）以及历史对手池（`opponent_pool`）。
  - 推荐在 Colab VM 内运行 `scripts/colab_in_vm_drive_sync.py` 将本地 NVMe 断点直连增量镜像至 `/content/drive/MyDrive/moji/runs/<run_name>/`（本地电脑零磁盘占用）；本地可运行 `scripts/colab_keepalive_daemon.py` 提供双层保活（`45s` TFE/Proxy HTTP 心跳 + `1500s` 轮转 WebSocket；当需临时占用机器时可设置 `MOJI_PASSIVE_KEEPALIVE=1` 切入无干扰被动保活，绝不中断内核、零 GPU 显存占用）。
- 若想安全退出保活循环，只需执行 `touch /content/drive/MyDrive/moji/runs/exp1/STOP_KEEP_ALIVE` 或手动中断 Cell。

### 3. 普通远程 GPU 服务器训练

**单卡推荐：两阶段课程学习**
```bash
# 阶段 1：单局净点数打底，快速学会牌效、和牌与防守
uv run moji-train preset=stage1_single checkpoint_dir=checkpoints/stage1

# 阶段 2：迁移 Actor 权重进入半庄顺位训练
uv run moji-train preset=single_gpu resume_from=checkpoints/stage1/actor_latest.msgpack checkpoint_dir=checkpoints/stage2
```

**多卡（如 8×A100）训练**
```bash
uv run moji-train preset=multi_gpu checkpoint_dir=checkpoints/multi_run
```

**训练天凤七段纯避四风格（示例）**
```bash
uv run moji-train preset=single_gpu objective=placement_only placement_rewards=[0.90,0.45,0.0,-1.35] checkpoint_dir=checkpoints/dan7
```

**常用可覆盖参数**：`env=red_4p|no_red_4p`、`critic_mode=oracle|shared`、`pool_fraction=0.25`、`channels=256`、`blocks=9`、`num_envs=...`、`num_steps=...`、`minibatch_size=...`、`ppo_epochs=...`、`lr=...`、`ent_coef=...`、`eval_interval=200`、`save_interval=500`。

### 3. 复式麻将评估与 HTML 复盘导出

```bash
# 250 组复式牌山 = 1,000 个半庄
uv run moji-eval \
  --checkpoint checkpoints/stage2/actor_latest.msgpack \
  --opponent rule_based \
  --round-mode half \
  --seeds 250 \
  --export-html replay.html

# 也可以与 Mahjax 官方开源基线对战（需联网首次下载权重）
uv run moji-eval \
  --checkpoint checkpoints/stage2/actor_latest.msgpack \
  --opponent mahjax_baseline \
  --seeds 250
```

### 4. 浏览器人机对战

```bash
uv run moji-ui --checkpoint checkpoints/actor_latest.msgpack --port 8000
```

打开 `http://127.0.0.1:8000` 即可直接与你训练的 AI 对弈。

---

## 目录结构

```text
src/moji/
├── config.py       # Pydantic 配置、三架构对比 preset 与设备批大小校验
├── features.py     # 公开 (34, 889)、紧凑非牌河 (34, 313)、局头 (6,) 与 Oracle (34, 19) 特征工程
├── network.py      # 1D 牌型 ResNet + FusedOracleActorCritic + 统一 ModelBundle 工厂
├── deltanet.py     # 路线 2：16-token WY 分块并行 Gated DeltaNet + 34 牌型 KV 读出混合主干
├── transformer.py  # 路线 1：GQA + QK-RMSNorm + 2D 循环自风 RoPE + SwiGLU 与 KV Cache / 2D 掩码 Prefill
├── ppo.py          # 步级 PPO（支持 resnet 与 hybrid_deltanet）、终局奖励提取、对手池、GAE、HL-Gauss
├── seq_ppo.py      # 路线 1 序列级 PPO：增量 KV-Cached Rollout + 2D 公私掩码分块 Prefill SGD
├── checkpoint.py   # 三架构完整 checkpoint / 纯 actor 权重保存加载与跨阶段迁移
├── train.py        # moji-train CLI 训练主循环（按 arch 自动调度 ppo / seq_ppo）
├── colab_runner.py # moji-colab CLI 两阶段 Colab 训练与防回收保活守护
├── evaluate.py     # moji-eval CLI 复式麻将评估与 HTML 复盘导出
└── ui.py           # moji-ui CLI 浏览器人机对战启动器
tests/
├── test_features_and_network.py
├── test_deltanet.py
├── test_transformer.py
├── test_ppo_and_eval.py
└── test_colab_runner.py
```

## 训练指标参考

- `explained_variance`：Critic 对未来收益的解释方差；健康训练应从 `0` 左右稳步上升（Oracle Critic 通常明显高于 Shared 模式）。
- `entropy`：策略熵，早期应维持探索，切换至 `ent_coef_final` 后平滑下降而不坍缩为 `0`。
- `kl`：策略单步更新散度，理想范围一般在 `0.005 ~ 0.03` 之间。
- `eval@N vs rule_based`：关注 `avg_place`（低于 `2.500` 表示优于规则 AI）、`pts`（点数净胜）和 `1/2/3/4` 顺位分布。

---

## 开发规范、CI 与分支管理

- **代码质量门禁**：本项目配置了 GitHub Actions CI（`.github/workflows/ci.yml`），对所有推送与 Pull Request 自动运行 `ruff check src/ scripts/ tests/` 与全量 `pytest -v`。
- **分支策略**：`main` 保持稳定可复现与 CI 全绿；新架构、性能优化与基础设施变更使用语义化特性分支（`feat/*`、`perf/*`、`fix/*`、`chore/*`）通过 PR 合入。详见 [CONTRIBUTING.md](CONTRIBUTING.md)。
- **开源协议**：MIT License，详见 [LICENSE](LICENSE)。
