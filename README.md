# moji — 纯强化学习（Zero-Human-Data）日本麻将 AI 训练框架

基于 **JAX + [Mahjax](https://github.com/nissymori/mahjax) (`0.4.1`) + Flax + Optax** 的纯自我对弈强化学习日本麻将训练框架。完全不使用人类牌谱，支持 **Mac 本地开发/评估/对战** 与 **远程 NVIDIA GPU 单卡/多卡全速训练**。

---

## 核心设计（破解纯 RL 日麻三大难点）

1. **非对称全知价值网络（Oracle Critic，默认 `critic_mode=oracle`）**
   - **Actor（策略网络）**：严格只读取合法公开信息与自身手牌，编码为 `(34, 889)` 特征张量（向听数、进张/听牌、副露、有序牌河、宝牌、场况等）。
   - **Critic（价值网络）**：仅在训练时调用 `env.observe_privileged(state)`，额外输入 **19 个隐藏信息通道**（三家暗牌张数 `12` + 三家暗杠/赤宝牌 `3` + 牌山精确剩余枚数 `4`），总计 `(34, 908)`。大幅降低发牌运气方差，加速策略收敛。
   - **零泄漏保证**：`extract_public_features` 只显式读取 26 个公开字段，并由单元测试验证篡改暗牌对 Actor 输出零影响。
   - 如需更小显存/参数量，也可切换为 `critic_mode=shared`（共享骨干网络，结构兼容 Mahjax 官方基线）。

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

### 1. 本地冒烟测试（几秒钟跑通训练 → 保存 → 评估闭环）

```bash
uv run pytest -v
uv run moji-train preset=smoke num_updates=4
uv run moji-eval --checkpoint checkpoints/actor_latest.msgpack --opponent rule_based --round-mode single --seeds 4
```

### 2. Google Colab GPU 训练（已针对 G4 RTX PRO 6000 Blackwell 96GB 优化 + 完训防回收保活）

提供 `moji-colab` 一键脚本，自动识别 **G4 (RTX PRO 6000 Blackwell 96GB) / A100 / L4 / T4** 并选择对应 preset，依次执行 Stage 1（单局预热）→ Stage 2（半庄顺位）→ 复式麻将终局评估 → 导出 `replay.html`，**并在训练完成或意外报错后自动进入 GPU/内核保活心跳循环**，防止 Colab 闲置回收机器：

| Preset | 目标显卡 | 并行对局 (`num_envs`) | 单轮步数 | 网络规模 (Actor / Oracle Critic) | 精度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `colab_g4` | **G4 / RTX PRO 6000 Blackwell (96GB)** | **16,384** | **4.19M** | **384ch × 12 blocks** | `bfloat16` |
| `colab_a100` | A100 / H100 (40–80GB) | 4,096 | 1.05M | 256ch × 9 blocks | `bfloat16` |
| `colab_l4` | L4 (24GB) | 2,048 | 524K | 256ch × 9 blocks | `bfloat16` |
| `colab_t4` | T4 (16GB) | 1,024 | 131K | 192ch × 6 blocks | `float32` |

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
├── config.py      # Pydantic 配置、preset 与设备批大小校验
├── features.py    # 公开 (34, 889) 与全知 Oracle (34, 908) 特征工程
├── network.py     # 1D 牌型 ResNet + 通道注意力、PolicyNet/ValueNet/SharedActorCritic
├── checkpoint.py  # 完整 checkpoint / 纯 actor 权重保存加载与跨阶段迁移
├── ppo.py         # 终局奖励提取 auto-reset、对手池 rollout、分家 GAE、HL-Gauss PPO
├── train.py       # moji-train CLI 训练主循环
├── colab_runner.py # moji-colab CLI 两阶段 Colab 训练与防回收保活守护
├── evaluate.py    # moji-eval CLI 复式麻将评估与 HTML 复盘导出
└── ui.py          # moji-ui CLI 浏览器人机对战启动器
tests/
├── test_features_and_network.py
├── test_ppo_and_eval.py
└── test_colab_runner.py
```

## 训练指标参考

- `explained_variance`：Critic 对未来收益的解释方差；健康训练应从 `0` 左右稳步上升（Oracle Critic 通常明显高于 Shared 模式）。
- `entropy`：策略熵，早期应维持探索，切换至 `ent_coef_final` 后平滑下降而不坍缩为 `0`。
- `kl`：策略单步更新散度，理想范围一般在 `0.005 ~ 0.03` 之间。
- `eval@N vs rule_based`：关注 `avg_place`（低于 `2.500` 表示优于规则 AI）、`pts`（点数净胜）和 `1/2/3/4` 顺位分布。
