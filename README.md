# Skydive-RUA

**全双工流式具身智能系统（Full-Duplex Streaming Embodied Control）**

让机械臂 **边思考、边行动**：只依靠纯 RGB-D 视觉感知与三时钟异步协同，在运动中实时追踪移动目标、毫秒级响应中途改指令并沿 C² 连续弧线平滑变道——零急停、零仿真真值作弊。

- 🌐 **交互式项目主页**：[https://visionchengzhuo.github.io/skydive-embodied-harness/](https://visionchengzhuo.github.io/skydive-embodied-harness/)（源码位于 [`docs/`](docs/)）
- 🛡️ **反作弊终审结论**：[`outputs/audit/anti_hack_audit_report.md`](outputs/audit/anti_hack_audit_report.md) — **10 个核心模块 / 14,170 行源码，`0/0/0/0 VERDICT: PASS`**

---

## 核心亮点与实机演示

### 1. 高保真光追双臂仿真（RoboDojo · IsaacSim 5.1 RTX）

同一套零作弊纯视觉管线已无缝扩展至 **RoboDojo（IsaacSim 5.1 RTX + ARX X5 双臂）** 写实桌面环境，实景运行双视角 RGB-D + SAM 3 实时分割与腕部近景闭环：

<p align="center">
  <img src="outputs/demos/robodojo_dual_arm_rtx.png" alt="RoboDojo IsaacSim 5.1 RTX 双臂桌面写实仿真预览" width="760" />
</p>

> *说明：RoboDojo 适配层与写实视觉管线已接入当前统一代码库（47 项双臂任务），完整多机评测正在推进中。*

---

### 2. 全双工实时操控演示（LIBERO · 严格零作弊纯视觉）

| 半空语音/文字改意图（1.25 ms 硬掐断 · 零急停 C² 变道） | 半空追抓移动目标（13.8 cm 移位 · 单轮完成） |
| :---: | :---: |
| ![Mid-flight intent override](outputs/demos/demo_intent_override.gif) | ![Mid-flight chase](outputs/demos/demo_midflight_chase.gif) |
| **1× 同屏实时竞速（传统 45.15s vs Skydive 6.61s · 6.83×）** | **受扰脱手后本体看门狗自动重抓恢复** |
| ![Side-by-side race](outputs/demos/demo_race_6.83x.gif) | ![Disturbance recovery](outputs/demos/demo_disturbance_recovery.gif) |

---

## 严格零作弊评测结果

> 所有核心数据均在 **`allow_sim_oracle=False`** 严格模式下测得：零仿真物体坐标字典、零仿真接触/约束力真值、零执行期成功态窥探，严格整局结束后离线判分。

### LIBERO 四套件汇总（40 项标准任务）

| 模型与配置 | 总体完成率 | Spatial | Object | Goal | LIBERO-10 | 全样本均耗时 | 成功均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPT-6.2 Astra（最高分单轮）** | **82.5% (33/40)** | **100% (10/10)** | **90% (9/10)** | 70% (7/10) | 70% (7/10) | 17.41 s（p50 8.3 s） | 12.16 s |
| **GPT-6.2 Astra（最快单轮）** | 75.0% (30/40) | **100% (10/10)** | **90% (9/10)** | 70% (7/10) | 40% (4/10) | **12.65 s**（p50 7.4 s） | **8.54 s** |
| **DeepSeek-V4.1-Flash（严格零作弊）** | 60.0% (24/40) | 80% (8/10) | **90% (9/10)** | 60% (6/10) | 40% (4/10) | 40.0 s（p50 15.6 s） | 20.3 s |

- GPT-6.2 Astra 严格零作弊跨轮累计独立解出 **37/40（92.5%）**；完整报告见 [`outputs/benchmark/report.md`](outputs/benchmark/report.md)。

### 泛化与抗扰动新榜：LIBERO-Plus & LIBERO-Pro（严格零作弊）

| 新开基准榜单 | 模型 | 完赛完成率 | 平均耗时 / 成功均耗时 | 关键分项亮点 | 报告 |
|---|---|---:|---:|---|---|
| **LIBERO-Pro**（4 类泛化 · 32 题） | **GPT-6.2 Astra** | **62.5% (20/32)** | 29.59 s / 19.24 s（提速轮 56.2% @ **21.61 s / 成功均 10.25 s**） | 语言泛化 **87.5% (7/8)**；`spatial` **8/8 (100% @ 6.99 s)**；swap/task 62.5% | [`outputs/libero_pro/report.md`](outputs/libero_pro/report.md) |
| **LIBERO-Pro**（32 题） | **DeepSeek-V4.1-Flash** | **43.8% (14/32)** | 74.48 s / 33.77 s（提速轮成功均 **15.82 s**） | 4 类泛化全部跑通，语言与任务泛化均达 50% | — |
| **LIBERO-Plus**（7 类扰动 · 28 题） | **GPT-6.2 Astra** | **57.1% (16/28)** | 27.67 s（p50 **16.51 s**） / **16.61 s** | 指令 **75%**、物体布局 **75%**、传感器噪声 **75%**；`spatial`/`object` 均 **71.4%** | [`outputs/libero_plus/report.md`](outputs/libero_plus/report.md) |
| **LIBERO-Plus**（28 题） | **DeepSeek-V4.1-Flash** | **39.3% (11/28)** | 85.81 s / 39.94 s | 覆盖全部 7 类视觉/物理扰动基准 | — |

> *其余扩展仿真器进度：**RoboTwin 2.0** 已跑通双臂 `demo_clean` 冒烟（2/2）与首轮开发测（12/32 = 37.5%），**RoboDojo（IsaacSim 5.1 RTX）** 已跑通真实双臂长轨迹，**RoboCasa** 已完成接口接通；三者适配层正在完成反作弊终审，待 `0/0/0/0 PASS` 后再发布正式榜。*

### 同任务四路受控消融（10 个匹配任务 × 4 策略）

| 控制策略 | 完成率 | 平均耗时 | 轮间可见停顿 | Prompt Cache 命中 | 关键特性 |
|---|---:|---:|---:|---:|---|
| 传统逐步控制 | 40.0% (4/10) | 55.03 s | — | 65.5% | 每步往返等待云端 VLM（11.4 轮） |
| 批量宏动作 | 90.0% (9/10) | 7.20 s | — | 90.8% | 一次输出完整宏序列 |
| **流式首段起飞** | **100.0% (10/10)** | **5.97 s**（p50 5.5 s） | — | 91.0% | **9.22× 提速**，首段参数到达即起飞 |
| **三时钟全双工异步** | **100.0% (10/10)** | **7.76 s**（p50 7.4 s） | **0 ms** | **95.8%** | 快时钟 **52.5 Hz**，支持半空改意图与零停顿衔接 |

- 完整三时钟消融数据见 [`outputs/ablation/report.md`](outputs/ablation/report.md)。

---

## 三时钟全双工架构

```text
慢时钟（连续 SSE 流式大脑 · 1.25 ms 硬掐断）
  └─ 持续读取最新双视角图与末端状态，原子覆盖目标队列（STALE_GRIPPER_EPOCH 因果屏障）
       │
中时钟（>31 Hz 本地视觉伺服 · 29.5 ms p50 on A800 / 21.5 ms on 5000P）
  └─ CUDA Graph 加速 SAM 3 局部 ROI 追踪（2.20 mm 精度，较全帧提速 7.5×）
       │
快时钟（55–101 Hz 伺服与纯本体看门狗）
  └─ C² 加加速度受限 SmoothHotSwapOTG + 纯关节力矩逆动力学外力估算（空载 0.07 N vs 碰桌 223.8 N）
```

---

## 统一代码库结构（精简单一最新版）

本仓库已统一清理历史分支与旧版实验目录，仅保留当前最新、最精简的单一可复现版本，同时支持 **LIBERO / LIBERO-Plus / LIBERO-Pro / RoboDojo / RoboTwin 2.0 / RoboCasa** 六大基准：

```text
.
├── src/                        # 核心运行时与六大仿真基准适配层
│   ├── async_clocks.py         # 三时钟全双工调度与因果屏障
│   ├── streaming_otg.py        # C² 平滑在线轨迹生成与目标热切换
│   ├── fast_controller.py      # 55–101 Hz OSC 伺服与纯关节力矩看门狗
│   ├── visual_perception.py    # 纯 RGB-D + SAM 3 3D 定位与抓取合成
│   ├── vision_server.py        # CUDA Graph SAM 3 局部 ROI 视觉服务
│   ├── vlm_client.py           # 流式 SSE VLM 客户端（支持 GPT / DeepSeek）
│   ├── harness_loop.py         # 主控制循环（流式起飞 + 全双工异步）
│   ├── prompts.py & vlm_tools.json
│   ├── libero_env.py / robodojo_env.py / robotwin_env.py / robocasa_env.py
│   ├── eval_*.py               # 统一评测入口（LIBERO / Plus / Pro / RoboDojo / RoboTwin / RoboCasa）
│   └── astra_hack_auditor.py   # 独立反作弊静态审计器
├── scripts/                    # 视觉服务集群与多基准启动脚本
├── tests/                      # 控制器、OTG、三时钟与各仿真环境单测
├── outputs/                    # 精简保留：最新 benchmark / ablation / libero_plus / libero_pro / audit / demos
└── docs/                       # 静态交互式展示站（可直接部署至 GitHub Pages）
```

---

## 快速开始

### 1. 准备本地环境配置

在仓库根目录创建 `.env.local`（已被 `.gitignore` 忽略，切勿提交密钥）：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"
export SAM3_MODEL_PATH="/path/to/sam3"
```

### 2. 启动本地 SAM 3 视觉服务

```bash
source .env.local
./scripts/launch_vision_fleet.sh start --gpus 0 --base-port 18900
```

### 3. 运行严格零作弊评测或演示

```bash
# LIBERO 四套件严格纯视觉评测（默认 GPT-6.2 Astra，也可通过 --model 切换 DeepSeek）
./run_eval.sh --mode benchmark --suite all4 --trials 1 \
  --gpus 0 --workers 1 --perception-mode visual_rgbd \
  --model openai/gpt-6.2-astra

# 三时钟全双工半空改意图演示
python -m src.intent_override_demo --perception-mode visual_rgbd

# RoboDojo 双臂 RTX 仿真评测（需 IsaacSim 5.1 环境）
./scripts/launch_robodojo_5kpro.sh
```
