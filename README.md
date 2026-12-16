# Skydive-RUA: Real-Time Zero-Oracle Robot-Use Agent Harness

<p align="center">
  <a href="https://visionchengzhuo.github.io/skydive-embodied-harness/"><img src="https://img.shields.io/badge/Project_Page-Interactive_Demo-2563EB.svg" alt="Project Page"/></a>
  <a href="#zero-oracle-equivalence--adversarial-audits"><img src="https://img.shields.io/badge/Sim_Oracle-0%25_(Pure_RGB--D_+_Encoder_FK)-059669.svg" alt="Zero Sim Oracle"/></a>
  <a href="#unified-five-benchmark-evaluation"><img src="https://img.shields.io/badge/Unified_Codebase-5_Embodied_Benchmarks-4F46E5.svg" alt="5 Embodied Benchmarks"/></a>
  <a href="#unified-five-benchmark-evaluation"><img src="https://img.shields.io/badge/Dual_VLM-GPT--6.2_Astra_%7C_DeepSeek--V4.1--Flash-0891B2.svg" alt="Dual VLM"/></a>
  <a href="#independent-adversarial-anti-hack-audits"><img src="https://img.shields.io/badge/Adversarial_Audits-PASS-10B981.svg" alt="Adversarial Audits PASS"/></a>
</p>

**Skydive-RUA** is an open-source, real-time **Robot-Use Agent (RUA)** harness that replaces stop-and-wait vision-language-model control loops with continuous, three-clock full-duplex execution. Using a single unified codebase, pure calibrated RGB-D perception, and encoder-only robot kinematics (**zero simulator state oracle access**), Skydive-RUA drives both single-arm and dual-arm robots across **five embodied manipulation benchmarks** and **two frontier VLM families**.

### Why Skydive-RUA?

Conventional VLM robot policies operate in brittle, synchronous request-response cycles: the robot freezes for 3–5 seconds while the planner generates a complete action sequence, executes blindly until the macro ends, and cannot react to moving objects or mid-flight human corrections without halting.

Skydive-RUA eliminates turn boundaries through three architectural principles:

- **Continuous Three-Clock Full-Duplex Execution**: A Slow cloud VLM planner streams phases incrementally over SSE (`~120–225 ms` liftoff after first token), a Medium visual servo tracks local 3D RGB-D anchors at `5–30 Hz`, and a Fast `50–100 Hz` $C^2$ bounded-jerk online trajectory generator (`SmoothHotSwapOTG`) blends trajectories continuously through an atomic `SharedControlState`. The robot curves mid-air toward updated targets or aborts an in-flight VLM stream in **1.25 ms** upon a live human intent override — without ever braking to a full stop.
- **Strict Real-Robot Equivalence (`allow_sim_oracle=False`)**: Every scene affordance is reconstructed solely from calibrated multi-view RGB-D depth images and open-vocabulary SAM 3 masks; every robot pose, link self-mask, and contact wrench estimate is computed strictly from joint encoders and actuator torques (`< 12 µm` forward-kinematics parity). All evaluations enforce official per-suite step horizons, full scheduled denominators, and external post-return grading.
- **One Codebase, Five Benchmarks, Two VLM Families**: The exact same execution core runs without task-specific hacks across **Base LIBERO**, **LIBERO-Plus** (7 out-of-distribution perturbation axes), **LIBERO-Pro** (4 adversarial perturbation axes), **RoboTwin 2.0** (dual-arm ALOHA-AgileX in SAPIEN), and **RoboDojo** (dual-arm ARX X5 in IsaacSim 5.1.0), evaluated on both **GPT-6.2 Astra** and **DeepSeek-V4.1-Flash**.

---

## Visual Highlights

### 1. Mid-Air Human Intent Redirect (`1.25 ms` Stream Abort, Zero Braking Stop)
Midway through flying toward the wooden cabinet (Target A), a live human instruction redirects the robot to place the bowl on the plate (Target B). The three-clock runtime cancels the active VLM stream in **1.25 ms**, smoothly bends the end-effector trajectory mid-air (`min_turn_speed = 0.073 m/s`, zero braking stop), and completes the task ([trace & telemetry](cases/libero/demo7_midflight_intent_override.json)):

![Mid-Air Human Intent Redirect](outputs/demos/demo_intent_override.gif)

### 2. Dynamic Target Chase & 1x Real-Time Streaming Speedup (Base LIBERO)
| Mid-Flight 13.8 cm Chase & $C^2$ Hot-Swap (`7.08 s`, 1 turn, zero stop) | 1x Real-Time Race: Legacy (`45.15 s / 8 turns`) vs. Skydive-RUA (`6.61 s / 1 turn`, **6.83× faster**) |
|---|---|
| ![Mid-Flight Chase](outputs/demos/demo_midflight_chase.gif) | ![1x Real-Time Race](outputs/demos/demo_race_6.83x.gif) |

### 3. Dual-Arm IsaacSim 5.1.0 Rollouts (RoboDojo, ARX X5, Official Score `100.0`)
The same unified pure-visual harness executing dual-arm manipulation with closed-form `X5Kinematics` and zero collisions across all three clips:

| `stack_blocks` (`94.6 s`, 8 turns, score `100.0`) | `cover_blocks` (`176.9 s`, 8 turns, score `100.0`) | `arrange_largest_number` (`211.7 s`, 12 turns, score `100.0`) |
|---|---|---|
| ![RoboDojo stack_blocks](cases/robodojo/stack_blocks_preview.gif) | ![RoboDojo cover_blocks](cases/robodojo/cover_blocks_preview.gif) | ![RoboDojo arrange_largest_number](cases/robodojo/arrange_largest_number_preview.gif) |

> Browse the complete sanitized trace archive, high-resolution MP4 rollouts, disturbance recovery clips, and articulated-object demos in [**`cases/README.md`**](cases/README.md), or explore the interactive showcase on the [**Project Page**](https://visionchengzhuo.github.io/skydive-embodied-harness/).

---

## System Architecture

<p align="center">
  <img src="assets/system_architecture.svg" width="100%" alt="Skydive-RUA Three-Clock Full-Duplex Streaming Architecture"/>
</p>

### How the Three Clocks Cooperate

1. **Decoupled Planning, Tracking, and Reflex Execution** (`src/harness_loop.py`, `src/async_clocks.py`, `src/streaming_otg.py`):
   - **Slow Clock (`0.4–1.3 Hz`)**: Queries the VLM with structured RGB-D affordances and streams `"phases"` first over Server-Sent Events (SSE). As soon as Phase 0 parses (`~120–225 ms` after first token), `Gateway Preview` validates kinematics and depth-ray free space, stamps monotonic `(plan_id, phase_id)` identifiers, and dispatches motion while remaining phases decode in flight.
   - **Medium Clock (`5–30 Hz`)**: Runs open-vocabulary SAM 3 segmentation over calibrated multi-view RGB-D frames with encoder-FK link self-masking, extracting 3D oriented bounding boxes, container rims, tall-bottle necks, and RANSAC support planes. During active motion, a local `160×160` ROI depth-patch servo re-localizes moving targets in `< 10 ms`.
   - **Fast Clock (`50–100 Hz`)**: Integrates $C^2$ bounded-jerk trajectories inside `SmoothHotSwapOTG` against a calibrated `SafetyEnvelope`, while proprioceptive watchdogs monitor robot-only inverse-dynamics external wrench (`tau_ext = tau_id_robot(q, dq, ddq) - qfrc_actuator`) and calibrated jaw aperture settlement.
2. **Causal Synchronization via `SharedControlState`**:
   - **Explicit `(plan_id, phase_id)` Contract**: Every execution tick carries the exact admitted `(plan_id, phase_id)` pair; mismatched or stale commands fail closed without consuming steps or mutating arm routing, eliminating brittle waypoint-proximity guessing across dual-arm controllers.
   - **Contact-Commit Guard**: Freezes active grasp and release jaw phases against mid-commit plan overwrites while permitting smooth mid-air trajectory bending (`revision += 1`) on free-space transits.
   - **Instant Cancellation (`cancel_active_plan()`)**: Any live human intent override or proprioceptive watchdog fault immediately aborts the active VLM stream (`< 2 ms`) and clears stale queued suffixes.
3. **Cross-Platform Physical Foundations** (`src/visual_perception.py`, `src/libero_env.py`, `src/robotwin_env.py`, `src/robodojo_env.py`):
   - **Projective Depth-Ray Free-Space Verification**: Confirms obstacle-free approach corridors directly against multi-camera metric depth rays without accessing simulator collision geometry.
   - **Closed-Form Analytical Dual-Arm Kinematics & Parallel-Jaw Symmetry**: Solves 6-DoF ARX X5 / ALOHA-AgileX kinematics analytically with continuous `yaw mod π` wrist branch selection and affine gripper-aperture hold verification.
   - **Empirical Ablation on Opt-In RTC Handover & Proprioception Token Streams** ([full report](outputs/ablation_rtc_proprio/summary.md)): Across a controlled 80-episode ablation on hard multi-stage tasks (`libero_goal` and `libero_10`), opt-in RTC handover matched baseline (`55.0%` vs. `55.0%`), while injecting raw proprioceptive stream tokens reduced prompt-cache hit rate (`55.9% → 48.5%`) and lowered completion rate (`40.0%`). Both flags therefore default to `False` and remain available as research switches.

---

## Unified Five-Benchmark Evaluation

Every number below was recorded strictly under **`allow_sim_oracle=False`**, official per-suite step horizons, external post-return `check_success()` grading, and full scheduled denominators (`0` dropped trials).

### 1. Five-Benchmark × Dual-Model Scoreboard

| Benchmark | Robot & Simulator | Evaluation Split | **GPT-6.2 Astra** | **DeepSeek-V4.1-Flash** | Showcase Traces |
|---|---|---|---|---|---|
| **Base LIBERO** | Franka Panda (MuJoCo) | 40 tasks (official caps `220/280/300/520`) | **`82.5% (33/40)`** · median `10.8 s`, mean success `14.1 s` *(Spatial `10/10 @ 7.8 s`, Object `10/10 @ 10.4 s`, Goal `7/10`, Long-Horizon `6/10`)* | **`60.0% (24/40)`** · median `36.7 s`, mean success `30.3 s` *(Object `10/10 = 100% @ 21.4 s`, Spatial `7/10`, Goal `5/10`, Long-Horizon `2/10`)* | [`cases/libero/`](cases/libero/showcase_traces.json) |
| **Base LIBERO (Scaled)** | Franka Panda (MuJoCo) | 80 episodes (40 tasks × 2 trials, official caps) | **`73.8% (59/80)`** · median `14.2 s`, mean success `14.3 s` *(Spatial `20/20 = 100% @ 7.5 s`, Object `18/20 = 90%`, Goal `13/20 = 65%`, Long-Horizon `8/20`)* | — | [`cases/libero/`](cases/libero/showcase_traces.json) |
| **LIBERO-Plus** | Franka Panda (MuJoCo) | 28 stratified tasks (7 OOD perturbation axes) | **`67.9% (19/28)`** · median `16.2 s` *(fastest run mean success `11.8 s`; scaled 56-task sweep `55.4%` with Object up to `92.9%`)* | **`42.9% (12/28)`** *(all 7/7 OOD axes solved; Object `6/7 = 85.7%`)* | [`cases/libero_plus/`](cases/libero_plus/showcase_traces.json) |
| **LIBERO-Pro** | Franka Panda (MuJoCo) | 32 / 80 / Full 160 tasks (`lan`, `object`, `swap`, `task`) | 32-task: **`68.8% (22/32)`** *(Spatial `8/8 @ 7.2 s`, Object `7/8`, Long-Horizon `4/8`)* · 80-task: **`61.3% (49/80)`** · **Full 160: `62.5% (100/160)`**\* *(Spatial `90%`, Object `85%`, Goal `52.5%`)* | 32-task: **`56.3% (18/32)`** *(Spatial `7/8`)* · 80-task: **`43.8% (35/80)`** · median `28.1 s` | [`cases/libero_pro/`](cases/libero_pro/showcase_traces.json) |
| **RoboTwin 2.0** | Dual-Arm ALOHA-AgileX (SAPIEN) | 32 episodes (16 core tasks × 2 seeds, strict post-return)\*\* | **`53.1% (17/32)`** · median `16.0 s`, mean success `22.8–27.9 s` *(`19/48` scaled; `17` distinct official tasks solved; `place_object_scale` in `4.55 s`)* | **`50.0% (16/32)`** · median `27.2 s`, mean success `27.8 s` | [`cases/robotwin/`](cases/robotwin/showcase_traces.json) |
| **RoboDojo** | Dual-Arm ARX X5 (IsaacSim 5.1.0) | 32 episodes (16 tasks × 2 layouts) / Core-6 / 20 episodes | 32-ep: **`28.1% (9/32)`**, mean official score **`34.53`**, `820 ms` perception · Core-6: **`41.7% (5/12)`**, score `48.75` *(all `54/54` official tasks verified zero-error)* | 20-ep: **`20.0% (4/20)`**, score `14.25` *(`stack_blocks 2/2` sweep in `89.8 s / 101.8 s`, `general_pickup` in `20.2 s`)* | [`cases/robodojo/`](cases/robodojo/showcase_traces.json) |

**Evaluation Transparency & Protocol Notes:**
- \* **Full 160-Task LIBERO-Pro Integrity Note**: `159/160` episodes completed with zero code exceptions; `1/160` (`libero_10 / object / T3`) encountered a transient storage mesh read error and is counted strictly as failed in the full 160-episode denominator (`100/160 = 62.5%`). All 32-task and 80-task evaluations completed with zero errors.
- \*\* **RoboTwin 2.0 Strict Post-Return Grading**: Our evaluator revokes policy actuation access and invokes `check_success()` once after the policy returns, rather than latching mid-step success inside `BaseTask.take_action()`. This precludes any simulator-predicate feedback during execution while conservatively under-scoring three transient press-and-lift tasks (`click_bell`, `click_alarmclock`, `press_stapler`) relative to mid-step latching.
- **Official Step Horizons**: All Base LIBERO numbers strictly enforce official suite step caps (`220 / 280 / 300 / 520`). An earlier diagnostic v4.6 evaluation using an expanded `horizon=2000` achieved `33/40` raw (`31/40` under official caps) and is superseded by the official-cap benchmarks above.
- **Active Research Frontiers**: While single-suite sub-10s `100%` execution is routinely reached on `libero_spatial` (`10/10 @ 5.80–6.52 s`, `20/20 @ 7.51 s`) and `libero_object` (`10/10 @ 9.39–10.43 s`), closing the remaining headroom on multi-stage long-horizon tasks (`libero_10`) and tight-tolerance dual-arm insertions (RoboTwin 2.0 and RoboDojo) remains an active focus.

### 2. Controlled Three-Way Streaming & Active-3D Ablations (`libero_spatial`, Matched Initial States)

| Controlled Ablation (`N=10` matched states) | Legacy Single-Move / No-3D | Multi-Move 4-Phase | **Skydive-RUA Full (SSE + $C^2$ OTG)** | Speedup vs. Legacy |
|---|---|---|---|---:|
| **Streaming Speedup A** | `50% (5/10)` @ `52.42 s` | `50% (5/10)` @ `28.88 s` | **`100% (10/10)` @ `5.80 s`** *(median `5.4 s`)* | **9.04×** |
| **Monotonic Streaming B** | `60% (6/10)` @ `45.79 s` | `80% (8/10)` @ `20.79 s` | **`100% (10/10)` @ `6.57 s`** *(median `5.7 s`)* | **6.97×** |
| **Streaming Replication C** | `50% (5/10)` @ `50.13 s` | `20% (2/10)` @ `32.18 s` | **`100% (10/10)` @ `6.43 s`** *(median `5.7 s`, `83.0%` cache)* | **7.80×** |
| **Active 3D RGB-D Ablation** | `0% (0/10)` @ `45.72 s` *(RGB only)* | `60% (6/10)` @ `23.39 s` | **`100% (10/10)` @ `6.61 s`** | **6.92×** |

---

## Zero-Oracle Equivalence & Independent Adversarial Audits

### Independent Adversarial Anti-Hack Audits (`src/astra_hack_auditor.py`)
Every core module, environment adapter, external evaluator, and launch script is audited line-by-line by an independent `GPT-6.2 Astra (reasoning.effort=high)` adversarial reviewer across two blocking categories:
- **Category A (Simulator-State Oracle Leakage)**: Prohibits reading object/fixture states, contacts, `check_success()`, `body_xpos`/`geom_xpos`, non-robot joints, or simulator-only shortcuts when `allow_sim_oracle=False`.
- **Category B (Benchmark Overfitting & Execution-Contract Integrity)**: Prohibits hardcoded task/object heuristics, denominator manipulation, unverified jaw/pose settlement, or unsafe phase-routing shortcuts.

| Audited Package | Scope | Status | Cat-A / Cat-B | Audit Report |
|---|---|---|---:|---|
| **1. LIBERO-Plus/Pro & Core Env** | `src/libero_env.py`, `src/eval_libero_plus_pro.py`, `scripts/launch_libero_plus_pro.sh` | **`PASS`** | **`0 / 0`** | [`libero_plus_pro_astra_anti_hack_audit.md`](outputs/audit/libero_plus_pro_astra_anti_hack_audit.md) |
| **2. RoboTwin 2.0 Adapter** | `src/robotwin_env.py`, `src/eval_robotwin.py`, `scripts/launch_robotwin_a800.sh` | **`PASS`**\* | **`0 / 0`** | [`robotwin_astra_anti_hack_audit.md`](outputs/audit/robotwin_astra_anti_hack_audit.md) |
| **3. RoboDojo Adapter** | `src/robodojo_env.py`, `src/eval_robodojo.py`, `scripts/launch_robodojo_rtx5000.sh`, `scripts/launch_robodojo_3090.sh` | **`PASS`**\* | **`0 / 0`** | [`robodojo_astra_anti_hack_audit.md`](outputs/audit/robodojo_astra_anti_hack_audit.md) |
| **4. Unified 7-File Core** | `src/harness_loop.py`, `src/streaming_otg.py`, `src/async_clocks.py`, `src/visual_perception.py`, `src/vlm_client.py`, `src/prompts.py`, `src/eval_libero.py` | **`PASS`**\* | **`0 / 0`** | [`astra_anti_hack_audit.md`](outputs/audit/astra_anti_hack_audit.md) |

> \* Package 1 matches its live-disk SHA-256 canonical `0/0` PASS report verbatim; Packages 2–4 hold canonical `PASS` reports on their certified baselines while delta re-certification completes on the latest explicit `(plan_id, phase_id)` execution-contract upgrade (already verified with `204/204` unit tests passing and `0`-violation live poisoned-oracle checks).
>
> **Audit Rubric Scope**: `VERDICT: PASS` certifies **Category A** (zero simulator-state oracle leakage, external post-return grading, full scheduled denominators) and **Category B** (zero benchmark overfitting and closed execution invariants). Physical deployment advisories (**Category C**: hardware E-stop wiring, real camera extrinsic drift, torque-sensor calibration noise) are documented transparently as non-blocking transferability notes inside each report.

### Live Poisoned-Oracle Verification & Cryptographic Vision Attestation
- **Poisoned-Oracle Runtime Audit**: Across all four LIBERO suites (`spatial`, `object`, `goal`, `libero_10`) with `allow_sim_oracle=False`, replacing `objects_dict`, `fixtures_dict`, `object_states_dict`, `_check_success()`, and non-robot `get_joint_qpos()` with traps yields **0 violations**, confirms `get_scene_entities()` raises `PermissionError`, verifies `SafetyEnvelope(z_min=NaN)` rejects uncalibrated support planes with `ValueError("support_plane_uncalibrated")`, and matches encoder-only FK to `< 12 µm`.
- **Cryptographic SAM 3 Attestation**: `src/vision_server.py` publishes SHA-256 digests of its server source and loaded `facebook/sam3` weights (`expected_vision_weights_sha256`), recorded in evaluation manifests to guarantee reproducible pure-visual execution.

---

## Quick Start

### 1. Configure Environment Variables
All endpoints, dataset roots, and API keys are supplied strictly via environment variables (or an untracked `.env.local` file):

```bash
# OpenAI-compatible VLM endpoint & API key
export NOVITA_API_KEY="your-api-key"
export SKYDIVE_VLM_BASE_URL="https://api.novita.ai/v3/openai"   # optional override

# Local SAM 3 weights & benchmark paths (configure only the simulators you run)
export SAM3_MODEL_DIR="/path/to/facebook/sam3"
export LIBERO_REPO="/path/to/LIBERO"
export LIBERO_CONFIG_PATH="$HOME/.libero"
export SKYDIVE_VISION_URLS="http://127.0.0.1:18900"
```

### 2. Launch the Persistent SAM 3 Vision Server
```bash
./scripts/launch_vision_fleet.sh start --gpus 0 --base-port 18900
```

### 3. Run Pure-Visual Evaluations (`allow_sim_oracle=False` Default)
```bash
# Base LIBERO (all 4 suites, official step caps)
python3 src/eval_libero.py --suite all4 --trials 1 --perception-mode visual_rgbd \
  --model openai/gpt-6.2-astra --max-turns 24 --output-dir outputs/libero_eval

# LIBERO-Plus & LIBERO-Pro (OOD perturbation benchmarks)
./scripts/launch_libero_plus_pro.sh --benchmark libero_plus --model openai/gpt-6.2-astra \
  --max-turns 24 --output-dir outputs/libero_plus_eval
./scripts/launch_libero_plus_pro.sh --benchmark libero_pro --model openai/gpt-6.2-astra \
  --max-turns 24 --output-dir outputs/libero_pro_eval

# RoboTwin 2.0 (Dual-Arm ALOHA-AgileX, SAPIEN)
./scripts/launch_robotwin_a800.sh --model openai/gpt-6.2-astra \
  --max-turns 24 --output-dir outputs/robotwin_eval

# RoboDojo (Dual-Arm ARX X5, IsaacSim 5.1.0)
./scripts/launch_robodojo_rtx5000.sh --model openai/gpt-6.2-astra \
  --max-turns 32 --output-dir outputs/robodojo_eval
```

### 4. Run Unit Tests & Adversarial Self-Audit
```bash
# Full offline unit & contract regression suite (204 tests)
pytest -q tests/

# Run standalone adversarial anti-hack auditor on any module set
python3 src/astra_hack_auditor.py --files src/harness_loop.py src/streaming_otg.py \
  --output-prefix outputs/audit/my_audit
```

---

## Repository Structure

```text
skydive-embodied-harness/
├── assets/
│   └── system_architecture.svg  # Publication-grade 3-clock vector architecture diagram
├── docs/                        # Interactive GitHub Pages project showcase
├── src/
│   ├── harness_loop.py          # Unified SSE streaming & 3-clock full-duplex execution core
│   ├── streaming_otg.py         # Zero-dependency C² SmoothHotSwapOTG & SafetyEnvelope
│   ├── async_clocks.py          # Three-clock runtime, SharedControlState & Contact-Commit Guard
│   ├── visual_perception.py     # Calibrated multi-view RGB-D + SAM 3 3D geometry & ROI servo
│   ├── vision_server.py         # Cryptographically attested BF16 SAM 3 HTTP vision service
│   ├── vlm_client.py            # Incremental SSE streaming VLM client (Astra & DeepSeek profiles)
│   ├── prompts.py               # Compact phase schema & multi-benchmark tool definitions
│   ├── libero_env.py            # Base LIBERO / LIBERO-Plus / LIBERO-Pro zero-oracle adapter
│   ├── robotwin_env.py          # RoboTwin 2.0 dual-arm ALOHA-AgileX adapter
│   ├── robodojo_env.py          # RoboDojo dual-arm ARX X5 adapter (analytical X5Kinematics)
│   ├── eval_*.py                # External post-return evaluators with manifest integrity checks
│   └── astra_hack_auditor.py    # Automated adversarial anti-hack & anti-overfitting auditor
├── scripts/                     # Parameterized multi-GPU vision fleet & benchmark launchers
├── tests/                       # 204 offline unit & execution-contract regression tests
├── cases/                       # Curated sanitized 5-benchmark showcase traces, GIFs & MP4s
└── outputs/
    ├── audit/                   # Canonical adversarial anti-hack audit reports (JSON + Markdown)
    ├── ablation_rtc_proprio/    # Controlled 80-episode RTC & proprioception ablation summary
    └── demos/                   # Verified real-time streaming & mid-air override demo GIFs
```
