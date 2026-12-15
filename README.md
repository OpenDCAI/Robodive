# Skydive-RUA v4 (Streaming): Real2Real Embodied Robot-Use Agent Harness on LIBERO

A low-latency, high-success **Robot-Use Agent (RUA)** streaming execution harness bringing the **Skydive / OpenSkydive** real-time decoupled Planner + Sub-50ms Reflex architecture to 7-DoF tabletop manipulation on **LIBERO**, powered by **GPT-6.2 Astra** over SSE incremental phase streaming, **$C^2$ bounded-jerk online trajectory generation (`SmoothHotSwapOTG`)**, and **100% Pure Dual-Camera Visual RGB-D + SAM 3 perception (`0%` simulator oracle, `0%` benchmark overfitting)**.

## Independent Adversarial Audit & Zero-Sim-Hack Verification (`VERDICT: PASS`)
- **Adversarial `GPT-6.3 Astra (high)` Anti-Hack & Anti-Overfitting Audit ([`outputs/audit/astra_anti_hack_audit.md`](outputs/audit/astra_anti_hack_audit.md))**: **`VERDICT: PASS`** across all 7/7 core runtime modules (`10,405` lines reviewed over 10 adversarial rounds):
  - **Category A (Sim-State Oracle Hacks)**: **`0` Critical / `0` High / `0` Medium / `0` Low** (`allow_sim_oracle=False`, robot-only inverse-dynamics wrench observer `tau_ext = tau_id_robot(q, dq, ddq) - qfrc_actuator`, isolated 7-DoF arm-only inertia & IK, zero `qfrc_constraint`/`data.contact`/`check_success()` in control loop).
  - **Category B (Implicit Benchmark Overfitting / Rule Hacks)**: **`0` Critical / `0` High / `0` Medium / `0` Low** (zero LIBERO object/brand dictionaries, zero task-ID rules, symmetric URDF reach-sphere defaults, live RGB-D RANSAC support plane, Kåsa 2D circle-fit convex axis estimation, direct 3D rim thickness & cavity clearance, pure Franka URDF swept finger & hand-chassis clearance).
- **Poisoned-Oracle Runtime Audit (`allow_sim_oracle=False`)**: Independently verified across all 4 LIBERO suites (`spatial`, `object`, `goal`, `libero_10`) with poisoned `objects_dict`, `fixtures_dict`, `object_states_dict`, `check_success()`, `data.contact`, `qfrc_constraint`, `qM`, `qfrc_bias`, `qacc`, `geom_xpos`, `body_xpos`/`body_xmat`, `xaxis`/`xanchor`, non-EEF `site_xpos`, and non-robot `get_joint_qpos` -> **0 violations**.

## Real-Time v4 Streaming Demos (`0% Sim Oracle`, Pure RGB-D + SAM 3)

### 1. Mid-Flight 13.8cm Chase & $C^2$ OTG Hot-Swap (`7.08s`, 1 VLM Turn, Zero Braking Stop)
While flying mid-air toward the bowl, the target is displaced **+13.78 cm** -> GPU SAM 3 re-localizes in `311 ms` -> `SmoothHotSwapOTG` bends the arm smoothly mid-flight (`0.036 ms` swap, `min_turn_speed = 0.127 m/s`, zero pause/abort) and completes the grasp & placement in 1 turn:
![Mid-Flight Chase & C2 OTG Hot-Swap](outputs/demos_v4/demo6_midflight_chase_hotswap_preview.gif)

### 2. 1x Real-Time Split-Screen Race: Legacy Single-Move (`45.15s / 8 turns`) vs Skydive-RUA v4 Streaming (`6.61s / 1 turn` — **6.83x faster, 8x fewer VLM turns**)
![1x Real-Time Race: Legacy vs Skydive-RUA v4 Streaming](outputs/demos_v4/demo5_race_legacy_vs_skydive_preview.gif)

### 3. Live Disturbance Recovery, One-Shot Spatial, Articulated Drawer/Stove & Long-Horizon Lookahead
| 6cm Mid-Grasp Disturbance Recovery | Articulated Drawer & Stove RGB-D Normal | Long-Horizon Lookahead (`libero_10`) |
|---|---|---|
| ![Disturbance Recovery](outputs/demos_v3/demo2_disturbance_recovery_preview.gif) | ![Articulated Drawer & Stove](outputs/demos_v3/demo3_articulated_drawer_stove_preview.gif) | ![Long-Horizon Lookahead](outputs/demos_v3/demo4_longhorizon_lookahead_preview.gif) |

## Verified Pure-Visual Streaming Benchmarks (`allow_sim_oracle=False`, External `check_success()`)

### 1. Controlled 3-Way Streaming Ablation ([`outputs/ablation_v4_streaming/report.md`](outputs/ablation_v4_streaming/report.md), `N=10` Matched `libero_spatial` Init States, `0%` Sim Oracle)
Proves the direct end-to-end gain of **SSE First-Phase Streaming Liftoff** (`B1`) over Turn-Based 16-Phase Batching (`B0`) and Legacy Single-Move (`A0`) on identical initial states:

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | **Speedup vs A0** | Avg Turns | **TTFA (ms)** | **Decode Overlap** | **Visible Pause** | Cache Hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_single_move_legacy` | 10 | **40.0%** (4/10) | **55.03s** (`p50 56.4s`) | 1.00x | 11.40 | 3,986 | 0 ms | 4,491 ms | 65.5% |
| `B0_turn_batch` (16-ph + OTG) | 10 | **90.0%** (9/10) | **7.20s** (`p50 7.1s`) | **7.64x** | 1.00 | 4,904 | 0 ms | 5,508 ms | 90.8% |
| **`B1_skydive_v4_streaming`** (+ SSE Liftoff) | 10 | **100.0% (10/10)** | **5.97s** (`p50 5.5s`) | **9.22x** | **1.00** | **3,413 (-1.49s)** | **1,368 ms/ep** | **4,295 ms** (`p50 3.75s`) | **91.0%** |

### 2. Full 4-Suite LIBERO Audit-PASS Benchmark ([`outputs/bench_v4_6_streaming/report.md`](outputs/bench_v4_6_streaming/report.md), 40 Tasks, 8-GPU SAM 3 Fleet)
- **Overall (`v4.6`, Audit `VERDICT: PASS 0/0/0/0`)**: **`82.5%` (33/40)** across all 4 LIBERO suites (`p50 = 8.3s`, success avg `12.16s`, `Decode Overlap = 1,978 ms/ep`, `1` preview rejection, `0` watchdogs on `libero_spatial` and 6/7 `libero_10` passes; `v4.7` precision sprint underway for `>95%` & `<=10.0s` overall mean).

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns |
|---|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **7.39s** | **7.39s** | 1.10 |
| `libero_object` | 10 | **90.0%** (9/10) | **8.15s** | **8.19s** | 1.20 |
| `libero_goal` | 10 | **70.0%** (7/10) | **23.65s** | **18.53s** | 3.50 |
| `libero_10` | 10 | **70.0%** (7/10) | **30.45s** | **17.69s** | 4.20 |
| **Overall (`v4.6` Audit-PASS)** | **40** | **82.5% (33/40)** | **17.41s** (`p50 8.3s`) | **12.16s** | **2.50** |

## Core Architecture (`v4` Streaming)
- **SSE First-Phase Streaming Liftoff (`src/vlm_client.py`, `src/prompts.py`)**: Places `"phases"` first in `execute_trajectory` with compact 1-char phase/speed CSV codes; `_IncrementalPhasesParser` streams `phases[0]` to the controller `~120–225 ms` after TTFT while Phases 1..15 continue decoding in flight (`1.3–3.1s` decode hidden inside arm motion), with cooperative mid-stream abort (`<65 ms`) if Parachute Watchdog fires.
- **$C^2$ Bounded-Jerk Online Trajectory Generator (`src/streaming_otg.py`)**: Zero-dependency NumPy/SO(3) online trajectory filter with immutable `ControlSnapshot`, calibrated `SafetyEnvelope.from_observation(obs)`, 6-face swept braking-distance fencing, latched E-stop, and `preview_arc()` for AR HUD overlays.
- **Bit-Exact Robot-Only Physics & Torque-Residual Observer (`src/fast_controller.py`, `src/libero_env.py`)**: Isolated 7-DoF robot-only scratch `MjData` for `M_arm(q)` (`2.6x` faster, `max_qpos_diff = 1.11e-15`) and inverse-dynamics external wrench `tau_ext = tau_id_robot(q, dq, ddq) - qfrc_actuator`, plus live RGB-D RANSAC support-plane calibration and pure-proprioceptive differential `OBJECT_DROPPED` watchdog.
- **Dual-Camera Pure RGB-D + SAM 3 Perception (`src/vision_server.py`, `src/visual_perception.py`)**: 8-GPU BF16 `facebook/sam3` server fleet + calibrated multi-view RGB-D point-cloud fusion (`agentview` + `robot0_eye_in_hand`), FK robot-link capsule self-masking, Kåsa 2D circle-fit convex axis recovery, direct 3D rim thickness/cavity clearance, URDF swept open-finger & hand-chassis clearance, RGB-D Visual State-Diff Receipts (`scene_deltas`), and `track_target_midflight()` for dynamic hot-swap chasing.
- **Adversarial Anti-Hack Auditor (`src/astra_hack_auditor.py`)**: Automated standalone CLI auditing runtime modules and `git diff` for simulator-state leaks and benchmark overfitting.

## Quick Start (Pure Visual RGB-D + SAM 3)
```bash
# 1. Configure local paths & API key (or put them in untracked .env.local)
export NOVITA_API_KEY="your-api-key"
export LIBERO_REPO="/path/to/LIBERO"
export LIBERO_CONFIG_PATH="~/.libero"
export SAM3_MODEL_DIR="/path/to/facebook/sam3"

# 2. Launch persistent GPU SAM 3 Vision Server(s)
./scripts/launch_vision_fleet.sh start --gpus 0-7 --base-port 18900

# 3. Run Pure Visual RGB-D v4 Streaming 4-Suite Benchmark (allow_sim_oracle=False default)
./run_eval.sh --mode benchmark --suite all4 --trials 1 --gpus 0-7 --workers 8 --perception-mode visual_rgbd --output-dir outputs/v4_bench

# 4. Run 3-Way Streaming Ablation (A0 Legacy vs B0 Turn-Batch vs B1 Skydive v4 Streaming)
./run_eval.sh --mode ablation --suite libero_spatial --tasks all --trials 1 --gpus 0-7 --workers 8 --output-dir outputs/v4_ablation

# 5. Run Mid-Flight 15cm Chase Demo or 1x Split-Screen Race Video
python3 src/midflight_chase_demo.py --suite libero_spatial --task-id 0 --output-dir outputs/demos_v4
python3 src/race_video.py --suite libero_spatial --task-id 3 --output-dir outputs/demos_v4
```
