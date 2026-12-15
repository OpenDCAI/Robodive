# Skydive-RUA v3: Real2Real Embodied Robot-Use Agent Harness on LIBERO

A low-latency, high-success **Robot-Use Agent (RUA)** execution harness bringing the **Skydive / OpenSkydive** real-time decoupled Planner + Sub-50ms Reflex architecture to 7-DoF tabletop manipulation on **LIBERO**, powered by **GPT-6.2 Astra (`low`/`high`)** via the OpenAI-compatible Responses API and **100% Pure Visual RGB-D + SAM 3 perception (ZERO simulator hacks)**.

## Real2Real Zero-Sim-Hack Guarantee (`allow_sim_oracle=False` by Default)
Skydive-RUA v3 is engineered for direct real-robot transferability and independently verified with a poisoned-oracle runtime audit across all 4 LIBERO suites:
- **Strictly Real-Robot Sensors Only**: calibrated RGB-D cameras (`third_person` 640×480 + `wrist` 512×512 with calibrated intrinsics `K` and extrinsics `T_base_cam`), robot proprioception (`qpos`, `robot_tcp`, `gripper_width_m`, `ee_force`), and Franka Panda URDF kinematics (`table_z = 0.000 m`).
- **Hard Runtime Oracle Guard**: `LiberoHarnessEnv(allow_sim_oracle=False)` blocks all simulator object/fixture/site/joint queries (`get_scene_entities()`, `_body_subtree_ids()`, `_compute_aabb_for_bodies()`) with `PermissionError`.
- **Zero Simulator State Reads**: Verified at runtime with poisoned `objects_dict`, `fixtures_dict`, `object_states_dict`, and an auditing `sim.data` proxy blocking `geom_xpos`, `body_xpos`/`body_xmat`, `xaxis`/`xanchor`, non-EEF `site_xpos`, and non-robot `joint_qpos`.

## Core Architecture (v3)
- **GPU-Resident Open-Vocabulary SAM 3 Vision Fleet (`src/vision_server.py`, `scripts/launch_vision_fleet.sh`)**: FastAPI/Uvicorn BF16 `facebook/sam3` backend scalable across multi-GPU workers (`ports 18900..18907`) with single shared `get_vision_features` per frame, LRU on-GPU text embedding cache, GPU filter-before-upsample, and fast `zlib` bitmask serialization (~220–260ms warm/frame alongside background load).
- **Pure RGB-D Point-Cloud Geometry (`src/visual_perception.py`)**: Unprojects visual SAM 3 masks to 3D robot-base point clouds with cross-class Mask IoU NMS, proprioceptive wrist self-masking, 2D PCA oriented bounding boxes (`obb_width`, `obb_length`, `obb_yaw`), point-cloud rim/narrow-axis grasp synthesis, and RGB-D cabinet-face surface normal estimation for articulated drawer/door `pull_axis` & `handle_rpy`.
- **Compact CSV Multi-Phase Macro Sub-Skills (`src/prompts.py`, `src/vlm_client.py`)**: 1–8 phase atomic trajectories encoded as compact CSV phase strings (`"name,x,y,z,yaw,g,speed[,hold]"`), cutting 8-phase decode output by ~44% (~393 -> ~220 tokens) over streaming `/v1/responses` with `role="developer"` Prompt Caching (75–81% cache hit), general-purpose linguistic `extract_scene_concepts()`, and `low -> high` dual-tier escalation.
- **Bit-Exact Turbo OSC Physics & Sub-50ms Reflex Stack (`src/fast_controller.py`, `src/libero_env.py`, `src/harness_loop.py`)**:
  - **`FastOSCStepper`**: Canonical `mj_step1 -> exact OSC_POSE torque -> mj_step2` eliminating redundant wrapper `sim.forward()` calls — **2.95× faster** (`23.6ms -> 8.0ms/step`, bit-exact `max_qpos_diff = 1.11e-15`), plus `offsamples=0` offscreen rendering (`2.16×` faster) and axis-aware `L_inf` reflex profiles (**5/5 LIBERO verification tasks passing in avg `0.85s` execution wall time**).
  - **Gateway Preview & Parachute Watchdog**: `~3ms` pre-motion workspace/floor/IK verification + millisecond-level `EARLY_STOP_EMPTY_GRASP` and `EARLY_STOP_COLLISION` abort.
  - **Concurrent Lookahead Prefetch**: Async VLM prefetch during post-grasp and post-release `lift` phases (`15%`) and long transit moves (`75%`), overlapping next-turn VLM latency with physical arm motion.
- **Canopy Split-Screen HUD & 1× Race Video (`src/hud_renderer.py`, `src/disturbance_demo.py`, `src/race_video.py`)**: 1280×720 H.264 telemetry HUD displaying `PURE RGB-D + SAM3 · 0% SIM ORACLE`, translucent SAM 3 mask contours, 3D RGB-D surface-normal `pull_axis` arrows, glowing 3D trajectory trails, live 6cm disturbance self-recovery, and side-by-side 1× legacy-vs-Skydive race rendering.

## Benchmark Status
- **v3 (`Real2Real · Pure Visual RGB-D + SAM 3 · Zero Sim Oracle`)**: Full 40-task 4-suite 8-GPU evaluation and multi-trial ablation are actively running; verified v3 numbers and reports will be published here upon completion.
- **Prior v2 Diagnostic Baseline (`outputs/bench_4suite_v2/report.md`, legacy oracle-3D perception)**:

| Suite | Episodes | Completion Rate | Avg Success Time (s) | Typical VLM Turns |
|---|---:|---:|---:|---:|
| `libero_spatial` | 10 | **90.0%** (9/10) | **14.91s** | 1.0 (9/10) |
| `libero_object` | 10 | **90.0%** (9/10) | **25.06s** | 1.0 (8/10) |
| `libero_goal` | 10 | **90.0%** (9/10) | **27.93s** | 1.0 (6/10) |
| `libero_10` | 10 | **50.0%** (5/10) | **31.56s** | 2.0 (4/5) |
| **Overall (`v2` legacy)** | **40** | **80.0% (32/40)** | **24.03s** (p50 16.9s) | — |

## Quick Start (Pure Visual RGB-D + SAM 3)
```bash
# 1. Configure local paths & API key (or put them in untracked .env.local)
export NOVITA_API_KEY="your-api-key"
export LIBERO_REPO="/path/to/LIBERO"
export LIBERO_CONFIG_PATH="~/.libero"
export SAM3_MODEL_DIR="/path/to/facebook/sam3"

# 2. Launch persistent GPU SAM 3 Vision Server(s)
./scripts/launch_vision_fleet.sh start --gpus 0-7 --base-port 18900

# 3. Run Pure Visual RGB-D 4-Suite Benchmark (allow_sim_oracle=False default)
./run_eval.sh --mode benchmark --suite all4 --trials 1 --gpus 0-7 --workers 8 --perception-mode visual_rgbd --output-dir outputs/v3_bench

# 4. Run Canopy HUD Disturbance Recovery Demo or 1x Race Video
./run_disturbance_demo.sh --mode both --suite libero_spatial --task-id 0 --perception-mode visual_rgbd
```
