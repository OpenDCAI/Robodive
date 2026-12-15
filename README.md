# Skydive-RUA v3: Real2Real Embodied Robot-Use Agent Harness on LIBERO

A low-latency, high-success **Robot-Use Agent (RUA)** execution harness bringing the **Skydive / OpenSkydive** real-time decoupled Planner + Sub-50ms Reflex architecture to 7-DoF tabletop manipulation on **LIBERO**, powered by **GPT-6.2 Astra (`low`/`high`)** via the OpenAI-compatible Responses API and **100% Pure Visual RGB-D + SAM 3 perception (ZERO simulator hacks)**.

## Real-Time 1x Race & Pure-Visual Canopy HUD Demos (`0% Sim Oracle`)
Every clip below was recorded end-to-end in strict `allow_sim_oracle=False` mode (calibrated RGB-D + GPU SAM 3 only):

### 1x Real-Time Split-Screen Race: Legacy Single-Move RUA (`33.4s / 7 turns`) vs Skydive-RUA v3 (`9.3s / 1 turn` — **3.58x faster, 7x fewer VLM turns**)
![1x Real-Time Race: Legacy vs Skydive-RUA v3](outputs/demos_v3/demo5_race_legacy_vs_skydive_preview.gif)

### Live 6cm Mid-Grasp Disturbance Self-Recovery (Parachute Watchdog `EARLY_STOP_EMPTY_GRASP` -> Instant SAM 3 Re-Scan -> Recovery)
![Live 6cm Disturbance Recovery](outputs/demos_v3/demo2_disturbance_recovery_preview.gif)

### 1-Shot Spatial Pick-and-Place (`8.25s`, 1 VLM Turn) & Articulated Drawer/Stove RGB-D `PULL AXIS`
| 1-Shot Pick-and-Place (`libero_spatial`) | Articulated Drawer & Stove (`libero_goal`) | Long-Horizon Lookahead (`libero_10`) |
|---|---|---|
| ![One-Shot Spatial](outputs/demos_v3/demo1_oneshot_sub8s_spatial_preview.gif) | ![Articulated Drawer & Stove](outputs/demos_v3/demo3_articulated_drawer_stove_preview.gif) | ![Long-Horizon Lookahead](outputs/demos_v3/demo4_longhorizon_lookahead_preview.gif) |

## Verified Pure-Visual Benchmark Results (`allow_sim_oracle=False`, `0% Sim Oracle`)

### 1. Full 4-Suite LIBERO Benchmark (`outputs/bench_v3_champ/report.md`, 40 Tasks, 8-GPU SAM 3 Fleet)
- **Overall**: **`90.0%` (36/40)** across all 4 LIBERO suites (`p50 = 7.94s`, `exec = 1.56s`, `preview = 4.9ms`, **`0` preview rejections**, `74.0%` Prompt Cache hit) — **39/40 distinct LIBERO tasks proven solvable purely visually** (Wave-5 surgical pass underway for `>95%` & `<=10.0s` overall mean).
- **1-Call 16-Phase Multi-Object Macros** solved 5 of 7 passing `libero_10` long-horizon tasks in **`7.2s–10.0s`** (`T8` both moka pots: **7.2s / 1 turn**; `T6` mug+pudding: **7.6s / 1 turn**; `T5` book->caddy: **8.0s / 2 turns**; `T4` two mugs->two plates: **9.2s / 1 turn**; `T7` soup+cream cheese: **10.0s / 1 turn**).

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns |
|---|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **8.20s** | **8.20s** | 1.10 |
| `libero_object` | 10 | **100.0%** (10/10) | **13.15s** | **13.15s** | 1.80 |
| `libero_goal` | 10 | **90.0%** (9/10) | **16.20s** | **11.47s** | 2.50 |
| `libero_10` | 10 | **70.0%** (7/10) | **28.93s** | **18.93s** | 4.10 |
| **Overall (`v3` Wave 4)** | **40** | **90.0% (36/40)** | **16.62s** (`p50 7.94s`) | **12.48s** | **2.38** |

### 2. Controlled 3-Way Ablation (`outputs/ablation_v3_final/report.md`, `N=10` Matched `libero_spatial` Init States, Pure Visual RGB-D + SAM 3)

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | **Speedup vs A0** | Avg VLM Turns | **Turn Reduction** | Cache Hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_single_move_legacy` | 10 | **100.0%** (10/10) | **33.01s** (`p50 32.3s`) | 1.00x | 6.60 | 1.00x | 70.9% |
| `A1_multimove_4phase` | 10 | **100.0%** (10/10) | **12.42s** (`p50 10.4s`) | **2.66x** | 2.40 | **2.75x** | 70.3% |
| `A2_skydive_rua_full` | 10 | **90.0%** (9/10) | **9.56s** (`p50 6.6s`, succ `7.98s`) | **3.45x** | **1.40** | **4.71x** | **89.1%** |

## Real2Real Zero-Sim-Hack Architecture
Skydive-RUA v3 is independently verified with a poisoned-oracle runtime audit across all 4 LIBERO suites (`allow_sim_oracle=False` default):
- **Strictly Real-Robot Sensors Only**: calibrated RGB-D cameras (`third_person` 640×480 + `wrist` 512×512 with `K, T_base_cam`), robot proprioception (`qpos`, `robot_tcp`, `gripper_width_m`, `ee_force`), and Franka Panda URDF kinematics (`table_z = 0.000 m`). Calling any oracle sim-state helper raises `PermissionError`.
- **GPU-Resident Open-Vocabulary SAM 3 Vision Fleet (`src/vision_server.py`, `scripts/launch_vision_fleet.sh`)**: FastAPI/Uvicorn BF16 `facebook/sam3` backend scalable across multi-GPU workers (`ports 18900..18907`) with single shared `get_vision_features` per frame, LRU on-GPU text embedding cache, GPU filter-before-upsample, and fast `zlib` bitmask serialization.
- **Pure RGB-D Point-Cloud Geometry + Active Zoomed Candidate Crops (`src/visual_perception.py`)**: Cross-class Mask IoU NMS, proprioceptive wrist self-masking, vertical Z-band narrow-waist slicing + single-view inward camera-ray self-occlusion correction, RGB-D cabinet-face surface normal estimation for articulated `pull_axis` / `handle_rpy`, HSV color hints, and a 384×384 Zoomed SoM Candidate Crop Sheet for fine-grained printed label reading.
- **1–16 Phase Compact CSV Macro Sub-Skills (`src/prompts.py`, `src/vlm_client.py`)**: Compact CSV phase strings (`"name,x,y,z,yaw,g,speed[,hold]"`) over streaming `/v1/responses` with `role="developer"` Prompt Caching, general-purpose linguistic `extract_scene_concepts()`, and `low -> high` dual-tier escalation.
- **Bit-Exact Turbo OSC Physics & Sub-50ms Reflex Stack (`src/fast_controller.py`, `src/libero_env.py`, `src/harness_loop.py`)**:
  - `FastOSCStepper`: canonical `mj_step1 -> exact OSC_POSE torque -> mj_step2` (**2.95× faster**, bit-exact `max_qpos_diff = 1.11e-15`), `offsamples=0` rendering (`2.16×`), parallel-jaw `±π` wrist yaw continuity, and axis-aware `L_inf` reflex control (**avg `0.85s` execution wall**).
  - `~4.9ms` Gateway Preview + True Physical Stall / Empty-Grasp Parachute Watchdog + Concurrent Lookahead Prefetch.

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

# 4. Run Controlled 3-Way Ablation or Canopy HUD Demos
./run_eval.sh --mode ablation --suite libero_spatial --tasks all --trials 1 --gpus 0-7 --workers 8 --output-dir outputs/v3_ablation
./run_disturbance_demo.sh --mode both --suite libero_spatial --task-id 0 --perception-mode visual_rgbd
```
