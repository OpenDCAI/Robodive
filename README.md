# Skydive-RUA: Real-Time Embodied Robot-Use Agent Harness on LIBERO

A low-latency, high-success **Robot-Use Agent (RUA)** execution harness migrating the **Skydive / OpenSkydive** real-time decoupled Planner + Sub-50ms Reflex architecture to 7-DoF tabletop manipulation on **LIBERO**, powered by **GPT-6.2 Astra (`low`/`high`)** via the OpenAI-compatible Responses API (Novita).

## Core Architecture
- **1-Call Multi-Phase Macro Sub-Skills (`src/prompts.py`, `src/vlm_client.py`)**: Replaces slow turn-by-turn single moves with 1–8 phase atomic trajectories (`approach -> descend -> grasp -> lift -> move -> descend -> release -> lift`) over streaming `/v1/responses` with `role="developer"` Prompt Caching (~70% cache hit) and automatic `low -> high` dual-tier escalation on failure.
- **Admission Gateway & Sub-50ms Reflex Stack (`src/libero_env.py`, `src/harness_loop.py`)**:
  - **Gateway Preview** (`1.5–6 ms`): workspace, tabletop floor (`z >= 0.015 m`), and home-reseeded MuJoCo Jacobian DLS IK validation before physical motion.
  - **Parachute Watchdog**: millisecond-level `EARLY_STOP_EMPTY_GRASP` and `EARLY_STOP_COLLISION` abort of wasted phases + immediate recovery.
  - **Concurrent Lookahead Prefetch**: fires the next `Astra-low` request asynchronously at 15% of post-grasp `lift` or 75% of long moves, hiding up to 4.5–5.0s of VLM latency inside physical arm motion.
- **Canopy Split-Screen HUD & Disturbance Recovery (`src/hud_renderer.py`, `src/disturbance_demo.py`)**: 1280×720 H.264 telemetry HUD with 3D trajectory reprojection, Wrist PiP, speed-tier badge, and live 6cm disturbance self-recovery demo.
- **Multi-Suite Benchmark & 3-Way Ablation Runner (`src/eval_libero.py`)**: Parallel evaluation across `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`.

## Current Benchmark Snapshot (`v2`, 40 Tasks Across All 4 LIBERO Suites)
> **Transparency & Real-Robot Roadmap**: In this initial `v2` snapshot (`outputs/bench_4suite_v2/report.md`), `get_scene_entities()` extracts 3D bounding boxes and articulated fixture affordances from simulator state (verified against camera depth, with duplicate object indices stripped so VLM visual-spatial disambiguation remains fair). **Next (`v3` — in progress)**: replacing simulator-state perception completely with a **100% real-robot-deployable pure RGB-D + GPU visual segmentation (SAM3) + point-cloud geometry pipeline** with zero simulator state reads.

| Suite | Episodes | Completion Rate | Avg Success Time (s) | Typical VLM Turns |
|---|---:|---:|---:|---:|
| `libero_spatial` | 10 | **90.0%** (9/10) | **14.91s** | 1.0 (9/10) |
| `libero_object` | 10 | **90.0%** (9/10) | **25.06s** | 1.0 (8/10) |
| `libero_goal` | 10 | **90.0%** (9/10) | **27.93s** | 1.0 (6/10) |
| `libero_10` | 10 | **50.0%** (5/10) | **31.56s** | 2.0 (4/5) |
| **Overall (`v2`)** | **40** | **80.0% (32/40)** | **24.03s** (p50 16.9s) | — |

## Quick Start
```bash
export NOVITA_API_KEY="your-api-key"
export LIBERO_REPO="/path/to/LIBERO"
export LIBERO_CONFIG_PATH="~/.libero"
./run_eval.sh --mode benchmark --suite all4 --trials 1 --workers 4 --output-dir outputs/bench_run
./run_disturbance_demo.sh --mode both --suite libero_spatial --task-id 0
```
