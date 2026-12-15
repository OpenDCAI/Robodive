# Skydive-RUA v3 — LIBERO Benchmark & Ablation Report (PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE))

- **Generated (UTC)**: `2026-12-15T10:02:57Z`
- **Perception**: `PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE)` | **Mode**: `recompute` | **Model**: `openai/gpt-6.2-astra` | **GPUs**: `[0, 1, 2, 3, 4, 5, 6, 7]`

## 1. Headline Metrics: Completion Rate & Completion Time

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Exec / Pause (s) | Avg VLM Turns | Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT (ms) | Lookahead Hidden (ms) | **Visible Pause (ms)** | Cache Hit | Min/Low/High | Watchdog (Empty/Coll) | Preview Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_single_move_legacy` | 10 | **100.0%** (10/10) | **33.01s** (p50 32.3s) | 1.26s / 30.46s | 6.60 | 280.2 | 0.0 | 4335 | 3271 | 0 (used: 0) | **4615** (p50 4279) | 70.9% | 0%/100%/0% (0/66/0) | 0/0 | 0 |
| `A1_multimove_4phase` | 10 | **100.0%** (10/10) | **12.42s** (p50 10.4s) | 1.49s / 10.52s | 2.40 | 275.4 | 0.0 | 4106 | 2642 | 0 (used: 0) | **4382** (p50 4066) | 70.3% | 0%/100%/0% (0/24/0) | 0/0 | 0 |
| `A2_skydive_rua_full` | 10 | **90.0%** (9/10) | **9.56s** (p50 6.6s) | 1.39s / 7.97s | 1.40 | 279.4 | 4.7 | 5433 | 3461 | 4 (used: 49) | **5695** (p50 5287) | 89.1% | 0%/100%/0% (0/14/0) | 2/0 | 0 |

## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)

### Condition: `A0_single_move_legacy`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **33.01s** | 33.01s | 6.60 | 4329 | 4609 |
| **OVERALL** | **10** | **100.0% (10/10)** | **33.01s** | **33.01s** | **6.60** | **4335** | **4615** |

### Condition: `A1_multimove_4phase`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **12.42s** | 12.42s | 2.40 | 4070 | 4348 |
| **OVERALL** | **10** | **100.0% (10/10)** | **12.42s** | **12.42s** | **2.40** | **4106** | **4382** |

### Condition: `A2_skydive_rua_full`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **90.0%** (9/10) | **9.56s** | 7.98s | 1.40 | 5086 | 5363 |
| **OVERALL** | **10** | **90.0% (9/10)** | **9.56s** | **7.98s** | **1.40** | **5433** | **5695** |

## 3. Controlled Matched Ablation (`N = 10` Identical Init States, Baseline=`A0_single_move_legacy`)

| Condition | **Completion Rate** | **Completion Time (s)** | **Speedup vs A0** | Avg Turns | **Turn Reduction** | VLM Wall (ms) | Lookahead Hidden (ms) | Visible Pause (ms) | Cache Hit | Watchdog Recoveries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_single_move_legacy` | **100.0%** (10/10) | **33.01s** | **1.00x** | 6.60 | **1.00x** | 4335 | 0 | **4615** | 70.9% | 0/0 |
| `A1_multimove_4phase` | **100.0%** (10/10) | **12.42s** | **2.66x** | 2.40 | **2.75x** | 4106 | 0 | **4382** | 70.3% | 0/0 |
| `A2_skydive_rua_full` | **90.0%** (9/10) | **9.56s** | **3.45x** | 1.40 | **4.71x** | 5433 | 4 | **5695** | 89.1% | 2/2 |

## 4. Task-by-Task Breakdown

### Condition: `A0_single_move_legacy` (10/10 = 100.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 7.0 | 32.2 | 4239 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 6.0 | 28.2 | 4323 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 6.0 | 28.0 | 4291 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 7.0 | 38.7 | 5185 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 7.0 | 32.9 | 4305 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 7.0 | 33.9 | 4469 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 7.0 | 43.1 | 5760 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 6.0 | 32.3 | 4995 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 6.0 | 28.8 | 4435 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 7.0 | 31.9 | 4086 | 0 | 0 | — |

### Condition: `A1_multimove_4phase` (10/10 = 100.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 3.0 | 15.2 | 4368 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 2.0 | 9.3 | 3850 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 2.0 | 10.4 | 4469 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 2.0 | 9.4 | 4030 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 2.0 | 11.6 | 4891 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 5.0 | 26.9 | 4607 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 2.0 | 9.2 | 3736 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 2.0 | 9.5 | 3984 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 2.0 | 10.4 | 4547 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 2.0 | 12.2 | 5004 | 0 | 0 | — |

### Condition: `A2_skydive_rua_full` (9/10 = 90.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 2.0 | 13.7 | 5934 | 0 | 1 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 5.7 | 4430 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 1.0 | 6.5 | 5316 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 6.5 | 5264 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 2.0 | 13.9 | 5915 | 0 | 1 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 0/1 (0%) | 3.0 | 23.9 | 7128 | 0 | 0 | PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 8.0 | 6576 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 1.0 | 5.5 | 4231 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 1.0 | 5.3 | 4166 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 6.7 | 4665 | 0 | 0 | — |

## 5. Failure Diagnostics

- **`A2_skydive_rua_full` | `libero_spatial` task 5 init 0`**: `PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET` (turns=3, wall=23.8s, finish=`success`)
  - Turn 1 [low]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
  - Turn 2 [low]: `execute_trajectory` subgoal=`Transfer ramekin bowl` -> `OK` (completed=['approach', 'descend', 'grasp', 'lift', 'move', 'descend', 'release', 'lift'], aborted=None) 
  - Turn 3 [low]: `finish_task` subgoal=`` -> `FINISH_TASK` (completed=[], aborted=None) The bowl from the ramekin is centered on plate #2. The gripper is open and retracting.

## 6. System Resource Telemetry & Guard Compliance

- **End** (`2026-12-15T10:02:57Z`): 8 GPUs (min util `100.0%`, min VRAM `37.21%`, max VRAM `30748.0 MiB`) | RAM `81.39/1007.05 GiB` (`8.08%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
