# Skydive-RUA v3 — LIBERO Benchmark & Ablation Report (PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE))

- **Generated (UTC)**: `2026-12-15T10:12:40Z`
- **Perception**: `PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE)` | **Mode**: `benchmark` | **Model**: `openai/gpt-6.2-astra` | **GPUs**: `[0, 1, 2, 3, 4, 5, 6, 7]`

## 1. Headline Metrics: Completion Rate & Completion Time

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Exec / Pause (s) | Avg VLM Turns | Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT (ms) | Lookahead Hidden (ms) | **Visible Pause (ms)** | Cache Hit | Min/Low/High | Watchdog (Empty/Coll) | Preview Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A2_skydive_rua_full` | 40 | **90.0%** (36/40) | **16.62s** (p50 7.9s) | 1.56s / 14.75s | 2.38 | 294.8 | 4.9 | 5934 | 3134 | 2 (used: 33) | **6211** (p50 5908) | 74.0% | 0%/63%/37% (0/60/35) | 16/22 | 0 |

## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)

### Condition: `A2_skydive_rua_full`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **8.20s** | 8.20s | 1.10 | 5756 | 6081 |
| `libero_object` | 10 | **100.0%** (10/10) | **13.15s** | 13.15s | 1.80 | 6123 | 6400 |
| `libero_goal` | 10 | **90.0%** (9/10) | **16.20s** | 11.47s | 2.50 | 5333 | 5617 |
| `libero_10` | 10 | **70.0%** (7/10) | **28.93s** | 18.93s | 4.10 | 6181 | 6460 |
| **OVERALL** | **40** | **90.0% (36/40)** | **16.62s** | **12.48s** | **2.38** | **5934** | **6211** |

## 4. Task-by-Task Breakdown

### Condition: `A2_skydive_rua_full` (36/40 = 90.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 6.8 | 5670 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 6.7 | 5457 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 1.0 | 6.6 | 5365 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 7.0 | 5766 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 9.8 | 8369 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 8.4 | 6801 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 2.0 | 14.4 | 5923 | 0 | 1 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 1.0 | 7.1 | 5452 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 1.0 | 6.6 | 5509 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 8.5 | 6496 | 0 | 0 | — |
| `libero_object` | 0 | pick up the alphabet soup and place it in the basket | 1/1 (100%) | 1.0 | 7.8 | 6322 | 0 | 0 | — |
| `libero_object` | 1 | pick up the cream cheese and place it in the basket | 1/1 (100%) | 1.0 | 6.1 | 4782 | 0 | 0 | — |
| `libero_object` | 2 | pick up the salad dressing and place it in the basket | 1/1 (100%) | 1.0 | 7.4 | 6385 | 0 | 0 | — |
| `libero_object` | 3 | pick up the bbq sauce and place it in the basket | 1/1 (100%) | 1.0 | 7.2 | 6131 | 0 | 0 | — |
| `libero_object` | 4 | pick up the ketchup and place it in the basket | 1/1 (100%) | 1.0 | 7.7 | 6384 | 0 | 0 | — |
| `libero_object` | 5 | pick up the tomato sauce and place it in the basket | 1/1 (100%) | 1.0 | 6.1 | 4760 | 0 | 0 | — |
| `libero_object` | 6 | pick up the butter and place it in the basket | 1/1 (100%) | 1.0 | 9.7 | 8296 | 0 | 0 | — |
| `libero_object` | 7 | pick up the milk and place it in the basket | 1/1 (100%) | 5.0 | 33.9 | 5961 | 3 | 4 | — |
| `libero_object` | 8 | pick up the chocolate pudding and place it in the basket | 1/1 (100%) | 1.0 | 10.0 | 8441 | 0 | 0 | — |
| `libero_object` | 9 | pick up the orange juice and place it in the basket | 1/1 (100%) | 5.0 | 35.6 | 6536 | 3 | 4 | — |
| `libero_goal` | 0 | open the middle drawer of the cabinet | 1/1 (100%) | 1.0 | 6.4 | 5793 | 0 | 0 | — |
| `libero_goal` | 1 | put the bowl on the stove | 1/1 (100%) | 1.0 | 6.5 | 5587 | 0 | 0 | — |
| `libero_goal` | 2 | put the wine bottle on top of the cabinet | 1/1 (100%) | 1.0 | 6.4 | 5434 | 0 | 0 | — |
| `libero_goal` | 3 | open the top drawer and put the bowl inside | 1/1 (100%) | 5.0 | 44.7 | 8287 | 3 | 3 | — |
| `libero_goal` | 4 | put the bowl on top of the cabinet | 1/1 (100%) | 1.0 | 5.5 | 4519 | 0 | 0 | — |
| `libero_goal` | 5 | push the plate to the front of the stove | 0/1 (0%) | 10.0 | 58.8 | 5407 | 5 | 4 | MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x4, RELEASED_GOAL_NOT_MET |
| `libero_goal` | 6 | put the cream cheese in the bowl | 1/1 (100%) | 1.0 | 8.6 | 7305 | 0 | 0 | — |
| `libero_goal` | 7 | turn on the stove | 1/1 (100%) | 2.0 | 7.9 | 3561 | 0 | 0 | — |
| `libero_goal` | 8 | put the bowl on the plate | 1/1 (100%) | 1.0 | 6.3 | 5404 | 0 | 0 | — |
| `libero_goal` | 9 | put the wine bottle on the rack | 1/1 (100%) | 2.0 | 11.0 | 4870 | 0 | 0 | — |
| `libero_10` | 0 | put both the alphabet soup and the tomato sauce in the basket | 0/1 (0%) | 2.0 | 12.7 | 5076 | 0 | 0 | PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET |
| `libero_10` | 1 | put both the cream cheese box and the butter in the basket | 0/1 (0%) | 10.0 | 72.1 | 6896 | 8 | 10 | MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x1, COLLISION_x9, NO_RELEASE |
| `libero_10` | 2 | turn on the stove and put the moka pot on it | 1/1 (100%) | 10.0 | 59.8 | 5258 | 4 | 5 | — |
| `libero_10` | 3 | put the black bowl in the bottom drawer of the cabinet and close it | 1/1 (100%) | 3.0 | 30.7 | 9342 | 2 | 2 | — |
| `libero_10` | 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 1/1 (100%) | 1.0 | 9.2 | 7585 | 0 | 0 | — |
| `libero_10` | 5 | pick up the book and place it in the back compartment of the caddy | 1/1 (100%) | 2.0 | 8.0 | 3633 | 0 | 0 | — |
| `libero_10` | 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 1/1 (100%) | 1.0 | 7.6 | 6320 | 0 | 0 | — |
| `libero_10` | 7 | put both the alphabet soup and the cream cheese box in the basket | 1/1 (100%) | 1.0 | 10.0 | 8117 | 0 | 0 | — |
| `libero_10` | 8 | put both moka pots on the stove | 1/1 (100%) | 1.0 | 7.2 | 5533 | 0 | 0 | — |
| `libero_10` | 9 | put the yellow and white mug in the microwave and close it | 0/1 (0%) | 10.0 | 71.9 | 6840 | 7 | 5 | MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x1, COLLISION_x4, NO_RELEASE |

## 5. Failure Diagnostics

- **`A2_skydive_rua_full` | `libero_10` task 0 init 0`**: `PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET` (turns=2, wall=12.7s, finish=`success`)
  - Turn 1 [low]: `execute_trajectory` subgoal=`Basket both cans` -> `OK` (completed=['approach', 'descend', 'grasp', 'lift', 'move', 'descend', 'release', 'lift', 'approach', 'descend', 'grasp', 'lift', 'move', 'descend', 'release', 'lift'], aborted=None) 
  - Turn 2 [low]: `finish_task` subgoal=`` -> `FINISH_TASK` (completed=[], aborted=None) Both cans are visible inside the basket. The gripper is open and retracting after release.
- **`A2_skydive_rua_full` | `libero_10` task 1 init 0`**: `MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x1, COLLISION_x9, NO_RELEASE` (turns=10, wall=72.1s, finish=`max_turns_reached`)
  - Turn 8 [high]: `execute_trajectory` subgoal=`Basket the butter` -> `EARLY_STOP_COLLISION` (completed=[], aborted=lift) pos_err=0.102m, stall_ticks=5, force_spike=False
  - Turn 9 [high]: `execute_trajectory` subgoal=`Basket the butter` -> `EARLY_STOP_COLLISION` (completed=['lift'], aborted=lift) pos_err=0.104m, stall_ticks=5, force_spike=False
  - Turn 10 [high]: `execute_trajectory` subgoal=`Basket the butter` -> `EARLY_STOP_COLLISION` (completed=[], aborted=approach) pos_err=0.100m, stall_ticks=5, force_spike=False
- **`A2_skydive_rua_full` | `libero_10` task 9 init 0`**: `MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x1, COLLISION_x4, NO_RELEASE` (turns=10, wall=71.9s, finish=`max_turns_reached`)
  - Turn 8 [high]: `execute_trajectory` subgoal=`Insert yellow white mug` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0025m (< 0.0030m threshold)
  - Turn 9 [high]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
  - Turn 10 [high]: `execute_trajectory` subgoal=`Insert mug into microwave` -> `EARLY_STOP_COLLISION` (completed=['approach', 'descend', 'grasp', 'lift', 'move'], aborted=descend) pos_err=0.071m, stall_ticks=5, force_spike=False
- **`A2_skydive_rua_full` | `libero_goal` task 5 init 0`**: `MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x4, RELEASED_GOAL_NOT_MET` (turns=10, wall=58.8s, finish=`max_turns_reached`)
  - Turn 8 [high]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
  - Turn 9 [high]: `execute_trajectory` subgoal=`Relocate plate before stove` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0017m (< 0.0030m threshold)
  - Turn 10 [high]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 

## 6. System Resource Telemetry & Guard Compliance

- **Start** (`2026-12-15T10:08:15Z`): 8 GPUs (min util `100.0%`, min VRAM `37.21%`, max VRAM `30748.0 MiB`) | RAM `79.97/1007.05 GiB` (`7.94%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
- **End** (`2026-12-15T10:12:40Z`): 8 GPUs (min util `100.0%`, min VRAM `37.21%`, max VRAM `30748.0 MiB`) | RAM `79.97/1007.05 GiB` (`7.94%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
