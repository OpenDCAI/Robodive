# Skydive-RUA v4 (Streaming) — LIBERO Benchmark & Ablation Report (PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE))

- **Generated (UTC)**: `2026-12-15T13:28:35Z`
- **Perception**: `PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE)` | **Mode**: `benchmark` | **Model**: `openai/gpt-6.2-astra` | **GPUs**: `[0, 1, 2, 3, 4, 5, 6, 7]`

## 1. Headline Metrics: Completion Rate & Completion Time

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Exec / Pause (s) | Avg VLM Turns | Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT / **TTFA (ms)** | **Decode Overlap (ms)** | **Visible Pause (ms)** | Cache Hit | Low/High | Watchdog (Empty/Coll) | Preview Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A2_skydive_rua_full` | 40 | **82.5%** (33/40) | **17.41s** (p50 8.3s) | 2.80s / 14.98s | 2.50 | 610.4 | 4.6 | 6173 | 3580 / **5231** | **1027** (1978/ep) | **5993** (p50 5118) | 64.7% | 77%/23% (77/23) | 4/12 | 1 |

## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)

### Condition: `A2_skydive_rua_full`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **7.39s** | 7.39s | 1.10 | 5874 | 5170 |
| `libero_object` | 10 | **90.0%** (9/10) | **8.15s** | 8.19s | 1.20 | 5851 | 5170 |
| `libero_goal` | 10 | **70.0%** (7/10) | **23.65s** | 18.53s | 3.50 | 7051 | 6677 |
| `libero_10` | 10 | **70.0%** (7/10) | **30.45s** | 17.69s | 4.20 | 5798 | 5657 |
| **OVERALL** | **40** | **82.5% (33/40)** | **17.41s** | **12.16s** | **2.50** | **6173** | **5993** |

## 4. Task-by-Task Breakdown

### Condition: `A2_skydive_rua_full` (33/40 = 82.5%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 7.3 | 5888 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 6.9 | 5198 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 1.0 | 6.4 | 4933 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 6.9 | 5380 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 2.0 | 12.0 | 4861 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 7.1 | 5507 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 6.8 | 5056 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 1.0 | 7.2 | 5284 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 1.0 | 7.3 | 5982 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 6.0 | 3611 | 0 | 0 | — |
| `libero_object` | 0 | pick up the alphabet soup and place it in the basket | 0/1 (0%) | 1.0 | 7.8 | 6216 | 0 | 0 | PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET |
| `libero_object` | 1 | pick up the cream cheese and place it in the basket | 1/1 (100%) | 3.0 | 22.8 | 6932 | 1 | 1 | — |
| `libero_object` | 2 | pick up the salad dressing and place it in the basket | 1/1 (100%) | 1.0 | 5.5 | 3476 | 0 | 0 | — |
| `libero_object` | 3 | pick up the bbq sauce and place it in the basket | 1/1 (100%) | 1.0 | 4.8 | 3400 | 0 | 0 | — |
| `libero_object` | 4 | pick up the ketchup and place it in the basket | 1/1 (100%) | 1.0 | 11.0 | 8833 | 0 | 0 | — |
| `libero_object` | 5 | pick up the tomato sauce and place it in the basket | 1/1 (100%) | 1.0 | 8.5 | 7220 | 0 | 0 | — |
| `libero_object` | 6 | pick up the butter and place it in the basket | 1/1 (100%) | 1.0 | 5.2 | 3689 | 0 | 0 | — |
| `libero_object` | 7 | pick up the milk and place it in the basket | 1/1 (100%) | 1.0 | 5.5 | 4079 | 0 | 0 | — |
| `libero_object` | 8 | pick up the chocolate pudding and place it in the basket | 1/1 (100%) | 1.0 | 5.0 | 3726 | 0 | 0 | — |
| `libero_object` | 9 | pick up the orange juice and place it in the basket | 1/1 (100%) | 1.0 | 5.4 | 4128 | 0 | 0 | — |
| `libero_goal` | 0 | open the middle drawer of the cabinet | 0/1 (0%) | 3.0 | 14.3 | 4376 | 0 | 0 | PREMATURE_FINISH_CALL, NEVER_LIFTED |
| `libero_goal` | 1 | put the bowl on the stove | 1/1 (100%) | 1.0 | 5.6 | 4278 | 0 | 0 | — |
| `libero_goal` | 2 | put the wine bottle on top of the cabinet | 1/1 (100%) | 5.0 | 37.0 | 5951 | 3 | 2 | — |
| `libero_goal` | 3 | open the top drawer and put the bowl inside | 1/1 (100%) | 7.0 | 47.5 | 6202 | 1 | 1 | — |
| `libero_goal` | 4 | put the bowl on top of the cabinet | 1/1 (100%) | 1.0 | 4.7 | 3410 | 0 | 0 | — |
| `libero_goal` | 5 | push the plate to the front of the stove | 0/1 (0%) | 5.0 | 32.1 | 5622 | 1 | 1 | PREMATURE_FINISH_CALL, COLLISION_x1, NO_RELEASE |
| `libero_goal` | 6 | put the cream cheese in the bowl | 1/1 (100%) | 1.0 | 8.0 | 6787 | 0 | 0 | — |
| `libero_goal` | 7 | turn on the stove | 0/1 (0%) | 10.0 | 60.4 | 5574 | 7 | 4 | MAX_TURNS_EXHAUSTED, COLLISION_x4, RELEASED_GOAL_NOT_MET |
| `libero_goal` | 8 | put the bowl on the plate | 1/1 (100%) | 1.0 | 22.4 | 21273 | 0 | 0 | — |
| `libero_goal` | 9 | put the wine bottle on the rack | 1/1 (100%) | 1.0 | 4.5 | 3296 | 0 | 0 | — |
| `libero_10` | 0 | put both the alphabet soup and the tomato sauce in the basket | 1/1 (100%) | 2.0 | 12.9 | 5241 | 0 | 0 | — |
| `libero_10` | 1 | put both the cream cheese box and the butter in the basket | 1/1 (100%) | 6.0 | 44.0 | 6461 | 1 | 2 | — |
| `libero_10` | 2 | turn on the stove and put the moka pot on it | 1/1 (100%) | 3.0 | 18.3 | 5372 | 0 | 0 | — |
| `libero_10` | 3 | put the black bowl in the bottom drawer of the cabinet and close it | 0/1 (0%) | 10.0 | 63.7 | 5333 | 2 | 2 | MAX_TURNS_EXHAUSTED, COLLISION_x2, RELEASED_GOAL_NOT_MET |
| `libero_10` | 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 1/1 (100%) | 2.0 | 8.9 | 3194 | 0 | 0 | — |
| `libero_10` | 5 | pick up the book and place it in the back compartment of the caddy | 0/1 (0%) | 3.0 | 16.0 | 5000 | 0 | 0 | PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET |
| `libero_10` | 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 1/1 (100%) | 2.0 | 13.7 | 5760 | 0 | 0 | — |
| `libero_10` | 7 | put both the alphabet soup and the cream cheese box in the basket | 1/1 (100%) | 2.0 | 11.9 | 4946 | 0 | 0 | — |
| `libero_10` | 8 | put both moka pots on the stove | 1/1 (100%) | 2.0 | 14.2 | 5768 | 0 | 0 | — |
| `libero_10` | 9 | put the yellow and white mug in the microwave and close it | 0/1 (0%) | 10.0 | 100.9 | 9493 | 7 | 3 | MAX_TURNS_EXHAUSTED, COLLISION_x3, PREVIEW_REJECT_x1, NO_RELEASE |

## 5. Failure Diagnostics

- **`A2_skydive_rua_full` | `libero_10` task 3 init 0`**: `MAX_TURNS_EXHAUSTED, COLLISION_x2, RELEASED_GOAL_NOT_MET` (turns=10, wall=63.7s, finish=`max_turns_reached`)
  - Turn 8 [high]: `execute_trajectory` subgoal=`Clear stalled contact` -> `OK` (completed=['move', 'lift'], aborted=None) 
  - Turn 9 [low]: `execute_trajectory` subgoal=`Advance bottom drawer` -> `OK` (completed=['approach', 'descend', 'push'], aborted=None) 
  - Turn 10 [low]: `execute_trajectory` subgoal=`Push bottom drawer` -> `EARLY_STOP_TIMEOUT` (completed=[], aborted=push) Phase 'push' timed out without convergence (tcp_arrived=False, rem_dist=0.051m, grip_actuate_s=0.00s, grip_stable_s=4.45s)
- **`A2_skydive_rua_full` | `libero_10` task 5 init 0`**: `PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET` (turns=3, wall=16.0s, finish=`success`)
  - Turn 1 [low]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
  - Turn 2 [low]: `execute_trajectory` subgoal=`Deposit book in back` -> `OK` (completed=['approach', 'descend', 'grasp', 'lift', 'move', 'descend', 'release', 'lift'], aborted=None) 
  - Turn 3 [low]: `finish_task` subgoal=`` -> `FINISH_TASK` (completed=[], aborted=None) The book is visible in the caddyâs back compartment, and the gripper is open and clear after release.
- **`A2_skydive_rua_full` | `libero_10` task 9 init 0`**: `MAX_TURNS_EXHAUSTED, COLLISION_x3, PREVIEW_REJECT_x1, NO_RELEASE` (turns=10, wall=100.9s, finish=`max_turns_reached`)
  - Turn 8 [high]: `execute_trajectory` subgoal=`` -> `EARLY_STOP_TIMEOUT` (completed=[], aborted=approach) Phase 'approach' timed out without convergence (tcp_arrived=False, rem_dist=0.361m, grip_actuate_s=0.00s, grip_stable_s=4.45s)
  - Turn 9 [high]: `execute_trajectory` subgoal=`Inspect occluded mug` -> `EARLY_STOP_TIMEOUT` (completed=[], aborted=approach) Phase 'approach' timed out without convergence (tcp_arrived=False, rem_dist=0.401m, grip_actuate_s=0.00s, grip_stable_s=4.45s)
  - Turn 10 [high]: `execute_trajectory` subgoal=`` -> `PREVIEW_REJECTED` (completed=[], aborted=lift) Phase 0 (lift): IK unreachable at [0.035, 0.142, 0.253] (residual=0.051m).
- **`A2_skydive_rua_full` | `libero_goal` task 0 init 0`**: `PREMATURE_FINISH_CALL, NEVER_LIFTED` (turns=3, wall=14.3s, finish=`success`)
  - Turn 1 [low]: `execute_trajectory` subgoal=`Pull middle drawer` -> `OK` (completed=['approach', 'descend', 'align', 'grasp', 'move'], aborted=None) 
  - Turn 2 [low]: `execute_trajectory` subgoal=`Extend middle drawer` -> `OK` (completed=['move'], aborted=None) 
  - Turn 3 [low]: `finish_task` subgoal=`` -> `FINISH_TASK` (completed=[], aborted=None) The middle drawer visibly projects from the cabinet, and the measured outward displacement confirms it is open.
- **`A2_skydive_rua_full` | `libero_goal` task 5 init 0`**: `PREMATURE_FINISH_CALL, COLLISION_x1, NO_RELEASE` (turns=5, wall=32.1s, finish=`success`)
  - Turn 3 [low]: `execute_trajectory` subgoal=`Push toward stove frontage` -> `OK` (completed=['approach', 'descend', 'push', 'lift'], aborted=None) 
  - Turn 4 [low]: `execute_trajectory` subgoal=`Push toward stove` -> `OK` (completed=['approach', 'descend', 'push', 'lift'], aborted=None) 
  - Turn 5 [low]: `finish_task` subgoal=`` -> `FINISH_TASK` (completed=[], aborted=None) Plate #2 moved 0.148 m toward stove #4 and is aligned in front of its handle. The gripper is open and clear.
- **`A2_skydive_rua_full` | `libero_goal` task 7 init 0`**: `MAX_TURNS_EXHAUSTED, COLLISION_x4, RELEASED_GOAL_NOT_MET` (turns=10, wall=60.3s, finish=`max_turns_reached`)
  - Turn 8 [high]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
  - Turn 9 [high]: `execute_trajectory` subgoal=`Turn burner knob` -> `OK` (completed=['approach', 'descend', 'grasp', 'align'], aborted=None) 
  - Turn 10 [low]: `execute_trajectory` subgoal=`Inspect burner control` -> `OK` (completed=['release', 'lift', 'move'], aborted=None) 
- **`A2_skydive_rua_full` | `libero_object` task 0 init 0`**: `PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET` (turns=1, wall=7.8s, finish=`end_after_macro`)
  - Turn 1 [low]: `execute_trajectory` subgoal=`Basket alphabet soup` -> `OK` (completed=['approach', 'descend', 'grasp', 'lift', 'move', 'descend', 'release', 'lift'], aborted=None) 

## 6. System Resource Telemetry & Guard Compliance

- **Start** (`2026-12-15T13:24:02Z`): 8 GPUs (min util `100.0%`, min VRAM `38.73%`, max VRAM `31728.0 MiB`) | RAM `81.35/1007.05 GiB` (`8.08%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
- **End** (`2026-12-15T13:28:35Z`): 8 GPUs (min util `100.0%`, min VRAM `38.73%`, max VRAM `31728.0 MiB`) | RAM `81.42/1007.05 GiB` (`8.08%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
