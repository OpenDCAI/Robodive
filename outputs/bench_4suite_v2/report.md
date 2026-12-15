# Skydive-RUA — LIBERO Benchmark & Ablation Report

- **Generated (UTC)**: `2026-12-15T08:14:15Z`
- **Mode**: `benchmark` | **Model**: `openai/gpt-6.2-astra` | **Output Dir**: `outputs/bench_4suite_v2`

## 1. Headline Metrics: Completion Rate & Completion Time

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT (ms) | Lookahead Hidden (ms) | **Visible Pause (ms)** | Cache Hit | Low / High | Watchdog (Empty/Coll) | Preview Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A2_skydive_rua_full` | 40 | **80.0%** (32/40) | **63.95s** (p50 16.9s) | 24.03s | 5.67 | 14.8 | 5.9 | 8309 | 3587 | 10 (used: 732) | **8320** (p50 7675) | 69.7% | 29%/71% (65/162) | 69/102 | 2 |

## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)

### Condition: `A2_skydive_rua_full`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **90.0%** (9/10) | **45.40s** | 14.91s | 3.40 | 7765 | 7825 |
| `libero_object` | 10 | **90.0%** (9/10) | **27.22s** | 25.06s | 2.50 | 7340 | 7355 |
| `libero_goal` | 10 | **90.0%** (9/10) | **33.11s** | 27.93s | 3.00 | 7245 | 7232 |
| `libero_10` | 10 | **50.0%** (5/10) | **150.05s** | 31.56s | 13.80 | 7603 | 7618 |
| **OVERALL** | **40** | **80.0% (32/40)** | **63.95s** | **24.03s** | **5.67** | **8309** | **8320** |

## 4. Task-by-Task Breakdown

### Condition: `A2_skydive_rua_full` (32/40 = 80.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 19.4 | 13425 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 14.3 | 7178 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 1.0 | 13.5 | 7064 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 14.1 | 6128 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 0/1 (0%) | 25.0 | 319.8 | 9664 | 21 | 21 | MAX_TURNS_EXHAUSTED, COLLISION_x21, PREVIEW_REJECT_x1, NO_RELEASE |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 11.8 | 6249 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 14.1 | 7208 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 1.0 | 17.9 | 6972 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 1.0 | 11.0 | 5098 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 18.0 | 9262 | 0 | 0 | — |
| `libero_object` | 0 | pick up the alphabet soup and place it in the basket | 1/1 (100%) | 1.0 | 16.0 | 10379 | 0 | 0 | — |
| `libero_object` | 1 | pick up the cream cheese and place it in the basket | 1/1 (100%) | 1.0 | 10.9 | 5943 | 0 | 0 | — |
| `libero_object` | 2 | pick up the salad dressing and place it in the basket | 0/1 (0%) | 5.0 | 46.6 | 6836 | 3 | 3 | PREMATURE_FINISH_CALL, EMPTY_GRASP_x1, COLLISION_x2, RELEASED_GOAL_NOT_MET |
| `libero_object` | 3 | pick up the bbq sauce and place it in the basket | 1/1 (100%) | 1.0 | 13.2 | 7886 | 0 | 0 | — |
| `libero_object` | 4 | pick up the ketchup and place it in the basket | 1/1 (100%) | 12.0 | 121.0 | 7557 | 10 | 10 | — |
| `libero_object` | 5 | pick up the tomato sauce and place it in the basket | 1/1 (100%) | 1.0 | 14.1 | 6760 | 0 | 0 | — |
| `libero_object` | 6 | pick up the butter and place it in the basket | 1/1 (100%) | 1.0 | 12.8 | 7868 | 0 | 0 | — |
| `libero_object` | 7 | pick up the milk and place it in the basket | 1/1 (100%) | 1.0 | 11.3 | 5433 | 0 | 0 | — |
| `libero_object` | 8 | pick up the chocolate pudding and place it in the basket | 1/1 (100%) | 1.0 | 12.8 | 6528 | 0 | 0 | — |
| `libero_object` | 9 | pick up the orange juice and place it in the basket | 1/1 (100%) | 1.0 | 13.5 | 8361 | 0 | 0 | — |
| `libero_goal` | 0 | open the middle drawer of the cabinet | 1/1 (100%) | 1.0 | 9.8 | 7270 | 0 | 0 | — |
| `libero_goal` | 1 | put the bowl on the stove | 1/1 (100%) | 1.0 | 10.3 | 6019 | 0 | 0 | — |
| `libero_goal` | 2 | put the wine bottle on top of the cabinet | 1/1 (100%) | 8.0 | 90.8 | 7955 | 7 | 7 | — |
| `libero_goal` | 3 | open the top drawer and put the bowl inside | 1/1 (100%) | 5.0 | 50.9 | 6864 | 2 | 2 | — |
| `libero_goal` | 4 | put the bowl on top of the cabinet | 1/1 (100%) | 1.0 | 11.4 | 7286 | 0 | 0 | — |
| `libero_goal` | 5 | push the plate to the front of the stove | 0/1 (0%) | 7.0 | 79.8 | 8997 | 4 | 4 | PREMATURE_FINISH_CALL, EMPTY_GRASP_x1, COLLISION_x3, PREVIEW_REJECT_x1, NO_RELEASE |
| `libero_goal` | 6 | put the cream cheese in the bowl | 1/1 (100%) | 1.0 | 11.7 | 6898 | 0 | 0 | — |
| `libero_goal` | 7 | turn on the stove | 1/1 (100%) | 1.0 | 9.5 | 6138 | 0 | 0 | — |
| `libero_goal` | 8 | put the bowl on the plate | 1/1 (100%) | 1.0 | 10.9 | 6939 | 0 | 0 | — |
| `libero_goal` | 9 | put the wine bottle on the rack | 1/1 (100%) | 4.0 | 46.0 | 7954 | 3 | 3 | — |
| `libero_10` | 0 | put both the alphabet soup and the tomato sauce in the basket | 1/1 (100%) | 2.0 | 26.8 | 7114 | 0 | 0 | — |
| `libero_10` | 1 | put both the cream cheese box and the butter in the basket | 1/1 (100%) | 5.0 | 68.6 | 7445 | 2 | 2 | — |
| `libero_10` | 2 | turn on the stove and put the moka pot on it | 0/1 (0%) | 25.0 | 231.3 | 7574 | 23 | 24 | MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x21, COLLISION_x3, RELEASED_GOAL_NOT_MET |
| `libero_10` | 3 | put the black bowl in the bottom drawer of the cabinet and close it | 0/1 (0%) | 25.0 | 249.7 | 8089 | 23 | 24 | MAX_TURNS_EXHAUSTED, COLLISION_x24, RELEASED_GOAL_NOT_MET |
| `libero_10` | 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 1/1 (100%) | 2.0 | 22.0 | 6563 | 0 | 0 | — |
| `libero_10` | 5 | pick up the book and place it in the back compartment of the caddy | 0/1 (0%) | 25.0 | 236.7 | 7039 | 22 | 23 | MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x20, COLLISION_x3, NO_RELEASE |
| `libero_10` | 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 1/1 (100%) | 2.0 | 20.4 | 6565 | 0 | 0 | — |
| `libero_10` | 7 | put both the alphabet soup and the cream cheese box in the basket | 1/1 (100%) | 2.0 | 20.0 | 5606 | 0 | 0 | — |
| `libero_10` | 8 | put both moka pots on the stove | 0/1 (0%) | 25.0 | 247.8 | 7829 | 19 | 23 | MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x19, COLLISION_x4, NO_RELEASE |
| `libero_10` | 9 | put the yellow and white mug in the microwave and close it | 0/1 (0%) | 25.0 | 377.3 | 12354 | 23 | 25 | MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x5, COLLISION_x20, NO_RELEASE |

## 5. Failure Diagnostics

- **`A2_skydive_rua_full` | `libero_10` task 2 init 0`**: `MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x21, COLLISION_x3, RELEASED_GOAL_NOT_MET` (turns=25, wall=231.3s, finish=`max_turns_reached`)
  - Turn 23 [high]: `execute_trajectory` subgoal=`Place moka pot on stove` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0017m (< 0.0030m threshold)
  - Turn 24 [high]: `execute_trajectory` subgoal=`Place moka pot on burner` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0017m (< 0.0030m threshold)
  - Turn 25 [high]: `execute_trajectory` subgoal=`Retry pot grasp and placement` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0018m (< 0.0030m threshold)
- **`A2_skydive_rua_full` | `libero_10` task 3 init 0`**: `MAX_TURNS_EXHAUSTED, COLLISION_x24, RELEASED_GOAL_NOT_MET` (turns=25, wall=249.7s, finish=`max_turns_reached`)
  - Turn 23 [high]: `execute_trajectory` subgoal=`Close bowl-filled bottom drawer` -> `EARLY_STOP_COLLISION` (completed=['lift', 'move'], aborted=descend) pos_err=0.031m, force_spike=False
  - Turn 24 [high]: `execute_trajectory` subgoal=`Close loaded bottom drawer` -> `EARLY_STOP_COLLISION` (completed=['lift', 'move'], aborted=descend) pos_err=0.035m, force_spike=False
  - Turn 25 [high]: `execute_trajectory` subgoal=`Close loaded bottom drawer` -> `EARLY_STOP_COLLISION` (completed=['lift', 'move'], aborted=descend) pos_err=0.030m, force_spike=False
- **`A2_skydive_rua_full` | `libero_10` task 5 init 0`**: `MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x20, COLLISION_x3, NO_RELEASE` (turns=25, wall=236.7s, finish=`max_turns_reached`)
  - Turn 23 [high]: `execute_trajectory` subgoal=`Place book in back compartment` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0010m (< 0.0030m threshold)
  - Turn 24 [high]: `execute_trajectory` subgoal=`Place book in back compartment` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0010m (< 0.0030m threshold)
  - Turn 25 [high]: `execute_trajectory` subgoal=`Retry book into back compartment` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0010m (< 0.0030m threshold)
- **`A2_skydive_rua_full` | `libero_10` task 8 init 0`**: `MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x19, COLLISION_x4, NO_RELEASE` (turns=25, wall=247.8s, finish=`max_turns_reached`)
  - Turn 23 [high]: `execute_trajectory` subgoal=`Place pot 2 on stove` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0010m (< 0.0030m threshold)
  - Turn 24 [high]: `execute_trajectory` subgoal=`Place pot 2 on stove` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0012m (< 0.0030m threshold)
  - Turn 25 [high]: `execute_trajectory` subgoal=`Place pot 2 on stove` -> `EARLY_STOP_EMPTY_GRASP` (completed=['approach', 'descend', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0010m (< 0.0030m threshold)
- **`A2_skydive_rua_full` | `libero_10` task 9 init 0`**: `MAX_TURNS_EXHAUSTED, EMPTY_GRASP_x5, COLLISION_x20, NO_RELEASE` (turns=25, wall=377.3s, finish=`max_turns_reached`)
  - Turn 23 [high]: `execute_trajectory` subgoal=`Draw mug clear of wall` -> `EARLY_STOP_COLLISION` (completed=['lift', 'approach'], aborted=descend) pos_err=0.026m, force_spike=False
  - Turn 24 [high]: `execute_trajectory` subgoal=`Recover and grasp mug rim` -> `EARLY_STOP_COLLISION` (completed=['lift', 'approach'], aborted=descend) pos_err=0.035m, force_spike=False
  - Turn 25 [high]: `execute_trajectory` subgoal=`Recover clearance and grasp mug` -> `EARLY_STOP_COLLISION` (completed=['lift', 'approach', 'descend'], aborted=align) pos_err=0.031m, force_spike=False
- **`A2_skydive_rua_full` | `libero_goal` task 5 init 0`**: `PREMATURE_FINISH_CALL, EMPTY_GRASP_x1, COLLISION_x3, PREVIEW_REJECT_x1, NO_RELEASE` (turns=7, wall=79.8s, finish=`success`)
  - Turn 5 [high]: `execute_trajectory` subgoal=`Push plate into stove alignment` -> `OK` (completed=['lift', 'approach', 'descend', 'push', 'lift'], aborted=None) 
  - Turn 6 [low]: `execute_trajectory` subgoal=`Push aligned plate toward stove` -> `PREVIEW_REJECTED` (completed=[], aborted=None) Phase 1 (descend): IK unreachable at [0.804, 0.235, 0.015] (residual=0.042m).
  - Turn 7 [low]: `finish_task` subgoal=`` -> `FINISH_TASK` (completed=[], aborted=None) The plate is visibly in front of the stove, and the open gripper is lifted clear.
- **`A2_skydive_rua_full` | `libero_object` task 2 init 0`**: `PREMATURE_FINISH_CALL, EMPTY_GRASP_x1, COLLISION_x2, RELEASED_GOAL_NOT_MET` (turns=5, wall=46.6s, finish=`success`)
  - Turn 3 [high]: `execute_trajectory` subgoal=`Side-approach dressing after clearance lift` -> `EARLY_STOP_EMPTY_GRASP` (completed=['lift', 'approach', 'descend', 'align', 'grasp'], aborted=lift) expect_holding=true but gripper closed to 0.0026m (< 0.0030m threshold)
  - Turn 4 [high]: `execute_trajectory` subgoal=`Place dressing in basket` -> `OK` (completed=['approach', 'descend', 'grasp', 'lift', 'move', 'descend', 'release', 'lift'], aborted=None) 
  - Turn 5 [low]: `finish_task` subgoal=`` -> `FINISH_TASK` (completed=[], aborted=None) Dressing is visible within the basket, and the open gripper is lifted clear.
- **`A2_skydive_rua_full` | `libero_spatial` task 4 init 0`**: `MAX_TURNS_EXHAUSTED, COLLISION_x21, PREVIEW_REJECT_x1, NO_RELEASE` (turns=25, wall=319.8s, finish=`max_turns_reached`)
  - Turn 23 [low]: `execute_trajectory` subgoal=`Transfer drawer bowl to plate` -> `EARLY_STOP_COLLISION` (completed=[], aborted=approach) pos_err=0.033m, force_spike=False
  - Turn 24 [high]: `execute_trajectory` subgoal=`Clear drawer and realign above rim` -> `OK` (completed=['lift', 'align', 'approach'], aborted=None) 
  - Turn 25 [low]: `execute_trajectory` subgoal=`Transfer drawer bowl to plate` -> `EARLY_STOP_COLLISION` (completed=[], aborted=descend) pos_err=0.033m, force_spike=False

## 6. Host Resource Health & Compliance

- **Start** (`2026-12-15T07:58:19Z` on `a800-80gb-node`, user `root`): GPU0 `100.0%` util / `26691.0/81920.0 MiB` (32.58%) | RAM `498.31/1007.05 GiB` (`49.48%`) | `/dev/shm` `429.56 MiB` (`5.63%` of cap) | Compliant: `True`
- **End** (`2026-12-15T08:14:15Z` on `a800-80gb-node`, user `root`): GPU0 `100.0%` util / `26691.0/81920.0 MiB` (32.58%) | RAM `501.58/1007.05 GiB` (`49.81%`) | `/dev/shm` `429.56 MiB` (`5.63%` of cap) | Compliant: `True`
