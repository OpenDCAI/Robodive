# Skydive-RUA v4 (Streaming) — LIBERO Benchmark & Ablation Report (PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE))

- **Generated (UTC)**: `2026-12-15T13:03:25Z`
- **Perception**: `PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE)` | **Mode**: `ablation` | **Model**: `openai/gpt-6.2-astra` | **GPUs**: `[0, 1, 2, 3, 4, 5, 6, 7]`

## 1. Headline Metrics: Completion Rate & Completion Time

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Exec / Pause (s) | Avg VLM Turns | Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT / **TTFA (ms)** | **Decode Overlap (ms)** | **Visible Pause (ms)** | Cache Hit | Low/High | Watchdog (Empty/Coll) | Preview Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_single_move_legacy` | 10 | **40.0%** (4/10) | **55.03s** (p50 56.4s) | 1.77s / 51.20s | 11.40 | 621.2 | 0.0 | 3870 | 2835 / **3986** | **0** (0/ep) | **4491** (p50 4383) | 65.5% | 100%/0% (114/0) | 0/0 | 0 |
| `B0_turn_batch` | 10 | **90.0%** (9/10) | **7.20s** (p50 7.1s) | 1.59s / 5.51s | 1.00 | 603.7 | 4.0 | 4900 | 3002 / **4904** | **0** (0/ep) | **5508** (p50 5449) | 90.8% | 100%/0% (10/0) | 0/0 | 0 |
| `B1_skydive_v4_streaming` | 10 | **100.0%** (10/10) | **5.97s** (p50 5.5s) | 1.85s / 4.29s | 1.00 | 606.3 | 5.3 | 5057 | 3102 / **3413** | **1368** (1368/ep) | **4295** (p50 3752) | 91.0% | 100%/0% (10/0) | 0/0 | 0 |

## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)

### Condition: `A0_single_move_legacy`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **40.0%** (4/10) | **55.03s** | 53.11s | 11.40 | 3863 | 4488 |
| **OVERALL** | **10** | **40.0% (4/10)** | **55.03s** | **53.11s** | **11.40** | **3870** | **4491** |

### Condition: `B0_turn_batch`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **90.0%** (9/10) | **7.20s** | 7.17s | 1.00 | 4900 | 5508 |
| **OVERALL** | **10** | **90.0% (9/10)** | **7.20s** | **7.17s** | **1.00** | **4900** | **5508** |

### Condition: `B1_skydive_v4_streaming`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **5.97s** | 5.97s | 1.00 | 5057 | 4295 |
| **OVERALL** | **10** | **100.0% (10/10)** | **5.97s** | **5.97s** | **1.00** | **5057** | **4295** |

## 3. Controlled Matched Ablation (`N = 10` Identical Init States, Baseline=`A0_single_move_legacy`)

| Condition | **Completion Rate** | **Completion Time (s)** | **Speedup vs Base** | Avg Turns | **Turn Reduction** | VLM Wall (ms) | **TTFA (ms)** | **Decode Overlap (ms)** | Visible Pause (ms) | Cache Hit | Watchdog Recoveries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_single_move_legacy` | **40.0%** (4/10) | **55.03s** | **1.00x** | 11.40 | **1.00x** | 3870 | **3986** | **0** | **4491** | 65.5% | 0/0 |
| `B0_turn_batch` | **90.0%** (9/10) | **7.20s** | **7.64x** | 1.00 | **11.40x** | 4900 | **4904** | **0** | **5508** | 90.8% | 0/0 |
| `B1_skydive_v4_streaming` | **100.0%** (10/10) | **5.97s** | **9.22x** | 1.00 | **11.40x** | 5057 | **3413** | **1368** | **4295** | 91.0% | 0/0 |

## 4. Task-by-Task Breakdown

### Condition: `A0_single_move_legacy` (4/10 = 40.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 9.0 | 41.8 | 4357 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 12.0 | 63.1 | 4924 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 0/1 (0%) | 12.0 | 54.9 | 4300 | 0 | 0 | MAX_TURNS_EXHAUSTED, NEVER_LIFTED |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 0/1 (0%) | 12.0 | 64.3 | 4985 | 0 | 0 | MAX_TURNS_EXHAUSTED, NO_RELEASE |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 9.0 | 44.1 | 4512 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 12.0 | 63.6 | 4957 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 0/1 (0%) | 12.0 | 56.7 | 4382 | 0 | 0 | MAX_TURNS_EXHAUSTED, RELEASED_GOAL_NOT_MET |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 0/1 (0%) | 12.0 | 59.8 | 4541 | 0 | 0 | MAX_TURNS_EXHAUSTED, NO_RELEASE |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 0/1 (0%) | 12.0 | 46.0 | 3518 | 0 | 0 | MAX_TURNS_EXHAUSTED, NEVER_LIFTED |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 0/1 (0%) | 12.0 | 56.1 | 4406 | 0 | 0 | MAX_TURNS_EXHAUSTED, NO_RELEASE |

### Condition: `B0_turn_batch` (9/10 = 90.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 7.9 | 6660 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 6.5 | 4906 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 1.0 | 5.9 | 4598 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 7.0 | 5680 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 9.2 | 6217 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 0/1 (0%) | 1.0 | 7.5 | 5669 | 0 | 0 | PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 6.3 | 4769 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 1.0 | 8.4 | 6576 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 1.0 | 6.0 | 4770 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 7.2 | 5228 | 0 | 0 | — |

### Condition: `B1_skydive_v4_streaming` (10/10 = 100.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 4.9 | 3589 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 5.9 | 4327 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 1.0 | 6.2 | 4936 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 4.5 | 3153 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 9.3 | 6010 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 7.9 | 6452 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 5.1 | 3543 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 1.0 | 5.2 | 3434 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 1.0 | 4.9 | 3624 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 5.8 | 3881 | 0 | 0 | — |

## 5. Failure Diagnostics

- **`A0_single_move_legacy` | `libero_spatial` task 2 init 0`**: `MAX_TURNS_EXHAUSTED, NEVER_LIFTED` (turns=12, wall=54.9s, finish=`max_turns_reached`)
  - Turn 10 [low]: `execute_trajectory` subgoal=`Approach center bowl` -> `OK` (completed=['approach'], aborted=None) 
  - Turn 11 [low]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
  - Turn 12 [low]: `execute_trajectory` subgoal=`Approach center bowl` -> `OK` (completed=['approach'], aborted=None) 
- **`A0_single_move_legacy` | `libero_spatial` task 3 init 0`**: `MAX_TURNS_EXHAUSTED, NO_RELEASE` (turns=12, wall=64.3s, finish=`max_turns_reached`)
  - Turn 10 [low]: `execute_trajectory` subgoal=`Align above bowl` -> `OK` (completed=['approach'], aborted=None) 
  - Turn 11 [low]: `execute_trajectory` subgoal=`Descend to bowl rim` -> `OK` (completed=['descend'], aborted=None) 
  - Turn 12 [low]: `execute_trajectory` subgoal=`Grasp cookie-box bowl` -> `OK` (completed=['grasp'], aborted=None) 
- **`A0_single_move_legacy` | `libero_spatial` task 6 init 0`**: `MAX_TURNS_EXHAUSTED, RELEASED_GOAL_NOT_MET` (turns=12, wall=56.7s, finish=`max_turns_reached`)
  - Turn 10 [low]: `execute_trajectory` subgoal=`Release bowl` -> `OK` (completed=['release'], aborted=None) 
  - Turn 11 [low]: `execute_trajectory` subgoal=`Clear bowl rim` -> `OK` (completed=['lift'], aborted=None) 
  - Turn 12 [low]: `execute_trajectory` subgoal=`Approach displaced bowl` -> `OK` (completed=['approach'], aborted=None) 
- **`A0_single_move_legacy` | `libero_spatial` task 7 init 0`**: `MAX_TURNS_EXHAUSTED, NO_RELEASE` (turns=12, wall=59.8s, finish=`max_turns_reached`)
  - Turn 10 [low]: `execute_trajectory` subgoal=`Clear stove height` -> `OK` (completed=['lift'], aborted=None) 
  - Turn 11 [low]: `execute_trajectory` subgoal=`Approach stove bowl` -> `OK` (completed=['approach'], aborted=None) 
  - Turn 12 [low]: `execute_trajectory` subgoal=`Clear stove height` -> `OK` (completed=['lift'], aborted=None) 
- **`A0_single_move_legacy` | `libero_spatial` task 8 init 0`**: `MAX_TURNS_EXHAUSTED, NEVER_LIFTED` (turns=12, wall=46.0s, finish=`max_turns_reached`)
  - Turn 10 [low]: `execute_trajectory` subgoal=`Approach queried bowl rim` -> `OK` (completed=['approach'], aborted=None) 
  - Turn 11 [low]: `execute_trajectory` subgoal=`Approach bowl rim` -> `OK` (completed=['approach'], aborted=None) 
  - Turn 12 [low]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
- **`A0_single_move_legacy` | `libero_spatial` task 9 init 0`**: `MAX_TURNS_EXHAUSTED, NO_RELEASE` (turns=12, wall=56.1s, finish=`max_turns_reached`)
  - Turn 10 [low]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
  - Turn 11 [low]: `execute_trajectory` subgoal=`Approach cabinet bowl` -> `OK` (completed=['approach'], aborted=None) 
  - Turn 12 [low]: `query_3d_point` subgoal=`` -> `QUERY_OK` (completed=[], aborted=None) 
- **`B0_turn_batch` | `libero_spatial` task 5 init 0`**: `PREMATURE_FINISH_CALL, RELEASED_GOAL_NOT_MET` (turns=1, wall=7.5s, finish=`end_after_macro`)
  - Turn 1 [low]: `execute_trajectory` subgoal=`Transfer ramekin-top bowl` -> `OK` (completed=['approach', 'descend', 'grasp', 'lift', 'move', 'descend', 'release', 'lift'], aborted=None) 

## 6. System Resource Telemetry & Guard Compliance

- **Start** (`2026-12-15T13:00:03Z`): 8 GPUs (min util `100.0%`, min VRAM `38.73%`, max VRAM `31728.0 MiB`) | RAM `81.38/1007.05 GiB` (`8.08%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
- **End** (`2026-12-15T13:03:25Z`): 8 GPUs (min util `100.0%`, min VRAM `38.73%`, max VRAM `31728.0 MiB`) | RAM `81.35/1007.05 GiB` (`8.08%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
