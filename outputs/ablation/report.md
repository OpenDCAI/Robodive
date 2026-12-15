# Skydive-RUA v5.0 (3-Clock Async) — LIBERO Benchmark & Ablation Report (PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE))

- **Generated (UTC)**: `2026-12-15T15:29:16Z`
- **Perception**: `PURE VISUAL RGB-D + SAM3 (0% SIM ORACLE)` | **Loop Mode**: `async_3clock` | **Mode**: `ablation` | **Model**: `openai/gpt-6.2-astra` | **GPUs**: `[0, 1, 2, 3, 4, 5, 6, 7]`

## 1. Headline Metrics: Completion Rate & Completion Time

| Condition | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Exec / Pause (s) | Avg VLM Turns | Perception (ms) | Preview (ms) | VLM Wall (ms) | TTFT / **TTFA (ms)** | **Decode Overlap (ms)** | **Visible Pause (ms)** | Cache Hit | Low/High | Watchdog (Empty/Coll) | Preview Rej |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_skydive_v5_async_3clock` | 10 | **100.0%** (10/10) | **7.76s** (p50 7.4s) | 2.34s / 0.00s | 1.00 | 762.4 | 8.1 | 5642 | 3957 / **4372** | **1270** (1270/ep) | **0** (p50 0) | 95.8% | 100%/0% (10/0) | 0/0 | 0 |

### 1b. Skydive-RUA v5.0 3-Clock Async Telemetry

| Condition | Async Eps | Fast Hz | Med ROI Hz | Queue Revs | ROI Updates | Commit Guards | Inter-Turn Pause (ms) | Min Turn Speed (m/s) | HTTP Protocol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `C0_skydive_v5_async_3clock` | 10 | 52.5 | 0.8 | 203 | 23 | 20 | 0 | 0.000 | http/1.1 |

## 2. Per-Suite LIBERO Breakdown (Completion Rate & Completion Time)

### Condition: `C0_skydive_v5_async_3clock`

| Suite | Episodes | **Completion Rate** | **Avg Completion Time (s)** | Success Time (s) | Avg VLM Turns | VLM Wall (ms) | Visible Pause (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 10 | **100.0%** (10/10) | **7.76s** | 7.76s | 1.00 | 5642 | 0 |
| **OVERALL** | **10** | **100.0% (10/10)** | **7.76s** | **7.76s** | **1.00** | **5642** | **0** |

## 4. Task-by-Task Breakdown

### Condition: `C0_skydive_v5_async_3clock` (10/10 = 100.0%)

| Suite | Task | Instruction | Completion | Avg Turns | Avg Time (s) | Visible Pause (ms) | High Calls | Watchdog | Failures |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 7.2 | 0 | 0 | 0 | — |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 7.3 | 0 | 0 | 0 | — |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 1/1 (100%) | 1.0 | 8.9 | 0 | 0 | 0 | — |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 7.2 | 0 | 0 | 0 | — |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 7.8 | 0 | 0 | 0 | — |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 1/1 (100%) | 1.0 | 7.2 | 0 | 0 | 0 | — |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 1/1 (100%) | 1.0 | 9.9 | 0 | 0 | 0 | — |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 1/1 (100%) | 1.0 | 8.9 | 0 | 0 | 0 | — |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 1/1 (100%) | 1.0 | 5.6 | 0 | 0 | 0 | — |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 1/1 (100%) | 1.0 | 7.4 | 0 | 0 | 0 | — |

## 5. Failure Diagnostics

No failed episodes! 100% completion across all evaluated runs.

## 6. System Resource Telemetry & Guard Compliance

- **Start** (`2026-12-15T15:28:35Z`): 8 GPUs (min util `100.0%`, min VRAM `38.92%`, max VRAM `31886.0 MiB`) | RAM `82.62/1007.05 GiB` (`8.2%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
- **End** (`2026-12-15T15:29:16Z`): 8 GPUs (min util `100.0%`, min VRAM `38.92%`, max VRAM `31886.0 MiB`) | RAM `82.54/1007.05 GiB` (`8.2%`) | `/dev/shm` `200.89 MiB` (`2.63%` of cap) | Compliant (<85%): `True`
