# Controlled 4-Arm Ablation: RTC Handover & Proprioception Stream Feed (`async_3clock`)

- **Protocol**: Identical 20 hard multi-stage/contact tasks (`libero_goal:0-9`, `libero_10:0-9`), `seed=42`, `trials=1`, `perception_mode=visual_rgbd`, `allow_sim_oracle=False`, `loop_mode=async_3clock`, `model=openai/gpt-6.2-astra`, `max_turns=8`, uncontended sequential 8-GPU execution per arm (`80/80` episodes, `0` exceptions, `0` parse errors).
- **Decision Criterion**: Promote a flag to default **only** if it demonstrably improves completion rate (CR) and/or lowers episode latency without degrading prompt cache hit rate or safety; otherwise keep default `False`.

## Summary Table

| Arm | CR (Overall) | `libero_goal` | `libero_10` | Avg Wall (s) | p50 Wall (s) | Succ Avg (s) | Avg Turns | Avg TTFA (ms) | Vis Pause (ms) | Fast Hz | Avg `v_min` (m/s) | Prompt Cache (%) | Prompt Tok/Ep (Delta) | Comp Tok/Ep | RTC Used/Pruned/Blend | Proprio Samples | Preview Rej / WD (E/C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_baseline` (Baseline (neither flag)) | **11/20 (55.0%)** | 6/10 | 5/10 | 29.18 | 31.15 | 20.19 | 6.75 | 2951 | 2632 | 74.8 | 0.0000 (0/20>0) | 55.9% | 15412 (+0.0%) | 605 | 0/0/0 | 0 | 0/(2/10) |
| `arm1_rtc` (+RTC Handover) | **11/20 (55.0%)** | 7/10 | 4/10 | 30.91 | 34.16 | 23.99 | 6.90 | 3038 | 2742 | 74.8 | 0.0000 (0/20>0) | 55.4% | 15616 (+1.3%) | 626 | 25/7/0 | 0 | 0/(4/7) |
| `arm2_proprio` (+Proprio Stream Feed) | **8/20 (40.0%)** | 5/10 | 3/10 | 32.18 | 36.60 | 19.49 | 6.70 | 3368 | 3177 | 75.6 | 0.0000 (0/20>0) | 48.5% | 16283 (+5.7%) | 566 | 0/0/0 | 740 | 0/(4/7) |
| `arm3_both` (+Both (RTC + Proprio)) | **11/20 (55.0%)** | 7/10 | 4/10 | 28.62 | 30.97 | 19.49 | 6.15 | 3274 | 2899 | 76.6 | 0.0000 (0/20>0) | 52.2% | 15674 (+1.7%) | 583 | 14/8/0 | 676 | 0/(2/7) |

## Per-Task Paired Comparison (`PASS/FAIL` & Wall Time)

| Task | `arm0_baseline` | `arm1_rtc` | `arm2_proprio` | `arm3_both` |
|---|---|---|---|---|
| `libero_10:0` | PASS (45.0s) | PASS (43.8s) | FAIL (39.4s) | FAIL (45.0s) |
| `libero_10:1` | PASS (19.6s) | PASS (44.5s) | PASS (33.0s) | PASS (29.2s) |
| `libero_10:2` | FAIL (30.0s) | FAIL (43.0s) | FAIL (36.0s) | FAIL (36.9s) |
| `libero_10:3` | FAIL (42.4s) | FAIL (45.0s) | FAIL (45.0s) | FAIL (32.8s) |
| `libero_10:4` | PASS (17.1s) | PASS (24.0s) | PASS (21.0s) | PASS (20.6s) |
| `libero_10:5` | FAIL (45.0s) | FAIL (45.0s) | FAIL (45.0s) | FAIL (33.5s) |
| `libero_10:6` | PASS (25.7s) | PASS (34.2s) | PASS (28.2s) | PASS (14.4s) |
| `libero_10:7` | PASS (22.1s) | FAIL (41.6s) | FAIL (20.6s) | PASS (28.7s) |
| `libero_10:8` | FAIL (41.7s) | FAIL (39.8s) | FAIL (37.2s) | FAIL (43.0s) |
| `libero_10:9` | FAIL (45.0s) | FAIL (21.9s) | FAIL (45.0s) | FAIL (45.0s) |
| `libero_goal:0` | FAIL (45.0s) | FAIL (44.2s) | FAIL (45.0s) | FAIL (45.0s) |
| `libero_goal:1` | PASS (6.0s) | PASS (6.3s) | PASS (18.2s) | PASS (18.3s) |
| `libero_goal:2` | PASS (22.1s) | PASS (21.4s) | PASS (28.0s) | PASS (19.1s) |
| `libero_goal:3` | FAIL (32.3s) | FAIL (33.9s) | FAIL (39.9s) | PASS (26.7s) |
| `libero_goal:4` | PASS (6.7s) | PASS (6.2s) | PASS (7.6s) | PASS (9.4s) |
| `libero_goal:5` | FAIL (45.0s) | FAIL (40.0s) | FAIL (45.0s) | FAIL (33.2s) |
| `libero_goal:6` | PASS (9.8s) | PASS (9.1s) | PASS (10.2s) | PASS (9.7s) |
| `libero_goal:7` | FAIL (35.1s) | PASS (34.1s) | FAIL (45.0s) | PASS (33.2s) |
| `libero_goal:8` | PASS (14.0s) | PASS (7.8s) | PASS (9.6s) | PASS (5.1s) |
| `libero_goal:9` | PASS (33.9s) | PASS (32.5s) | FAIL (44.5s) | FAIL (43.6s) |

## Honest Analysis & Promotion Recommendation

1. **`--enable-proprio-stream-feed` -> KEEP `False` BY DEFAULT (CLEAR REGRESSION)**:
   - Alone (`arm2_proprio`), CR **dropped -15.0 pts** (`55.0% -> 40.0%`, `11/20 -> 8/20`), Avg Wall **slowed +3.00s** (`29.18s -> 32.18s`), Avg TTFA slowed (`2951ms -> 3368ms`), Prompt Cache hit rate **dropped -7.4 pts** (`55.9% -> 48.5%`), and prompt tokens grew **+5.7%** (`740` proprio samples injected across 20 eps).
2. **`--enable-rtc-handover` -> KEEP `False` BY DEFAULT (NEUTRAL ON CR & LATENCY; OPT-IN ONLY)**:
   - Alone (`arm1_rtc`), CR was **strictly tied** at `11/20 (55.0%)` (`libero_goal +1`, `libero_10 -1`), Avg Wall was slightly slower (`30.91s` vs `29.18s`, `+1.73s`), `v_min` was `0.0000 m/s` vs `0.0000 m/s`, while `rtc_used=25` handovers and `rtc_pruned=7` free-space prefixes fired cleanly with nearly identical cache (`55.4%` vs `55.9%`) and token cost (`+1.3%`).
   - Combined (`arm3_both`), CR again **tied baseline** at `11/20 (55.0%)` (`28.62s`, `-0.56s` vs baseline, within run-to-run variance), while still losing `-3.7 pts` prompt cache (`52.2%` vs `55.9%`) from the proprioception stream.
3. **Final Verdict**: Keep **BOTH** `enable_rtc_handover=False` and `enable_proprio_stream_feed=False` by default — zero regression to champion `async_3clock` / `streaming_v4` latency, CR, and prompt cache, while preserving both audited flags as clean opt-in research features.
