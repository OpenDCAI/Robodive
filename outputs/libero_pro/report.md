# Skydive-RUA LIBERO_PRO Evaluation Report

- **Model**: `openai/gpt-6.2-astra` | **Loop Mode**: `streaming_v4` | **Sim Oracle**: `False` (Pure Visual RGB-D + SAM 3)
- **Overall**: **20/32 (62.5%)** | Avg **29.59s** (p50 **20.95s**, Succ **19.24s**) | Turns **3.84** | Cache **40.6%**

## Per-Category / Perturbation Breakdown
| Category | Pass / N | CR (%) | Avg Time (s) | p50 (s) | Succ Avg (s) | Turns | Prev Rej | WD (E/C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lan | 7/8 | 87.5% | 26.20 | 20.95 | 25.06 | 3.88 | 0 | 3/0 |
| object | 3/8 | 37.5% | 43.23 | 18.06 | 12.92 | 3.50 | 0 | 0/4 |
| swap | 5/8 | 62.5% | 27.20 | 11.34 | 13.55 | 3.88 | 1 | 1/3 |
| task | 5/8 | 62.5% | 21.73 | 24.74 | 20.58 | 4.12 | 0 | 1/5 |

## Per-Base-Suite Breakdown
| Suite | Pass / N | CR (%) | Avg Time (s) | p50 (s) | Turns |
|---|---:|---:|---:|---:|---:|
| libero_10 | 5/8 | 62.5% | 46.47 | 30.88 | 6.38 |
| libero_goal | 3/8 | 37.5% | 41.30 | 32.71 | 5.25 |
| libero_object | 4/8 | 50.0% | 23.60 | 15.71 | 2.75 |
| libero_spatial | 8/8 | 100.0% | 6.99 | 6.92 | 1.00 |
