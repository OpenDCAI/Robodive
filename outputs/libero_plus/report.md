# Skydive-RUA LIBERO_PLUS Evaluation Report

- **Model**: `openai/gpt-6.2-astra` | **Loop Mode**: `streaming_v4` | **Sim Oracle**: `False` (Pure Visual RGB-D + SAM 3)
- **Overall**: **16/28 (57.1%)** | Avg **27.67s** (p50 **16.51s**, Succ **16.61s**) | Turns **3.79** | Cache **39.8%**

## Per-Category / Perturbation Breakdown
| Category | Pass / N | CR (%) | Avg Time (s) | p50 (s) | Succ Avg (s) | Turns | Prev Rej | WD (E/C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Background Textures | 2/4 | 50.0% | 24.97 | 23.65 | 7.08 | 4.50 | 0 | 1/1 |
| Camera Viewpoints | 1/4 | 25.0% | 19.12 | 21.11 | 29.16 | 3.75 | 0 | 2/0 |
| Language Instructions | 3/4 | 75.0% | 14.38 | 14.73 | 12.81 | 2.75 | 0 | 0/0 |
| Light Conditions | 2/4 | 50.0% | 41.00 | 20.19 | 5.98 | 4.50 | 0 | 2/0 |
| Objects Layout | 3/4 | 75.0% | 19.08 | 16.51 | 12.98 | 4.00 | 2 | 2/0 |
| Robot Initial States | 2/4 | 50.0% | 12.31 | 9.27 | 15.35 | 1.75 | 0 | 0/0 |
| Sensor Noise | 3/4 | 75.0% | 62.81 | 47.98 | 34.12 | 5.25 | 0 | 2/0 |

## Per-Base-Suite Breakdown
| Suite | Pass / N | CR (%) | Avg Time (s) | p50 (s) | Turns |
|---|---:|---:|---:|---:|---:|
| libero_10 | 3/7 | 42.9% | 45.92 | 27.73 | 5.86 |
| libero_goal | 3/7 | 42.9% | 44.78 | 37.41 | 6.00 |
| libero_object | 5/7 | 71.4% | 11.01 | 6.77 | 1.71 |
| libero_spatial | 5/7 | 71.4% | 8.96 | 7.96 | 1.57 |
