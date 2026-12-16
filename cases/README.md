# Skydive-RUA Multi-Benchmark Showcase Cases

All showcase traces, keyframes, and preview clips in this directory are recorded from **pure visual RGB-D + SAM 3 execution (`allow_sim_oracle=False`)** with zero simulator state oracle access, strict official step horizons, and external post-return success grading.

## Visual Highlights

### 1. Mid-Air Human Intent Redirect & $C^2$ Real-Time Rerouting (Base LIBERO)
While flying toward Target A (*wooden cabinet*), a live human intent override redirects the robot to Target B (*plate*). The 3-clock runtime aborts the in-flight VLM stream in **1.25 ms**, smoothly bends the trajectory mid-air (`min_turn_speed = 0.073 m/s`, zero stop), and completes the task.

![Mid-Air Intent Redirect](../outputs/demos/demo_intent_override.gif)

- Trace & telemetry: [`libero/demo7_midflight_intent_override.json`](libero/demo7_midflight_intent_override.json)
- Pure RGB-D + SAM 3 Set-of-Mark verification frame: [`libero/sam3_rgbd_som_keyframe.jpg`](libero/sam3_rgbd_som_keyframe.jpg)

### 2. Dual-Arm IsaacSim Manipulation (RoboDojo, ARX X5)
Same unified harness executing pure visual dual-arm manipulation with closed-form `X5Kinematics` and official `raw_score_list` evaluation (`score = 100.0` on all three clips, zero collisions):

| `stack_blocks` (`94.6s`, 8 turns, `100.0`) | `cover_blocks` (`176.9s`, 8 turns, `100.0`) | `arrange_largest_number` (`211.7s`, 12 turns, `100.0`) |
|---|---|---|
| ![RoboDojo stack_blocks](robodojo/stack_blocks_preview.gif)<br/>[MP4 (1.0 MB)](robodojo/stack_blocks_100pct.mp4) | ![RoboDojo cover_blocks](robodojo/cover_blocks_preview.gif)<br/>[MP4 (2.5 MB)](robodojo/cover_blocks_100pct.mp4) | ![RoboDojo arrange_largest_number](robodojo/arrange_largest_number_preview.gif)<br/>[MP4 (3.1 MB)](robodojo/arrange_largest_number_100pct.mp4) |

### 3. Mobile-Manipulator Kitchen Streaming (RoboCasa, PandaOmron)
Pure multi-view RGB-D streaming with projective 3-camera ray free-space verification and De Luca generalized-momentum contact observation:

![RoboCasa Kitchen Streaming](robocasa/kitchen_stream_preview.gif)

---

## Sanitized Trace Index (6 Benchmarks x 2 VLM Families)

Every JSON bundle below contains verified run summaries alongside complete per-turn phase trajectories, perception latencies, TTFA/wall-clock timings, and completion statuses (`allow_sim_oracle: false`):

| Benchmark | Robot / Simulator | Curated Showcase Traces | Highlights |
|---|---|---|---|
| **Base LIBERO** | Franka Panda (MuJoCo) | [`libero/showcase_traces.json`](libero/showcase_traces.json), [`libero/demo7_midflight_intent_override.json`](libero/demo7_midflight_intent_override.json) | Astra `33/40 (82.5%)` official-cap, `N=80` `59/80 (73.8%, spatial 20/20 @ 7.51s)`; DeepSeek `24/40 (60.0%, object 10/10 = 100%)`; 3-way ablation `10/10 @ 5.80s` (`9.04x` speedup); `3.58s` 1-turn passes |
| **LIBERO-Plus** | Franka Panda (7 OOD Axes) | [`libero_plus/showcase_traces.json`](libero_plus/showcase_traces.json) | Astra `19/28 (67.9%)`, fastest `Succ Avg = 11.80s`, `object` up to `13/14 (92.9%)` at `N=56`; 1-turn `5.03s–6.10s` wins across viewpoint, texture, lighting, language, layout, and robot init shifts |
| **LIBERO-Pro** | Franka Panda (4 Perturbation Axes) | [`libero_pro/showcase_traces.json`](libero_pro/showcase_traces.json) | Astra Full Official `160/160`: `100/160 (62.5%)` (`spatial 36/40 = 90%`, `object 34/40 = 85%`, `goal 21/40 = 52.5%`); `N=80` `49/80 (61.25%)`; `N=32` `22/32 (68.8%, spatial 8/8 = 100% @ 7.21s, object 7/8, l10 4/8)`; DeepSeek `18/32 (56.25%)`; tall wine-bottle `4.94s–7.17s` 1-turn traces |
| **RoboTwin 2.0** | Dual-Arm ALOHA-AgileX (SAPIEN) | [`robotwin/showcase_traces.json`](robotwin/showcase_traces.json) | Astra `17/32 (53.1%)`, DeepSeek `16/32 (50.0%)`, `17` distinct official tasks solved; sub-5s `place_object_scale` (`4.55s`), `move_can_pot` (`5.28s`), compliant `press_stapler` (`7.42s`) |
| **RoboCasa** | PandaOmron Kitchen (MuJoCo) | [`robocasa/showcase_traces.json`](robocasa/showcase_traces.json) | `15` distinct official kitchen tasks solved (`atomic16 3/16 @ 35.4s` succ avg, `atomic65 8/65 = 12.3%`, `atomic_target 2/18`); `PickPlaceStoveToCounter` (`20.6s`, 1t), `OpenElectricKettleLid` (`24.0s`, 3t), recessed sink `PickPlaceSinkToCounter` (`50.6s`, 4t) |
| **RoboDojo** | Dual-Arm ARX X5 (IsaacSim 5.1.0) | [`robodojo/showcase_traces.json`](robodojo/showcase_traces.json) | Astra `9/32 (28.1%, avg score 34.53, 820 ms perc)`, `Core-6` `5/12 (41.7%, score 48.75)`; DeepSeek `4/20 (20.0%)`, `stack_blocks 2/2` sweep (`89.8s/101.8s`), `general_pickup` (`20.2s`, 2t) |
