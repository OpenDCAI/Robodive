# Robodive Five-Benchmark Showcase Cases

Every trace, keyframe, and video rollout in this directory was recorded under **pure calibrated RGB-D + SAM 3 perception (`allow_sim_oracle=False`)** with zero simulator state oracle access, strict official step horizons, and external post-return success grading.

## Visual Showcase

### 1. Mid-Air Human Intent Redirect (Base LIBERO)
Midway through flying toward Target A (*wooden cabinet*), a live human intent override redirects the arm to Target B (*plate*). The three-clock runtime cancels the active VLM stream in **1.25 ms**, bends smoothly mid-air (`min_turn_speed = 0.073 m/s`, zero stop), and completes placement:

![Mid-Air Intent Redirect](../outputs/demos/demo_intent_override.gif)

- Sanitized trace & telemetry: [`libero/demo7_midflight_intent_override.json`](libero/demo7_midflight_intent_override.json)
- Pure RGB-D + SAM 3 Set-of-Mark verification frame: [`libero/sam3_rgbd_som_keyframe.jpg`](libero/sam3_rgbd_som_keyframe.jpg)

### 2. Dual-Arm IsaacSim 5.1.0 Rollouts (RoboDojo, ARX X5)
Same unified harness executing pure visual dual-arm manipulation with closed-form `X5Kinematics` and official `raw_score_list` scoring (`100.0` official score and `0` collisions on all three rollouts):

| `stack_blocks` (`94.6 s`, 8 turns, score `100.0`) | `cover_blocks` (`176.9 s`, 8 turns, score `100.0`) | `arrange_largest_number` (`211.7 s`, 12 turns, score `100.0`) |
|---|---|---|
| ![RoboDojo stack_blocks](robodojo/stack_blocks_preview.gif)<br/>[Full MP4 (1.0 MB)](robodojo/stack_blocks_100pct.mp4) | ![RoboDojo cover_blocks](robodojo/cover_blocks_preview.gif)<br/>[Full MP4 (2.5 MB)](robodojo/cover_blocks_100pct.mp4) | ![RoboDojo arrange_largest_number](robodojo/arrange_largest_number_preview.gif)<br/>[Full MP4 (3.1 MB)](robodojo/arrange_largest_number_100pct.mp4) |

### 3. Disturbance Recovery, Articulated Fixtures & Long-Horizon Lookahead (Base LIBERO)
| 6 cm Mid-Grasp Disturbance Recovery | Articulated Drawer & Stove RGB-D Geometry | Long-Horizon Multi-Stage Lookahead |
|---|---|---|
| ![Disturbance Recovery](../outputs/demos/demo_disturbance_recovery.gif) | ![Articulated Drawer & Stove](../outputs/demos/demo_articulated_drawer_stove.gif) | ![Long-Horizon Lookahead](../outputs/demos/demo_longhorizon_lookahead.gif) |

---

## Sanitized Trace Index (5 Benchmarks × 2 VLM Families)

Each JSON bundle below includes verified run summaries together with complete per-turn phase trajectories, perception latencies, first-action timings, and completion statuses (`allow_sim_oracle: false`):

| Benchmark | Robot & Simulator | Curated Traces | Verified Highlights |
|---|---|---|---|
| **Base LIBERO** | Franka Panda (MuJoCo) | [`libero/showcase_traces.json`](libero/showcase_traces.json), [`libero/demo7_midflight_intent_override.json`](libero/demo7_midflight_intent_override.json) | GPT-6.2 Astra `82.5% (33/40)` official-cap and `73.8% (59/80)` scaled (`Spatial 20/20 @ 7.51 s`, `Object 18/20`); DeepSeek-V4.1-Flash `60.0% (24/40)` (`Object 10/10 = 100%`); 3-way ablation `10/10 @ 5.80 s` (`9.04×` speedup); `3.58 s` 1-turn wins |
| **LIBERO-Plus** | Franka Panda (7 OOD Axes) | [`libero_plus/showcase_traces.json`](libero_plus/showcase_traces.json) | GPT-6.2 Astra `67.9% (19/28)`, fastest mean success `11.80 s`, Object up to `92.9% (13/14)` at 56 tasks; 1-turn `5.03–6.10 s` wins across camera viewpoint, background texture, lighting, language, object layout, and initial-state shifts |
| **LIBERO-Pro** | Franka Panda (4 Perturbation Axes) | [`libero_pro/showcase_traces.json`](libero_pro/showcase_traces.json) | GPT-6.2 Astra 32-task `68.8% (22/32)` (`Spatial 8/8 @ 7.21 s`, `Object 7/8`, `Long-Horizon 4/8`), 80-task `61.3% (49/80)`, and Full Official 160-task `62.5% (100/160)` (`Spatial 90%`, `Object 85%`, `Goal 52.5%`); DeepSeek-V4.1-Flash `56.3% (18/32)`; tall wine-bottle `4.94–7.17 s` 1-turn traces |
| **RoboTwin 2.0** | Dual-Arm ALOHA-AgileX (SAPIEN) | [`robotwin/showcase_traces.json`](robotwin/showcase_traces.json) | GPT-6.2 Astra `53.1% (17/32)`, DeepSeek-V4.1-Flash `50.0% (16/32)`, `17` distinct official tasks solved; sub-5 s `place_object_scale` (`4.55 s`), `move_can_pot` (`5.28 s`), compliant `press_stapler` (`7.42 s`) |
| **RoboDojo** | Dual-Arm ARX X5 (IsaacSim 5.1.0) | [`robodojo/showcase_traces.json`](robodojo/showcase_traces.json) | GPT-6.2 Astra `28.1% (9/32)` with mean official score `34.53` (`820 ms` perception), Core-6 `41.7% (5/12)` (score `48.75`); DeepSeek-V4.1-Flash `20.0% (4/20)`, `stack_blocks 2/2` sweep (`89.8 s / 101.8 s`), `general_pickup` (`20.2 s`, 2 turns) |

---

Repository: [OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive) · Project Page: [robodives.github.io](https://robodives.github.io/) · Core Contributors: [Chengzhuo Tong](https://github.com/VisionChengzhuo), [Yancheng Li](https://github.com/yanchengli3372637603-art), [Zhipeng Xu](https://github.com/ZhipengXx), [Lingfeng He](https://github.com/HHHLF), [De Cheng](https://github.com/IDLNL)
