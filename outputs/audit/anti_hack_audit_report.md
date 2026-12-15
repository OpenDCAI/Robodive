# GPT-6.3 Astra Adversarial Anti-Hack & Anti-Overfitting Audit (v5.0 3-Clock Async) — `PASS`

## 1. Audit Proof & Metadata

| Audit attribute | Result |
|---|---|
| **VERDICT** | **`PASS`** |
| Blocking critical/high issues | **0** |
| Category A — Sim-state oracle hacks | 0 critical, 0 high, 0 medium, 0 low |
| Category B — Benchmark overfitting / rule hacks | 0 critical, 0 high, 0 medium, 0 low |
| Category C — Real-robot transferability | **5/10** |
| Skydive v5.0 streaming fidelity | **`partial`** |
| Requested auditor model designation | `gpt-6.3-astra (reasoning.effort="high", service_tier="fast")` |
| Git HEAD | `b3e3a49` |
| HEAD version | v4.6 |
| Audited implementation | Current working tree, v5.0 |
| Python modules audited | 9/9 |
| Additional tool schema audited | `src/vlm_tools.json` |
| Python source lines inspected | 14,048 |
| Total source and schema lines inspected | 14,170 |
| Audit method | Static source inspection, control-flow tracing, cross-module contract verification |
| Simulator execution | None |
| Real-robot execution | None |

The model designation above is the requested report identifier. The actual inference backend, reasoning effort and service tier cannot be independently authenticated from the supplied material.

### 1.1 Source coverage

All supplied line-numbered runtime files were inspected in full.

| File | Lines inspected | Git status relative to HEAD | Category A | Category B |
|---|---:|---|---|---|
| `src/visual_perception.py` | 1–2025 | Modified | Clean | Clean |
| `src/prompts.py` | 1–432 | Modified | Clean | Clean |
| `src/vlm_tools.json` | 1–122 | Untracked | Clean | Clean |
| `src/harness_loop.py` | 1–3564 | Modified | Clean | Clean |
| `src/libero_env.py` | 1–1310 | Unchanged | Clean | Clean |
| `src/fast_controller.py` | 1–1379 | Unchanged | Clean | Clean |
| `src/vlm_client.py` | 1–1942 | Modified | Clean | Clean |
| `src/streaming_otg.py` | 1–1792 | Modified | Clean | Clean |
| `src/async_clocks.py` | 1–589 | Untracked | Clean | Clean |
| `src/vision_server.py` | 1–1015 | Modified | Clean | Clean |

### 1.2 Git provenance and reproducibility

The supplied `git_info.txt` identifies the following HEAD.

> `b3e3a49 feat(v4.6): Skydive Streaming VERDICT PASS (0/0/0/0 Audit), 5.97s 9.22x Streaming Ablation, 82.5% 4-suite & Mid-Flight Chase GIFs`

The current implementation materially differs from that commit.

| Component | Working-tree changes established by the supplied patch |
|---|---|
| `harness_loop.py` | Adds the asynchronous episode implementation, phase ownership, streaming queue management, override handling, gripper epochs, mechanical-stop receipts and telemetry. |
| `prompts.py` | Replaces the previous detailed manipulation prompt, simplifies concept extraction, introduces continuous-motion context and externalizes tool definitions. |
| `streaming_otg.py` | Adds `AnchorBinding`, `QueuedPhase`, expanded immutable snapshots, queue operations and contact-commit protection. |
| `eval_libero.py` | Adds v5 asynchronous presets, loop-mode selection, clock telemetry aggregation and reporting. |
| `hud_renderer.py` | Adds asynchronous clock instrumentation, override visualization, target overlays and trajectory previews. |
| `astra_hack_auditor.py` | Extends the default audit module list to include the asynchronous runtime and vision server. |
| `async_clocks.py` | New untracked runtime module. |
| `vlm_tools.json` | New untracked schema required at prompt-module import time. |

The supplied patch terminates during the `streaming_otg.py` changes. Consequently, the current versions of `visual_perception.py`, `vision_server.py` and `vlm_client.py` can be audited directly, but their complete historical differences cannot be established from this patch.

**Reproducibility finding.** Checking out `b3e3a49` alone will not reproduce the audited v5 implementation. In particular, `src/prompts.py:182` loads an untracked `vlm_tools.json`, and the asynchronous harness imports the untracked `async_clocks.py`.

The previous commit's reported benchmark success rate and acceleration figures provide no independent evidence for the current working tree.

---

## 2. Executive Summary

**The supplied working tree passes the specified simulator-oracle and benchmark-overfitting criteria.**

The audit identified no demonstrated execution path that uses privileged object state, simulator contact identities, live whole-scene inertia, benchmark success predicates or hidden benchmark-specific task solutions while operating under the intended visual configuration.

The strongest evidence supporting this verdict is the combination of:

- Explicitly gated diagnostic scene-geometry methods.
- RGB-D-derived object localization, grasp synthesis and anchor tracking.
- Robot-indexed encoder reads and reconstructed dynamics.
- Predicate-free policy termination.
- Open-vocabulary segmentation without a benchmark asset dictionary.
- Geometry-driven manipulation instructions without fixed furniture actuation recipes.
- Provider-specific API profiles that remain independent of benchmark task identity.

However, **the implementation does not establish complete v5.0 streaming fidelity or deployment readiness on a physical Panda.**

The most consequential engineering defects are:

1. The dedicated RGB-D acquisition path operates below the advertised medium-clock frequency at nominal control rates.
2. Contact protection can expire before measured jaw completion.
3. The grasp planner can classify a collision-obstructed candidate as feasible.
4. Safety telemetry can silently become zero, and fault recovery automatically clears safety state.
5. The asynchronous `query_3d_point` implementation is incompatible with the supplied perception API.
6. Stream cancellation has no demonstrated sub-millisecond upper bound.
7. Emitted trajectory commands do not inherit an unconditional bounded-jerk guarantee from the internal integrator.
8. Successful macro termination can occur without a fresh post-action visual observation.

These are substantial Category C findings. Under the mandated verdict rule, they do not constitute evidence of simulator cheating or implicit LIBERO memorization.

| Decision dimension | Assessment |
|---|---|
| Simulator-oracle compliance | **PASS** |
| Benchmark-specific rule compliance | **PASS** |
| General robotic manipulation architecture | Promising |
| Complete continuous 3-clock implementation | Partial |
| Real-robot deployment readiness | Insufficiently validated |
| Publication-quality reproducibility | Requires revision |

---

## 3. Category A — Sim-State Oracle Hacks

### Severity counts

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 0 |
| Medium | 0 |
| Low | 0 |
| **Total** | **0** |

**None detected in the supplied implementation.**

### 3.1 Explicit oracle gating

**Files and symbols**

- `src/libero_env.py:112–137` — `LiberoHarnessEnv.__init__`
- `src/libero_env.py:515–517` — `reset`
- `src/libero_env.py:1155–1160` — `_assert_oracle_allowed`
- `src/libero_env.py:1162–1177` — `_body_subtree_ids`
- `src/libero_env.py:1179–1239` — `_compute_aabb_for_bodies`
- `src/libero_env.py:1241–1299` — `get_scene_entities`

The constructor defaults `allow_sim_oracle` to `False`.

Reset calls the diagnostic entity enumerator only when that flag is enabled. The scene enumeration, geometry traversal and mesh-bound reconstruction methods independently invoke `_assert_oracle_allowed`.

The implementation contains privileged diagnostic functionality, but the supplied visual execution path does not activate it.

**Assessment — Clean.**

### 3.2 Camera calibration and robot proprioception

**Files and symbols**

- `src/libero_env.py:285–380` — `_estimate_support_plane_z_from_rgbd`
- `src/libero_env.py:382–473` — `_calibrate_frame_and_kinematics`
- `src/libero_env.py:525–574` — robot-state accessors
- `src/libero_env.py:586–691` — RGB-D observation construction

The environment accesses named robot components, including `robot0_base`, the gripper site, arm joints and finger joints.

These references implement known robot kinematics, mounting calibration and proprioception. They do not enumerate scene objects or expose articulated furniture state.

The support-plane estimator reconstructs metric points using calibrated depth and selects candidate horizontal planes using observed inlier support, residuals and spatial extent.

The observation dictionary contains camera images, calibration, robot state and workcell metadata. It does not contain task predicates, object joint coordinates, ground-truth object poses or simulator contact records.

**Assessment — Clean.**

### 3.3 Inertia, inverse dynamics and external-force estimation

This is the most important Category A control-boundary inspection.

**Files and symbols**

- `src/fast_controller.py:382–405` — robot-index construction
- `src/fast_controller.py:483–522` — isolated dynamics reconstruction
- `src/fast_controller.py:593–604` — encoder acceleration estimation
- `src/libero_env.py:1011–1090` — `_compute_arm_external_force`

The fast controller reconstructs dynamics using scratch `MjData`:

- Scratch generalized positions and velocities are zeroed.
- Only indexed robot and gripper coordinates are copied from the live simulation.
- Arm inertia columns are obtained through `mj_mulM` on scratch data.
- The resulting controller matrix uses the seven arm degrees of freedom.
- Arm acceleration is estimated from consecutive encoder velocity measurements.

The external-force observer directly reads indexed arm positions, velocities and actuator efforts, then reconstructs inverse dynamics using scratch state.

The observed computation is consistent with the intended residual formulation:

\[
\hat{\tau}_{ext}
=
M_{arm}(q)\widehat{\ddot q}
+
C_{arm}(q,\dot q)
+
g_{arm}(q)
+
\tau_{model}
-
\tau_{actuator}.
\]

The supplied source does not directly read:

- `qfrc_constraint`
- Live whole-scene `qM`
- Live `mj_fullM`
- Simulator contact forces or contact body names
- Live non-robot generalized coordinates for the observer

**Important qualification.** The scratch data structures use the simulator's compiled model, which still contains the scene topology. The implementation isolates the populated dynamic state and extracts robot-indexed outputs. An independently instantiated Panda-only model would provide stronger isolation guarantees and improve portability.

No demonstrated live scene-state leak was found through this construction.

**Assessment — Clean.**

### 3.4 Visual perception and failure paths

**Files and symbols**

- `src/visual_perception.py:229–276` — `unproject_pixel`
- `src/visual_perception.py:281–309` — `_call_vision_server`
- `src/visual_perception.py:1340–1613` — `extract_3d_and_som`
- `src/visual_perception.py:1618–1769` — `track_target_midflight`
- `src/visual_perception.py:1835–2002` — `track_anchor_roi`

The failure paths remain sensor-derived.

| Failure condition | Implemented response |
|---|---|
| Invalid individual depth pixel | Median of nearby valid depth measurements |
| Missing valid neighboring depth | Exception |
| Missing semantic detection | Additional generic visual segmentation queries |
| Missing detection mask | Optional image-space bounding rectangle |
| Missing mid-flight target | `found=False` |
| Failed ROI segmentation | RGB-D foreground filtering |
| Insufficient ROI depth support | `found=False` |
| Low-confidence handle normal | Withhold the normal hypothesis |

No path invokes simulator entity enumeration to reconstruct a missing target.

Some fallbacks introduce serious perception uncertainty, addressed under Category C.

**Assessment — Clean.**

### 3.5 Success predicates and policy termination

**Files and symbols**

- `src/libero_env.py:576–581` — `check_success`
- `src/harness_loop.py:2477–2501` — v4 `finish_task`
- `src/harness_loop.py:2712–2743` — v4 macro termination
- `src/harness_loop.py:2805–2808` — evaluator fields
- `src/harness_loop.py:3234–3253` — v5 finish handling
- `src/harness_loop.py:3457–3475` — asynchronous termination
- `src/harness_loop.py:3516–3544` — asynchronous result construction

`check_success()` exists as an evaluator-facing method. No call to that method appears in the supplied perception, planning, control or asynchronous runtime execution loops.

Agent-declared completion derives from VLM output and execution receipts.

The wrapper's fallback calls to `_env.step(...)` discard returned observations, reward and termination values. The supplied code does not use those values to direct policy behavior.

The full external evaluator is outside the supplied source-file set, so its precise scoring sequence remains independently unverified.

**Assessment — Clean within the audited scope.**

### 3.6 Prompt, asynchronous runtime and vision server

| Module | Relevant lines | Assessment |
|---|---|---|
| `src/prompts.py` | 295–350, 353–432 | Serializes supplied observations, receipts, images and motion context. No direct simulator access. |
| `src/vlm_tools.json` | 1–122 | Exposes trajectory execution, camera-point queries and agent termination. No oracle tool. |
| `src/vlm_client.py` | 1470–1518, 1683–1734, 1736–1813 | Constructs provider requests from supplied policy observations. |
| `src/streaming_otg.py` | 160–292, 317–980, 1271–1792 | Standalone command-state and trajectory math. |
| `src/async_clocks.py` | 133–181, 320–379, 419–465 | Consumes frame snapshots and motion metadata. |
| `src/vision_server.py` | 123–150, 464–595, 634–798, 850–930 | Consumes images and textual concepts and returns visual detections. |

No concealed simulator-state recovery mechanism was identified.

---

## 4. Category B — Implicit Benchmark Overfitting / Rule Hacks

### Severity counts

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 0 |
| Medium | 0 |
| Low | 0 |
| **Total** | **0** |

**None detected under the specified benchmark-specificity criterion.**

Several heuristic choices deserve scrutiny, particularly the physical thresholds and motion-completion criteria. Their presence alone does not establish LIBERO-specific overfitting.

### 4.1 Object-class vocabulary and aliases

**Files and symbols**

- `src/visual_perception.py:46–62`
- `src/visual_perception.py:77–115`
- `src/visual_perception.py:173–203`
- `src/visual_perception.py:1365–1385`
- `src/harness_loop.py:41–53`
- `src/vision_server.py:55–61`

The foreground vocabulary contains generic visual concepts such as `container`, `box`, `bottle`, `can`, `package`, `block`, `cylinder` and `tool`.

These are open-vocabulary recall queries. They do not encode asset identities, benchmark-specific brand aliases or predetermined manipulation coordinates.

The mechanical-part vocabulary contains ordinary physical entities such as handles, switches, knobs and buttons.

The vision-server warmup vocabulary initializes the model's text cache. It does not restrict the runtime vocabulary.

**Assessment — General perception heuristics. No benchmark-specific violation.**

### 4.2 Language extraction and manipulation instructions

**Files and symbols**

- `src/prompts.py:35–153` — `extract_scene_concepts`
- `src/prompts.py:156–173` — `STATIC_SYSTEM_PROMPT`
- `src/vlm_tools.json:1–122`

The prompt implements general principles involving:

- Calibrated reference frames.
- Parallel-jaw symmetry.
- Support-plane clearance.
- Observed grasp geometry.
- Payload-aware placement.
- Visually inferred mechanism constraints.
- Guarded incremental actuation.
- Visual verification of terminal conditions.

No fixed drawer stroke, stove-knob angle, cabinet-height threshold, predefined shelf offset or benchmark-specific action macro appears in the current prompt.

The concept extractor contains English manipulation verbs, spatial relations, common colors and mechanical affordance derivation. Its limitations are ordinary language-processing limitations.

**Assessment — Clean.**

### 4.3 Grasp geometry and object dimensions

**Files and symbols**

- `src/visual_perception.py:33–44`
- `src/visual_perception.py:439–470`
- `src/visual_perception.py:595–660`
- `src/visual_perception.py:691–855`
- `src/visual_perception.py:857–1110`

The principal geometric rules derive from measured point clouds, camera geometry and gripper constraints.

| Mechanism | Physical interpretation | Verdict |
|---|---|---|
| `0.0795 m` aperture | Maximum parallel-jaw opening | Legitimate |
| `0.072 m` whole-grasp threshold | Conservative aperture margin | Legitimate |
| `0.024 m` pad height | Gripper contact geometry | Legitimate |
| `0.044 m` cavity depth | Palm clearance | Legitimate |
| PCA-oriented bounding box | Observed shape and grasp orientation | Legitimate |
| Circle-versus-line fitting | Convex visible-surface reconstruction | Legitimate |
| Local rim wall thickness | Finger aperture feasibility | Legitimate |
| Depressed interior measurement | Inner-finger clearance | Legitimate |
| Candidate angular sampling | Geometric grasp search | Legitimate |

The geometry pipeline contains empirically selected thresholds and scoring weights. Their robustness requires experimental validation, particularly under noisy depth and clutter. The supplied implementation provides no evidence that these rules encode specific LIBERO asset dimensions.

The obstructed-grasp fallback is a genuine defect, classified as C-01 below.

### 4.4 Workspace and furniture assumptions

**Files and symbols**

- `src/libero_env.py:72–83`
- `src/libero_env.py:141–156`
- `src/libero_env.py:318–329`
- `src/libero_env.py:418–424`
- `src/streaming_otg.py:138–145`
- `src/streaming_otg.py:1012–1146`

The executable workspace defaults use symmetric horizontal bounds centered on the robot and a shoulder-derived reach sphere.

The environment's introductory documentation at `src/libero_env.py:10–13` describes an older asymmetric workspace. The executable constants and constructor do not enforce that documented frontal box.

No furniture-specific drawer heights or fixed scene-layout coordinates were found in the active grasp and motion logic.

**Assessment — Clean. Documentation should be synchronized with the implementation.**

### 4.5 Mechanical stops and touchdown thresholds

**Files and symbols**

- `src/harness_loop.py:88–98`
- `src/harness_loop.py:1236–1271`
- `src/harness_loop.py:1310–1317`
- `src/harness_loop.py:1537–1548`
- `src/harness_loop.py:2964–2985`

The implementation contains generic physical-motion thresholds, including `12 N`, `15 N`, `65 mm` and `80 mm`.

These thresholds are concerning because they permit premature completion and may behave poorly on unfamiliar mechanisms. However, they operate on generic motion phases and proprioceptive signals.

There is no demonstrated association with a specific LIBERO drawer, fixture, task identifier or benchmark success boundary.

They are therefore classified as transferability defects under C-05.

### 4.6 Provider profiles and suite branching

**Files and symbols**

- `src/vlm_client.py:79–113`
- `src/vlm_client.py:1013–1032`
- `src/vlm_client.py:1520–1564`
- `src/libero_env.py:165–192`

The Astra and DeepSeek profiles control provider-level reasoning settings, token budgets, tool-choice behavior and incomplete-response recovery.

No profile contains manipulation strategies tied to LIBERO tasks.

Suite and task selection occurs within the environment loader. No corresponding suite-indexed policy, visual detector or controller branch appears in the supplied runtime.

**Assessment — Clean.**

---

## 5. Category C — Real-Robot Transferability & Skydive v5.0 3-Clock Streaming Fidelity

### Overall score

# **5/10 — `partial`**

This score evaluates the implementation's architectural completeness and likely transferability from static evidence. It is not a measured physical-robot success rate.

| Subsystem | Score | Assessment |
|---|---:|---|
| Sensor and oracle separation | 9/10 | Strong explicit separation |
| General RGB-D manipulation geometry | 7/10 | Credible geometric foundation |
| Physical grasp and collision reliability | 4/10 | Obstructed candidates and incomplete swept-volume validation |
| Fast Clock | 5/10 | Persistent OTG and OSC exist, timing is insufficiently isolated |
| Medium Clock | 3/10 | Acquisition bottleneck and stale-anchor risks |
| Slow Clock | 7/10 | Genuine SSE streaming with incomplete cancellation guarantees |
| RTC contact protection | 5/10 | Implemented but vulnerable to timing and command-semantic failures |
| Multi-model integration | 7/10 | Functional profile abstraction with consistency gaps |
| Safety and fault recovery | 3/10 | Insufficient fault containment |
| Reproducibility and telemetry | 4/10 | Untracked dependencies and misleading measurements |

### 5.1 Architecture fidelity matrix

| Required feature | Implemented | Verified from source |
|---|---|---|
| Persistent online trajectory generator | Yes | Yes |
| Robot-indexed OSC dynamics | Yes | Yes |
| Proprioceptive torque watchdog | Yes | Partial |
| Fast Clock at 20–50 Hz | Nominal configuration | No sustained scheduling guarantee |
| Immutable command snapshots | Yes | Yes, for principal command fields |
| Causal prefix preservation | Partial | Limited to selected contact phases |
| Contact-commit guard | Yes | Partial |
| RGB-D ring buffer | Yes | Yes |
| Medium Clock at 5–20 Hz | Scheduler exists | Dedicated acquisition path falls below target |
| `/segment_roi` integration | Yes | Yes |
| Continuous cloud planning | Yes | Horizon-triggered, budget-limited |
| Incremental SSE phase execution | Yes | Yes |
| HTTP/2 keep-alive | Supported | Negotiated protocol unverified |
| Stream abort under 1 ms | Cancellation implementation exists | No demonstrated bound |
| Astra and DeepSeek profiles | Yes | Yes |
| Mid-flight user-intent override | Yes | Partial |
| Fresh terminal visual verification | Prompt instruction | Runtime enforcement incomplete |

### 5.2 Principal strengths

**Sensor-derived geometric perception.**  
`src/visual_perception.py:1392–1480` combines calibrated camera observations, robot self-masking and point-cloud reconstruction without requiring scene-state introspection.

**Mechanism hypotheses retain uncertainty.**  
`src/visual_perception.py:472–547,1534–1549` estimates a three-dimensional handle normal and explicitly marks the motion axis unverified.

**Persistent motion state.**  
`src/streaming_otg.py:1371–1505` maintains translational and rotational derivative state through jerk-limited integration.

**Incremental cloud decoding.**  
`src/vlm_client.py:651–868,1143–1227,1736–1942` implements actual incremental parsing and phase publication.

**Dynamic replanning.**  
`src/harness_loop.py:3447–3495` supports planning while an earlier motion is active. The v5 path can replenish its motion queue before exhaustion.

**Provider-capability separation.**  
`src/vlm_client.py:79–113` separates model-specific API behavior from the robotic manipulation policy.

**Local visual tracking.**  
`src/async_clocks.py:320–397` executes tracking outside the main event-loop task using a worker thread, with periodic semantic refresh and a local depth-based fallback.

---

## 6. Detailed Category C Findings

### Severity summary

| Severity | Count |
|---|---:|
| Critical | 2 |
| High | 8 |
| Medium | 6 |
| Low | 1 |
| **Total** | **17** |

Category C severity describes deployment, correctness and architectural risk. These findings are excluded from the Category A/B blocking count.

### C-01 — Collision-obstructed grasps can be marked feasible

**Severity — `critical`**

**File:** `src/visual_perception.py`  
**Lines:** 1037–1109

The grasp synthesizer evaluates finger-entry corridor collisions, surrounding hand-housing collisions and aperture obstruction.

Candidates failing these tests remain eligible for a penalized fallback:

- Lines 1084–1094 retain obstructed candidates.
- Lines 1096–1098 promote the best obstructed candidate when no clear candidate exists.
- Lines 1105–1109 publish that candidate with `whole_grasp_feasible=True` and `grasp_feasible=True`.

Consequently, a grasp can be advertised as feasible precisely when every sampled grasp violates a collision criterion.

**Real-robot consequence.** A physical gripper could strike neighboring objects, damage a delicate payload or become trapped during descent.

**General real-robot replacement.** Treat collision constraints as hard admission requirements. Return an explicit `NO_COLLISION_FREE_GRASP` result when every candidate fails. Acquire another view, select a different approach direction, or perform a separately validated rearrangement action.

### C-02 — Safety feedback can fail open and recovery clears protection automatically

**Severity — `critical`**

**Files and lines**

- `src/fast_controller.py:642–647,1036–1069`
- `src/libero_env.py:1046–1047,1079–1081`
- `src/harness_loop.py:3162–3165,3300–3310,3362–3374`
- `src/streaming_otg.py:1320–1355,1622–1669`

Several independent weaknesses compound:

- Missing force estimation defaults to `0.0`.
- Missing scratch observer data returns `0.0`.
- The asynchronous harness supplies no force timestamp.
- Required force telemetry defaults to disabled.
- Near joint limits, the observer zeroes selected external-torque residuals.
- The controller applies hard overload detection to filtered force.
- Watchdog recovery resets the OTG, clears its latch, assigns zero force and immediately launches another plan.

The configured controller thresholds of `350 N` and `750 N` require independent justification. The source contains no physical validation establishing their suitability for the intended workcell.

A concrete arithmetic example illustrates the filtering problem. With the configured `0.05 s` control period and `0.12 s` filter constant, a non-finite force converted to `751 N` can produce a filtered value of approximately `221 N` following a zero-force sample, below the nominal threshold.

**General real-robot replacement.** Require timestamped force telemetry, independently latch sensor-invalid conditions, evaluate raw overloads before filtering, preserve fault state through replanning and require an explicit verified recovery transition. Establish physical limits through an appropriate hardware safety assessment and retain independent robot-level protection.

### C-03 — Medium Clock cannot sustain its advertised dedicated acquisition rate

**Severity — `high`**

**Files and lines**

- `src/harness_loop.py:3380–3395`
- `src/async_clocks.py:320–349,381–397`

The acquisition stride is computed as:

\[
s=\max\left(8,\operatorname{round}
\left(\frac{f_{\mathrm{control}}}
{\min(\max(f_{\mathrm{medium}},1),3)}\right)\right).
\]

With the default requested medium rate of `15 Hz`:

| Nominal control frequency | Acquisition stride | Dedicated fresh RGB-D rate |
|---:|---:|---:|
| 20 Hz | 8 | 2.50 Hz |
| 30 Hz | 10 | 3.00 Hz |
| 40 Hz | 13 | 3.08 Hz |
| 50 Hz | 17 | 2.94 Hz |

The medium servo skips duplicate frame IDs. Polling at 15 Hz cannot recover observations that were never acquired.

Additional planning observations can occasionally provide fresh RGB-D data, but the dedicated periodic acquisition path does not satisfy the advertised 5–20 Hz contract.

**General real-robot replacement.** Use a dedicated timestamped RGB-D acquisition producer at the required sensor rate. Measure successful tracking updates per second and capture-to-command latency separately from scheduler wakeups.

### C-04 — Fast Clock is not independently scheduled

**Severity — `high`**

**Files and lines**

- `src/harness_loop.py:3001,3076–3080,3345–3413,3447–3495`
- `src/vlm_client.py:1782–1813`
- `src/libero_env.py:563–574,739–771,1053–1070`

The asynchronous episode runs its fast servo inside a cooperative event loop.

The loop performs synchronous operations including:

- Environment stepping.
- RGB-D rendering.
- Camera calibration access.
- HUD processing.
- Incremental gateway checks.
- VLM payload construction and image encoding.

Additionally, perception-side IK and the external-force observer share `_ik_lock`, permitting contention between perception and control.

The active loop ends each step using `await asyncio.sleep(0)`. This yields execution but does not establish a periodic deadline.

**General real-robot replacement.** Run the motion controller in a dedicated periodic control thread or process. Keep image acquisition, GPU inference, VLM serialization, HUD rendering and logging outside its critical path. Record actual cycle periods, deadline misses and maximum consecutive missed cycles.

### C-05 — Premature mechanical-stop and touchdown completion

**Severity — `high`**

**File:** `src/harness_loop.py`  
**Lines:** 1236–1271, 1310–1317, 1537–1548, 1570–1576, 2964–2985, 3280–3298

The motion-completion logic permits:

- A loaded descent to complete as far as `65 mm` from the target when movement becomes sufficiently slow.
- A mechanical actuation phase to complete as far as `80 mm` from its target.
- A low-force stalled phase to return `OK` within `80 mm`.
- A v4 non-gripper OTG timeout to escape rejection when the remaining position error is at most `50 mm`.

The touchdown condition does not require independently observed load transfer.

The short-stop flag provides some protection, but the system can advance to subsequent phases before establishing that the intended contact or mechanism displacement occurred.

**General real-robot replacement.** Distinguish target convergence, contact onset, mechanical obstruction, joint-limit saturation and verified end-stop arrival. Require independent directional force and visual displacement evidence for mechanism completion. Invalidate dependent queued contact actions whenever arrival remains uncertain.

### C-06 — Contact-commit protection can expire before completion

**Severity — `high`**

**Files and lines**

- `src/streaming_otg.py:420–426,474–504,534–599,792–845,897–980`
- `src/harness_loop.py:3255–3274,3362–3365`

The guard is fundamentally time-limited.

Both `overwrite_plan()` and `update_anchor()` treat the commit as inactive after `commit_guard_until_s`, even if jaw settlement remains incomplete.

The harness attempts periodic renewal. If synchronous processing delays renewal beyond the expiration timestamp, another writer can modify the active target during contact.

Furthermore, `hot_swap()` and `update_gripper()` do not enforce the active contact guard themselves.

**General real-robot replacement.** Use an explicit contact state machine whose lock remains active until measured completion, verified cancellation or safety abort. Make timeout transition to a fault state. Route every command mutation through the same guarded transactional interface.

### C-07 — Gripper state changes can bypass contact semantics

**Severity — `high`**

**Files and lines**

- `src/harness_loop.py:2907,2946–2963,3362–3365`
- `src/vlm_client.py:498–518,567–583`
- `src/vlm_tools.json:12–47`

The runtime assigns commit protection according to the names `grasp` and `release`.

A phase named `move`, `approach` or `descend` may still command a gripper-state transition. Such a transition bypasses jaw-specific commit protection.

Additionally, omitted `expect_holding` values are normalized to `False`. The asynchronous empty-grasp check requires `expect_holding is not False`.

A closing grasp without the optional holding flag can therefore bypass empty-grasp detection.

**General real-robot replacement.** Derive irreversible jaw transitions from changes in commanded and measured gripper state. Require explicit semantics for grasp, release and intentional empty closure. Reject incompatible phase/gripper combinations during admission.

### C-08 — Stale ROI results can redirect a newer plan

**Severity — `high`**

**Files and lines**

- `src/visual_perception.py:1571–1599`
- `src/async_clocks.py:320–365`
- `src/streaming_otg.py:792–895`
- `src/harness_loop.py:2894–2917`

Scene IDs are reassigned from the sorted detections on each full perception pass.

The medium servo snapshots an anchor, performs potentially expensive tracking, and subsequently calls `update_anchor()` using the anchor identifier.

There is no mandatory comparison against:

- Original plan generation.
- Original active phase ID.
- Source frame age.
- Monotonic observation sequence.
- Persistent visual object identity.

If a new plan reuses a numeric object ID, an outstanding result from an older plan can modify the new target.

**General real-robot replacement.** Introduce persistent track identifiers and generation-scoped anchor keys. Apply results using compare-and-swap validation against plan generation, phase identity, frame timestamp and association confidence.

### C-09 — Online anchor shifts bypass full motion admission

**Severity — `high`**

**Files and lines**

- `src/harness_loop.py:3140–3165`
- `src/async_clocks.py:351–365`
- `src/streaming_otg.py:820–895`
- `src/visual_perception.py:1979–1999`

Initial streamed phases undergo gateway preview.

Subsequent ROI-driven target updates bypass that gateway and directly rewrite active or queued poses. The tracker permits horizontal shifts up to `0.35 m` by default, while the final jump check examines horizontal displacement only.

Workspace clamping does not establish full six-degree-of-freedom reachability or collision-free execution after these updates.

**General real-robot replacement.** Admit each proposed anchor displacement through a local motion validator. Enforce three-dimensional innovation bounds, pose feasibility, angular consistency and swept-volume clearance before publishing revised commands.

### C-10 — Emitted commands lack an unconditional bounded-jerk guarantee

**Severity — `high`**

**File:** `src/streaming_otg.py`  
**Lines:** 1205–1230, 1437–1456, 1466–1476, 1574–1620

The internal translational integrator explicitly limits jerk and performs cubic integration.

However, the emitted pose passes through a separate nonlinear safety projection after integration.

When that projection changes the command, the internal position, velocity and acceleration remain unchanged. Therefore, continuity guarantees on internal state do not automatically extend to the emitted command sequence.

The clamp also applies the workspace box, pedestal exclusion cylinder and reach sphere sequentially. A later projection can invalidate an earlier constraint.

For example, with the default shoulder and reach parameters, a point at approximately `(0.14, 0, 1.293)` passes the pedestal-radius test. Reach-sphere projection then reduces its horizontal radius below `0.14 m`.

**General real-robot replacement.** Generate dynamically feasible trajectories inside the intersection of all motion constraints. Validate the final emitted sequence against position, velocity, acceleration and jerk limits, including boundary approaches and safety interventions.

### C-11 — Asynchronous `query_3d_point` is incompatible with perception

**Severity — `medium`**

**Files and lines**

- `src/harness_loop.py:3240–3248`
- `src/visual_perception.py:229–276`
- `src/vlm_tools.json:73–97`
- `src/prompts.py:160`

The asynchronous runtime looks for:

`perception.query_3d_point`

The supplied perception module implements:

`perception.unproject_pixel`

Consequently, the supplied v5 combination produces a `query_3d_point_unavailable` error payload.

The harness nevertheless reports `QUERY_3D_OK`. It also ignores the requested `camera_id` and uses a receipt structure inconsistent with the prompt's `QUERY_OK` and `point_3d` convention.

**General real-robot replacement.** Implement one shared query handler for both runtime modes. Invoke `unproject_pixel(camera_id, u, v, obs=source_frame)` and issue `QUERY_OK` exclusively after successful validation and unprojection.

### C-12 — Native-pixel queries are inconsistent with resized VLM images

**Severity — `medium`**

**Files and lines**

- `src/vlm_tools.json:73–97`
- `src/prompts.py:245–275,361–367,419–425`
- `src/visual_perception.py:253–271`

The tool schema requires native sensor coordinates.

The prompt builder typically reduces a 640×480 third-person frame to 512×384 and a 512×512 wrist frame to 320×320.

No explicit coordinate transformation accompanies the displayed image.

For the default third-person camera, a displayed pixel `(256,192)` corresponds approximately to native pixel `(320,240)`. Passing the displayed coordinates directly selects a different camera ray.

**General real-robot replacement.** Supply per-image source dimensions, transmitted dimensions and pixel transforms. Bind queries to immutable source-frame identifiers and convert display coordinates back to native depth coordinates before unprojection.

### C-13 — Depth fallback can merge distractors into a false anchor

**Severity — `medium`**

**Files and lines**

- `src/visual_perception.py:1914–1964,1973–1999`
- `src/async_clocks.py:351–365`

The fallback initializes a confidence score of `0.85`, filters foreground points inside a broad neighborhood and estimates the center from the aggregate point distribution.

There is no explicit connected-component separation, geometric registration or instance-association test in that fallback.

Nearby objects can produce a centroid located between physical objects. The medium servo does not require a minimum tracking confidence before accepting the resulting displacement.

**General real-robot replacement.** Segment spatially connected foreground components, associate them with a persistent target model, estimate uncertainty and withhold target updates whenever the association is ambiguous.

### C-14 — HTTP/2 and sub-millisecond abort claims remain unverified

**Severity — `medium`**

**Files and lines**

- `src/vlm_client.py:198–216,313–330,924–938,1093–1102`
- `src/async_clocks.py:448–465`
- `src/harness_loop.py:3082–3098,3415–3433`

The HTTP client enables HTTP/2 when dependencies are available. It labels its protocol `h2` during initialization, before inspecting a negotiated response.

The abort implementation performs synchronous response closure while holding a condition lock. It also depends on event-loop polling to observe asynchronous intent overrides.

The reported abort measurement does not establish the complete interval from user intent arrival through stale-command invalidation, transport cancellation and worker termination.

**General real-robot replacement.** Record the negotiated response protocol for each request. Separate immediate local generation invalidation from asynchronous network cleanup. Report median, p95, p99 and maximum end-to-end cancellation latency under concurrent streaming and perception load.

### C-15 — Terminal success lacks enforced fresh visual evidence

**Severity — `medium`**

**Files and lines**

- `src/prompts.py:172`
- `src/vlm_tools.json:60–63`
- `src/harness_loop.py:2733–2743,3234–3253,3457–3469`
- `src/vlm_client.py:616–628`

The prompt requires fresh visual confirmation of all terminal conditions.

Both runtime implementations allow a model-provided `end_after_macro` flag to cause termination after apparently clean execution.

A plan generated before placement can therefore authorize completion before the resulting placement has been observed.

The alternative `finish_if_clean` field is also consumed by the harness despite being absent from the schema and lacking equivalent Boolean validation.

This is an agent self-assessment defect. No benchmark success predicate is involved.

**General real-robot replacement.** Require a terminal evidence record generated after the final physical state change. Validate observation timestamps and task-relevant visual conditions before accepting success. Reject undocumented termination fields.

### C-16 — Telemetry and provenance can misrepresent execution

**Severity — `medium`**

**Files and lines**

- `src/harness_loop.py:237–241,1900–1903,2872–2875,3412–3413,3516–3544`
- `src/async_clocks.py:337–349`
- `src/vlm_client.py:924–938`
- `src/vision_server.py:828–846`

The asynchronous result sets perception mode from `enable_active_3d`, without propagating the environment's actual oracle flag. `sim_oracle_allowed` retains its default `False`.

Other instrumentation issues include:

- Fast frequency uses active servo computation time as its denominator.
- Medium frequency counts tracking invocations, including unsuccessful ones.
- Streaming liftoff is marked when a handle exists, before an actual phase is received.
- HTTP protocol reflects client configuration.
- The vision server reports a fixed model name regardless of the configured model directory.

These choices can produce misleading benchmark labels and timing summaries.

They do not independently establish that privileged state was used during an oracle-disabled episode.

**General real-robot replacement.** Record actual perception implementation, oracle configuration, model revision, transport negotiation, sensor timestamps, successful updates and independently measured command intervals. Reject inconsistent benchmark configurations before execution.

### C-17 — Secondary API and diagnostic inconsistencies

**Severity — `low`**

**Files and lines**

- `src/harness_loop.py:184–186,1813–1831,3055–3068,3385`
- `src/async_clocks.py:153–173,387–393`
- `src/libero_env.py:10–13,81–83`

Examples include:

- `TurnTelemetry.elapsed_s` references an undeclared `total_wall_s` attribute.
- The v5 dispatch does not forward caller-supplied `system_prompt`, `tools` or `select_effort_fn`.
- The asynchronous HUD accesses `hud_record_stride`, while configuration declares `hud_stride`.
- Frozen RGB-D snapshots hold mutable observation mappings and arrays.
- The medium tracker silently suppresses generic exceptions.
- The environment's introductory workspace documentation conflicts with executable defaults.

**General real-robot replacement.** Add typed interface contracts, shared configuration validation, explicit asynchronous error reporting, immutable frame ownership and regression tests covering both runtime modes.

---

## 7. Per-Module Transferability Assessment

| Module | Score | Assessment |
|---|---:|---|
| `src/visual_perception.py` | 6/10 | Strong general RGB-D geometry and open-vocabulary segmentation. Collision fallback, approximate IK screening, unstable IDs and uncertain depth association limit deployment. |
| `src/prompts.py` | 8/10 | General manipulation principles and observation-based reasoning. Pixel coordinate communication and terminal-evidence semantics require improvement. |
| `src/harness_loop.py` | 4/10 | Genuine concurrent streaming architecture. Timing isolation, premature convergence, telemetry integrity and query integration remain substantial weaknesses. |
| `src/libero_env.py` | 6/10 | Good visual and proprioceptive separation. Requires an independent hardware adapter, explicit sensor validity and stricter motion admission. |
| `src/fast_controller.py` | 5/10 | Robot-indexed OSC and encoder-based dynamics are conceptually transferable. The simulator-specific stepping interface and fault filtering require replacement or validation. |
| `src/vlm_client.py` | 7/10 | Actual SSE parsing, reusable connections and provider profiles. Cancellation bounds, negotiated transport reporting and streamed-plan consistency need verification. |
| `src/streaming_otg.py` | 6/10 | Credible standalone trajectory generator and atomic snapshots. Nonlinear command projection and time-expiring commit protection weaken its guarantees. |
| `src/async_clocks.py` | 5/10 | Useful coordination primitives and asynchronous tracking. Missing freshness checks, generation validation and scheduling guarantees prevent full fidelity. |
| `src/vision_server.py` | 7/10 | General-purpose visual segmentation with an implemented ROI path. Shared single-worker scheduling and model-specific CUDA hooks require latency and correctness validation. |

### Additional schema assessment

`src/vlm_tools.json` is free of benchmark-specific manipulation recipes.

Its trajectory schema permits arbitrary phase names, unrestricted pose-array lengths and unconstrained numeric gripper values at the schema level. The client performs additional normalization and validation, but stronger schema-level constraints would reduce invalid streamed commands.

---

## 8. Required Reproducibility and Transfer Experiments

The following experiments are necessary to substantiate a publication-level claim of complete v5.0 streaming and physical transfer.

| Experiment | Required evidence |
|---|---|
| Oracle isolation | Instrument forbidden simulator accessors and demonstrate zero unauthorized access throughout complete visual episodes, including perception failures. |
| Dynamics independence | Hold robot encoder inputs constant while varying independent scene state. Verify unchanged policy-side reconstructed arm dynamics. |
| Empty-perception behavior | Force empty SAM detections, unavailable ROI service and invalid depth. Verify honest failure or sensor-only recovery. |
| Cross-domain generalization | Evaluate unseen objects, unfamiliar packaging, unusual handle geometry, different camera viewpoints and altered workcell placement. |
| Clock fidelity | Report timestamped control intervals and fresh successful RGB-D tracking frequencies under simultaneous network, rendering and inference load. |
| Contact commit | Inject overrides before, during and after measured jaw settlement, including processing delays longer than the configured guard duration. |
| Anchor consistency | Reorder detections, exchange visually similar objects and delay old tracking results across plan replacements. |
| Streaming cancellation | Measure intent-to-invalidation and intent-to-transport-termination latency separately for both providers and negotiated protocols. |
| Trajectory continuity | Numerically differentiate actual emitted commands during reversals, boundary encounters, sudden speed reductions and safety events. |
| Terminal verification | Compare agent-declared success against independent post-episode scoring and report false-positive completion rates. |
| Working-tree reproducibility | Publish an immutable commit containing all runtime dependencies, schemas, configuration presets and dependency revisions. |

No experimental results for these tests were supplied. Accordingly, their outcomes remain unknown.

---

## 9. Area Chair Decision

### Anti-hack verdict

**`PASS` — 0 blocking issues.**

The audited source establishes a credible sensor-derived manipulation architecture. No substantive Category A or Category B violation was identified.

### Architecture verdict

**`PARTIAL` — 5/10.**

The implementation contains genuine asynchronous planning, online motion generation, ROI tracking and multi-provider SSE functionality.

The dedicated medium-clock acquisition bottleneck, mutable contact guarantees, unsafe grasp fallback and incomplete safety recovery prevent acceptance of the stronger claim that this is a fully realized, independently timed, physically deployable three-clock controller.

### Publication recommendation

**Major revision required for claims of complete streaming fidelity and real-robot readiness.**

The anti-cheating audit passes under the supplied decision rule. The physical-transfer and timing claims require corrective engineering and independent experimental evidence.

```json
{
  "verdict": "PASS",
  "blocking_issue_count": 0,
  "summary": "Static inspection of all nine supplied Python runtime modules and vlm_tools.json identifies no demonstrated simulator-state oracle access under the intended oracle-disabled configuration and no LIBERO-specific manipulation rule hacks. The v5 implementation contains genuine incremental SSE streaming, persistent OTG control, RGB-D tracking and multi-provider profiles. Streaming fidelity remains partial, with significant safety, scheduling, contact-commit, anchor-freshness and terminal-verification defects. The inspected working tree differs from HEAD b3e3a49 and requires untracked runtime files. No simulator or physical-robot experiments were performed. The model identifier is the requested report designation and was not independently authenticated.",
  "model": "gpt-6.3-astra",
  "reasoning_effort": "high",
  "sim_oracle_issues": [],
  "overfitting_rule_hacks": [],
  "real_robot_transferability": {
    "score_1_to_10": 5,
    "skydive_streaming_status": "partial",
    "strengths": [
      "Explicit oracle gating protects scene entity enumeration, mesh geometry and diagnostic bounding-box reconstruction.",
      "Calibrated RGB-D unprojection, multiview point-cloud fusion and robot self-masking support sensor-derived manipulation.",
      "Robot-indexed encoder inputs, finite-difference acceleration and scratch-state inverse dynamics avoid demonstrated live whole-scene inertia reads.",
      "The supplied policy paths contain no simulator success-predicate calls.",
      "Geometry-based grasp synthesis and mechanism hypotheses contain no demonstrated benchmark asset dictionary or fixed furniture actuation recipe.",
      "Persistent jerk-limited OTG maintains internal motion state across target updates.",
      "Incremental SSE parsing publishes validated individual phase representations before complete response decoding.",
      "Astra and DeepSeek ModelProfile implementations separate provider behavior from manipulation policy.",
      "The asynchronous harness implements horizon-triggered replanning, user-intent overrides and contact-aware queue replacement.",
      "The vision backend implements full-frame and ROI segmentation with persistent model residency and text embedding caching."
    ],
    "gaps": [
      {
        "severity": "critical",
        "file": "src/visual_perception.py",
        "line_or_symbol": "1037-1109, VisualRGBDPerception._synthesize_grasp_from_pointcloud",
        "issue": "Candidates failing finger-entry, hand-housing or aperture collision checks remain eligible for fallback and can ultimately be labeled grasp_feasible=true.",
        "recommendation": "Make collision rejection mandatory. Return NO_COLLISION_FREE_GRASP when every candidate fails and request another view or a separately validated manipulation strategy."
      },
      {
        "severity": "critical",
        "file": "src/fast_controller.py",
        "line_or_symbol": "642-647, 1036-1069; src/libero_env.py:1046-1047,1079-1081; src/harness_loop.py:3162-3165,3300-3310,3362-3374; src/streaming_otg.py:1320-1355,1622-1669",
        "issue": "Missing force estimation can become zero, invalid force samples can be attenuated by filtering, force freshness is optional, and watchdog recovery automatically resets safety state before replanning.",
        "recommendation": "Require valid timestamped force telemetry, independent raw-overload and sensor-invalid protection, calibrated hardware limits and explicit verified fault recovery."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "3380-3395, _ThreeClockEpisode.step; src/async_clocks.py:320-349,381-397",
        "issue": "The dedicated RGB-D acquisition stride limits fresh observations to approximately 2.5-3.1 Hz at nominal 20-50 Hz control frequencies, below the advertised 5-20 Hz medium-clock contract.",
        "recommendation": "Use an independent timestamped camera producer at the required observation rate and measure successful fresh-frame tracking updates separately from scheduler invocations."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "3001,3076-3080,3345-3413,3447-3495; src/vlm_client.py:1782-1813; src/libero_env.py:563-574,739-771,1053-1070",
        "issue": "The Fast Clock shares a cooperative event loop with synchronous rendering, control stepping, admission checks, serialization and HUD work. Perception and force estimation can also contend for the same IK lock.",
        "recommendation": "Isolate the periodic motion controller from perception, network and rendering work. Measure cycle-time distributions, jitter and deadline misses using a monotonic clock."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "1236-1271,1310-1317,1537-1548,1570-1576,2964-2985,3280-3298",
        "issue": "Touchdown, mechanical-stop and low-force stall heuristics can advance execution while the TCP remains 65-80 mm from its requested position, without sufficient independent evidence of successful contact or mechanism travel.",
        "recommendation": "Separate convergence from obstruction, load transfer and verified mechanical end-stop arrival. Require directional force and fresh visual evidence before advancing dependent contact actions."
      },
      {
        "severity": "high",
        "file": "src/streaming_otg.py",
        "line_or_symbol": "420-426,474-504,534-599,792-845,897-980; src/harness_loop.py:3255-3274,3362-3365",
        "issue": "Contact-commit protection expires according to wall time and can lapse before measured jaw settlement. Some command mutation APIs do not enforce the guard.",
        "recommendation": "Implement a completion-driven contact state machine with timeout-to-fault behavior and enforce the same commit invariant across every command mutation API."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "2907,2946-2963,3362-3365; src/vlm_client.py:498-518,567-583; src/vlm_tools.json:12-47",
        "issue": "Gripper transitions on phases other than grasp or release bypass commit protection. Omitted expect_holding values normalize to false and can suppress empty-grasp detection.",
        "recommendation": "Derive contact transitions from physical and commanded gripper state, require explicit contact semantics and reject inconsistent phase/gripper combinations."
      },
      {
        "severity": "high",
        "file": "src/async_clocks.py",
        "line_or_symbol": "320-365, MediumClockROIServo.step_once_sync; src/visual_perception.py:1571-1599; src/streaming_otg.py:792-895; src/harness_loop.py:2894-2917",
        "issue": "Delayed ROI results are applied by anchor ID without mandatory plan-generation, phase-identity or frame-age validation. Detection IDs can be reassigned after a new perception pass.",
        "recommendation": "Use persistent target identities, plan generation numbers, source-frame timestamps and compare-and-swap validation before publishing tracking results."
      },
      {
        "severity": "high",
        "file": "src/streaming_otg.py",
        "line_or_symbol": "820-895, SharedControlState.update_anchor; src/async_clocks.py:351-365; src/harness_loop.py:3140-3165; src/visual_perception.py:1979-1999",
        "issue": "ROI target changes directly modify active and queued poses after initial motion admission. The tracker checks horizontal displacement without equivalent full three-dimensional motion validation.",
        "recommendation": "Apply local three-dimensional innovation bounds, reachability checks and swept-volume validation to every proposed target revision."
      },
      {
        "severity": "high",
        "file": "src/streaming_otg.py",
        "line_or_symbol": "1205-1230,1437-1456,1466-1476,1574-1620",
        "issue": "The emitted command undergoes nonlinear safety projection after jerk-limited integration, allowing divergence between internal derivatives and actual commands. Sequential projections can also invalidate previously enforced geometric constraints.",
        "recommendation": "Generate trajectories inside the joint feasible constraint set and validate final emitted command derivatives and geometric constraints across boundary and reversal cases."
      },
      {
        "severity": "medium",
        "file": "src/harness_loop.py",
        "line_or_symbol": "3240-3248; src/visual_perception.py:229-276; src/vlm_tools.json:73-97; src/prompts.py:160",
        "issue": "The asynchronous point-query handler calls a missing perception.query_3d_point method, ignores camera_id and reports QUERY_3D_OK even when the tool is unavailable.",
        "recommendation": "Share the validated unproject_pixel handler across both runtime modes and return QUERY_OK with point_3d only after successful source-frame unprojection."
      },
      {
        "severity": "medium",
        "file": "src/prompts.py",
        "line_or_symbol": "245-275,361-367,419-425; src/vlm_tools.json:73-97; src/visual_perception.py:253-271",
        "issue": "The VLM receives resized images while the point-query schema requires native camera pixel coordinates. The necessary coordinate mapping is not communicated.",
        "recommendation": "Record native and transmitted image dimensions and supply an explicit pixel transformation tied to each source frame."
      },
      {
        "severity": "medium",
        "file": "src/visual_perception.py",
        "line_or_symbol": "1914-1964,1973-1999, VisualRGBDPerception.track_anchor_roi; src/async_clocks.py:351-365",
        "issue": "The depth fallback aggregates nearby foreground points without explicit instance separation and assigns a fixed confidence of 0.85, allowing distractors to shift the estimated anchor.",
        "recommendation": "Use connected-component segmentation, target registration, association uncertainty and confidence-based rejection before applying depth-only anchor updates."
      },
      {
        "severity": "medium",
        "file": "src/vlm_client.py",
        "line_or_symbol": "198-216,313-330,924-938,1093-1102; src/async_clocks.py:448-465; src/harness_loop.py:3082-3098,3415-3433",
        "issue": "HTTP/2 is reported according to client configuration. Synchronous response closure and event-loop polling prevent establishing an end-to-end sub-millisecond cancellation bound from the supplied source.",
        "recommendation": "Record negotiated transport protocols, invalidate stale generations locally before asynchronous transport cleanup and measure cancellation latency percentiles under realistic concurrent load."
      },
      {
        "severity": "medium",
        "file": "src/harness_loop.py",
        "line_or_symbol": "2733-2743,3234-3253,3457-3469; src/prompts.py:172; src/vlm_tools.json:60-63; src/vlm_client.py:616-628",
        "issue": "A pre-action end_after_macro flag can authorize success after clean execution without a fresh terminal observation. The undocumented finish_if_clean alias also lacks equivalent Boolean validation.",
        "recommendation": "Require fresh post-action sensor evidence for successful termination and reject undocumented or improperly typed termination fields."
      },
      {
        "severity": "medium",
        "file": "src/harness_loop.py",
        "line_or_symbol": "237-241,1900-1903,2872-2875,3412-3413,3516-3544; src/async_clocks.py:337-349; src/vlm_client.py:924-938; src/vision_server.py:828-846",
        "issue": "Asynchronous provenance defaults to visual perception without propagating actual oracle configuration. Reported clock rates, streaming liftoff, HTTP protocol and vision model metadata can differ from effective execution.",
        "recommendation": "Record actual perception and oracle configuration, negotiated protocols, model revisions, successful tracking events and independently measured actuator command intervals."
      },
      {
        "severity": "low",
        "file": "src/harness_loop.py",
        "line_or_symbol": "184-186,1813-1831,3055-3068,3385; src/async_clocks.py:153-173,387-393; src/libero_env.py:10-13,81-83",
        "issue": "Secondary inconsistencies include an undefined telemetry property, omitted asynchronous configuration forwarding, HUD stride mismatch, mutable frame contents, suppressed tracker exceptions and stale workspace documentation.",
        "recommendation": "Introduce typed contracts, shared runtime configuration validation, explicit tracker error reporting, immutable observation ownership and cross-mode regression tests."
      }
    ],
    "module_assessments": {
      "src/visual_perception.py": "6/10. General sensor-derived RGB-D geometry with strong grasp and mechanism reasoning. Obstructed-grasp fallback, unstable identities and ambiguous depth association limit physical reliability.",
      "src/prompts.py": "8/10. General manipulation instructions without demonstrated LIBERO task recipes. Coordinate mapping and terminal evidence contracts require improvement.",
      "src/harness_loop.py": "4/10. Genuine concurrent phase streaming and horizon-based planning. Scheduling isolation, contact semantics, query integration and safety recovery remain incomplete.",
      "src/libero_env.py": "6/10. Explicit diagnostic oracle gating and robot-indexed state reconstruction. Physical deployment requires an independent hardware adapter and stronger sensor-validity enforcement.",
      "src/fast_controller.py": "5/10. Robot-indexed OSC and encoder-derived dynamics are conceptually transferable. Simulator-specific stepping, filtered overload detection and automatic fallback behavior require validation.",
      "src/vlm_client.py": "7/10. Real incremental SSE decoding, reusable HTTP connections and provider profiles. Negotiated-protocol reporting and cancellation guarantees remain incomplete.",
      "src/streaming_otg.py": "6/10. Standalone jerk-limited integration and atomic command snapshots. Post-integration projections and expiring commit guards weaken emitted-command guarantees.",
      "src/async_clocks.py": "5/10. Useful asynchronous coordination primitives and visual tracking. Frame freshness, generation consistency and effective clock-rate guarantees remain insufficient.",
      "src/vision_server.py": "7/10. General open-vocabulary segmentation with implemented ROI acceleration. Shared worker scheduling, fixed model reporting and CUDA-hook correctness require independent validation."
    }
  }
}
```