# GPT-6.3 Astra Adversarial Anti-Hack & Anti-Overfitting Audit — `PASS`

## 1. Audit Proof & Metadata

| Audit property | Result |
|---|---|
| **Verdict** | **`PASS`** |
| **Blocking critical/high issues** | **0** |
| Category A — Simulator oracle violations | 0 |
| Category B — Benchmark-specific rule hacks | 0 |
| Category C — Real-robot transferability | **5/10** |
| Skydive Streaming fidelity | **Partial** |
| Requested audit model configuration | `gpt-6.3-astra (reasoning.effort="high", service_tier="fast")` |
| Git HEAD | `0966811` |
| Audited revision | Supplied modified working tree |
| Audit method | Complete static source inspection and cross-module control-flow analysis |
| Runtime execution | None, as explicitly requested |
| Total runtime source coverage | **7/7 files, 10,405 lines, 462,017 reported bytes** |

The requested audit model configuration is reproduced as report metadata. The supplied evidence does not independently establish the actual inference backend, reasoning configuration, or service tier used to produce this review.

### 1.1 Source coverage

Every numbered line of the seven supplied runtime modules was reviewed, including diagnostic methods, fallback branches, configuration defaults, exception handlers, and asynchronous execution paths.

| File | Lines reviewed | Category A | Category B | Transfer assessment |
|---|---:|---|---|---|
| `src/visual_perception.py` | 1–1766 | Clean | Clean | Significant collision and tracking limitations |
| `src/prompts.py` | 1–562 | Clean | Clean | Generalizable instructions with execution-contract gaps |
| `src/harness_loop.py` | 1–2689 | Clean | Clean | Genuine streaming with substantial integration defects |
| `src/libero_env.py` | 1–1310 | Clean | Clean | Appropriate sensor boundary, incomplete motion admission |
| `src/fast_controller.py` | 1–1379 | Clean | Clean | Robot-indexed dynamics with unvalidated safety behavior |
| `src/vlm_client.py` | 1–1545 | Clean | Clean | Functional incremental parsing, incomplete execution integrity |
| `src/streaming_otg.py` | 1–1154 | Clean | Clean | Credible internal jerk limiting, incomplete emitted-command guarantees |
| **Total** | **10,405** | **0 violations** | **0 violations** | **5/10** |

Additional evidence reviewed:

- `git_info.txt`, including the supplied commit history and working-tree status.
- The entire supplied portion of `git_diff_src.patch`.

**Evidence limitation.** The supplied patch ends partway through the `harness_loop.py` diff, around the new line 1346. It does not contain complete diffs for all seven runtime files. The current source listings are complete, so the working-tree verdict is possible. A complete historical reconstruction of every modification is not.

### 1.2 Working tree versus base commit

HEAD `0966811` carries the commit subject describing SSE liftoff, C2 OTG, mid-flight tracking, and a pure-physics refactor. The working tree contains substantial subsequent modifications.

The supplied git status reports twelve modified Python files and one untracked evaluator file, `src/eval_disturbance.py`.

The following differences are directly established by the supplied patch.

| Area | Base revision | Current working tree | Audit consequence |
|---|---|---|---|
| Controller success feedback | Returned `task_success=env.check_success()` | Predicate-free `ProprioceptiveStepState` | Removes a direct oracle leak |
| Controller early termination | Exited phases and macros on simulator success | Uses measured convergence and watchdog receipts | Removes privileged termination |
| OSC inertia | Expanded live `mj_d.qM` with `mj_fullM` | Recomputes robot-indexed inertia using scratch data and `mj_mulM` | Removes live whole-scene inertia dependency |
| State equivalence testing | Included whole-scene snapshot and restoration helper | Helper removed | Reduces privileged-state access surface |
| Harness success checks | Included `_check_env_success` and `stop_on_env_success=True` | Neither remains in current harness | Removes policy-side success checks |
| Benchmark scoring | Previous success handling coupled to runtime | Supplied evaluator patch scores after `run_episode()` | Correct evaluator separation |
| Perception ablation | Could retain annotated imagery on fallback | Constructs raw images without active perception | Improves ablation integrity |
| Motion profiles | LIBERO-calibrated per-tick constants | SI-unit configuration and duration-based thresholds | Improves parameter portability, although original tuning persists |
| Disturbance injection | Performed through environment adapter | Supplied demo patch uses evaluator-only handle | Improves architectural separation |
| Streaming | Earlier harness lacked current integrated pathways in the shown diff | Incremental admission, OTG execution, and tracking | Substantial architectural implementation |

**Historical assessment.** The removed success-predicate and live-inertia accesses would have constituted blocking Category A findings under the requested protocol. They are absent from the supplied current implementations. Penalizing the current tree for deleted code would produce an incorrect verdict.

The untracked disturbance evaluator and other modules supplied only as partial diffs cannot receive independent full-source certification.

---

## 2. Executive Summary

**Skydive-RUA passes the specified anti-oracle and anti-overfitting audit.**

I found no current runtime path in the seven supplied modules that demonstrably consumes privileged simulator object state, articulation state, contact identities, live whole-scene inertia, or benchmark success predicates when operating in the intended `allow_sim_oracle=False` configuration.

The perception pipeline obtains object information through RGB-D unprojection, open-vocabulary segmentation, geometric fitting, and robot kinematics. The runtime contains no identifiable LIBERO brand dictionary, task-ID dispatch, asset-specific grasp-height table, fixed drawer travel, or predetermined knob rotation.

The current working tree also corrects particularly serious historical violations demonstrated in the patch.

However, the implementation does **not** establish the stronger claims of hardware readiness, strict emitted-command jerk guarantees, or fully reliable closed-loop streaming execution.

The most consequential remaining problems are:

1. The trajectory generator can project its output discontinuously after integration.
2. The harness can clear safety latches without independently verifying fault clearance.
3. Missing and stale force measurements can escape detection.
4. Grasp synthesis can promote collision-rejected candidates to feasible grasps.
5. The gateway admits some IK solutions based on position alone.
6. Streamed actions can execute before their consistency with the final response is established.
7. Macro completion can be mistaken for successful physical task completion.
8. The benchmark's nominal full preset disables mid-flight tracking by default.

These are substantial Category C defects. They do not establish simulator cheating or benchmark-specific overfitting.

### Verdict computation

| Blocking criterion | Critical | High | Blocking total |
|---|---:|---:|---:|
| Category A | 0 | 0 | 0 |
| Category B | 0 | 0 | 0 |
| **Combined** | **0** | **0** | **0** |

Under the requested deterministic verdict rule, the result is **`PASS`**.

**Publication recommendation.** The supplied code supports a qualified claim of simulator-oracle-free visual manipulation within the audited boundary. Claims of deployment-ready real-robot safety, formally guaranteed command continuity, or complete Skydive Streaming fidelity require further evidence and implementation changes.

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

**None detected in the current audited runtime under the specified oracle definition.**

The following analysis documents the potentially suspicious accesses investigated and why they do not constitute established violations.

### A.1 Oracle defaults and diagnostic isolation

**File:** `src/libero_env.py`  
**Lines:** 112–137, 484–517, 1152–1299.

The environment constructor explicitly defaults to:

`allow_sim_oracle: bool = False`

Reset calls `get_scene_entities()` only when this flag is true.

The following privileged diagnostic methods enforce `_assert_oracle_allowed()`:

| Method | Guard location | Privileged operation |
|---|---:|---|
| `_body_subtree_ids` | 1163 | Simulator body hierarchy traversal |
| `_compute_aabb_for_bodies` | 1184 | Ground-truth geometry and mesh bounding boxes |
| `get_scene_entities` | 1243 | Ground-truth object and fixture enumeration |

The guards execute before privileged data access, including before geometry cache reuse.

The diagnostic implementation unquestionably contains simulator-oracle code. Its presence is permissible because the audited visual mode blocks these methods explicitly.

**Assessment:** Clean.

**Residual architectural concern.** The public `sim` and `raw_env` properties at lines 249–255 expose considerably more capability than the policy needs. The seven supplied modules do not demonstrate misuse of that capability. A production implementation should provide a restricted sensor interface.

### A.2 RGB-D perception and hidden fallback investigation

**File:** `src/visual_perception.py`  
**Lines:** 173–203, 208–276, 281–309, 1337–1610, 1615–1766.

The primary observation pathway is:

`RGB image → SAM 3 detections → image masks → metric depth unprojection → point-cloud geometry → grasp synthesis`

The actual fallback mechanisms are:

- Alternative linguistic concept extraction.
- A second open-vocabulary foreground segmentation request.
- A detection rectangle when a pixel mask is unavailable.
- Neighborhood depth estimation for invalid individual pixels.
- Empty visual scene results when usable detections are absent.
- `found=False` when tracking cannot associate a candidate.

None of these branches calls a simulator object-state API.

The vision-server request at lines 281–309 transmits image data, visual concepts, and segmentation thresholds. It does not transmit object poses, task indices, simulator names, or benchmark predicates.

The second-pass visual discovery at lines 1365–1382 remains image-based.

**Assessment:** Clean.

The server implementation itself is outside the supplied seven-file source boundary.

### A.3 Simulator body and site identifiers

**Files:** `src/libero_env.py`, `src/fast_controller.py`  
**Lines:** `libero_env.py:382–471, 525–574`, `fast_controller.py:347–395, 464–465, 867–876`.

The runtime resolves robot-specific identifiers, including:

- `robot0_base`
- `robot0_link0` through `robot0_link7`
- `gripper0_grip_site`
- Robot gripper finger joints
- Robot actuator identifiers

These accesses are restricted to robot mounting, proprioception, self-masking, kinematics, and actuation.

The live robot-base transform represents mounting calibration. The end-effector site represents the measured TCP. The robot-link positions are reconstructed from encoder-populated scratch data.

No default-mode loop enumerates scene bodies to discover objects or fixtures.

**Assessment:** Clean under the expressly permitted robot-proprioception and calibrated-frame exceptions.

**Hardware replacement:** Obtain mounting transforms through calibration and reconstruct robot-link and TCP poses from the hardware robot model and encoder measurements.

### A.4 Whole-scene inertia and dynamics isolation

**File:** `src/fast_controller.py`  
**Lines:** 382–405, 461–522, 552–604.

This is a particularly important historical correction.

The old patch contains direct expansion of live simulator inertia through `mj_fullM(..., mj_d.qM)`.

The current controller instead:

1. Allocates a separate dynamics `MjData`.
2. Clears its generalized positions and velocities.
3. Copies robot arm and finger encoder values.
4. Recomputes kinematics, inertial quantities, and bias forces.
5. Applies `mj_mulM` to seven robot basis vectors.
6. Extracts the seven-dimensional robot inertia block.

It does not read live `mj_d.qM`, live whole-scene inertia, scene joint states, or contact solver impulses into the motion controller.

The underlying `MjModel` still describes the simulation scene. This is a weaker implementation boundary than an independently loaded robot-only model, but the supplied controller does not populate the scratch state with live non-robot configurations.

The use of finger encoder values also means the implementation is not literally a seven-input inverse-dynamics model. Finger position and velocity remain physically measurable robot proprioception, so this discrepancy is addressed in Category C.

**Assessment:** No demonstrated simulator-state leak.

### A.5 External-force estimation

**File:** `src/libero_env.py`  
**Lines:** 1011–1090.

The force observer reads:

- Arm `qpos` through robot indices.
- Arm `qvel` through robot indices.
- Arm `qfrc_actuator` through robot indices.
- Measured finger configuration and velocity.
- Encoder-derived acceleration.

The acceleration source is explicitly visible in `src/fast_controller.py:593–604`, where arm velocities immediately before and after the final simulation substep are differenced.

The inverse-dynamics residual is then calculated from scratch robot state.

No current use of the following forbidden signals was found:

- `qfrc_constraint`
- Simulator contact body identities
- Contact-pair geometry labels
- Direct contact solver forces
- Live simulator object acceleration
- Drawer or door joint state
- Live whole-scene inertia

Using actuator efforts and encoder-derived acceleration is explicitly permitted by the audit protocol.

The quality and calibration of the resulting force estimate remain separate questions.

**Assessment:** Clean.

### A.6 Success predicate leakage

**Files:** `src/libero_env.py`, `src/fast_controller.py`, `src/harness_loop.py`.

| Inspection point | Evidence | Result |
|---|---|---|
| Evaluator success method | `libero_env.py:576–581` | Exists as evaluator-facing method |
| Controller state | `fast_controller.py:167–178` | No success field |
| Controller tick return | `fast_controller.py:1124–1133` | Proprioceptive fields only |
| Controller phase and macro termination | `fast_controller.py:1155–1379` | No benchmark predicate |
| Harness finish decision | `harness_loop.py:2337–2361` | Model declaration |
| Harness macro termination | `harness_loop.py:2589–2599` | Model flag and execution receipt |
| Episode result | `harness_loop.py:2646–2689` | Benchmark success fields explicitly `None` |
| External scoring | Supplied `eval_libero.py` patch, new lines around 1411–1422 | Success checked after policy return |

No current policy-side call to `env.check_success()` was found.

The environment's ordinary-step fallbacks discard the return value of the simulator step. The supplied agent code does not branch on simulator reward, `done`, or task-success fields.

The `end_after_macro` decision is potentially unreliable, but its inputs are generated by the model and controller. It is not a privileged benchmark predicate.

**Assessment:** Clean.

### A.7 Prompt and VLM observation construction

**Files:** `src/prompts.py`, `src/vlm_client.py`, `src/harness_loop.py`  
**Lines:** `prompts.py:457–492`, `vlm_client.py:1353–1464`, `harness_loop.py:1872–1896, 2251–2276`.

The actual structured observation includes the natural-language instruction, robot TCP, gripper aperture, execution receipt, visual scene, belief, and step counter.

No benchmark task ID, BDDL predicate, ground-truth object transform, simulator success flag, or reward is explicitly included.

The scene compaction routine is permissive and would serialize unexpected non-private keys from another perception implementation. The current visual producer supplies no demonstrated privileged fields.

**Assessment:** Clean within the audited composition.

### Category A conclusion

The current seven-module implementation passes the requested simulator-oracle test.

This is a static finding about the supplied code. It does not independently certify third-party simulator internals, the external segmentation server, unreviewed callbacks, or alternate perception implementations.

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

**None detected that establish LIBERO-specific asset, layout, or task overfitting in the current audited runtime.**

There are numerous empirical thresholds and incomplete physical approximations. The evidence does not justify classifying each such limitation as benchmark manipulation.

### B.1 Object dictionaries, brand aliases, and language extraction

**Files:** `src/visual_perception.py`, `src/prompts.py`, `src/harness_loop.py`, `src/vlm_client.py`.

| Location | Mechanism | Assessment |
|---|---|---|
| `visual_perception.py:46–62` | Mechanical part vocabulary, broad foreground concepts, English stop words | General-purpose |
| `visual_perception.py:77–115` | Fallback English phrase extraction | General-purpose |
| `visual_perception.py:173–203` | Concept resolution and switch expansion | General mechanical association |
| `prompts.py:46–179` | Action splitting, noun cleanup, plural reduction | General linguistic heuristic |
| `prompts.py:107–112` | Drawer, cabinet, stove, burner, door and appliance affordances | Permitted part-whole expansion |
| `harness_loop.py:41–53` | Generic label recognition for visual crops | Presentation heuristic |
| `vlm_client.py:785–813` | Generic label recognition for crop inclusion | Presentation heuristic |

The foreground vocabulary contains broad packaging and geometric classes such as container, box, bottle, can, cylinder, tool, and object.

These classes are not tied to named benchmark assets. Their output is still conditioned on segmentation of the actual image.

No hardcoded LIBERO product-brand mapping, object-to-coordinate table, benchmark-specific synonym expansion, or suite-specific target selection was found.

The phrase **zero dictionary** should nevertheless be used carefully in a publication. The implementation contains several literal vocabularies and token maps. The defensible claim is that there is no identified benchmark-specific object dictionary.

### B.2 Grasp dimensions and geometric reasoning

**File:** `src/visual_perception.py`  
**Lines:** 33–44, 439–470, 595–660, 662–1107.

I explicitly inspected the following mechanisms for disguised asset specialization.

| Mechanism | Relevant lines | Assessment |
|---|---:|---|
| Maximum aperture and whole-grasp margin | 35–36 | Gripper-derived feasibility margin |
| Finger pad height and cavity depth | 37–41 | Hardware geometry assumptions |
| PCA oriented bounding box | 439–470 | General point-cloud geometry |
| Convex-axis fitting | 595–660 | Observed curvature and circle fitting |
| Depressed-interior detection | 691–723 | General concavity hypothesis |
| Edge-grasp selection | 732–855 | Local wall geometry and available aperture |
| Antipodal height slices | 878–940 | Finger-pad and palm-clearance geometry |
| Candidate axis alternatives | 965–977 | General collision avoidance |
| Finger and housing clearance | 1037–1065 | Approximate swept-volume reasoning |

No current branch assigns a grasp height based on the identity of a specific bottle, book, bowl, pot, package, or other LIBERO asset.

The convex-axis adjustment is derived from observed depth curvature, fitted geometry, and aperture bounds. It is not a predetermined hidden-back displacement keyed to an asset class.

The distinction between wide-object edge grasping and whole-object grasping is physically meaningful.

The collision-rejected fallback at lines 1081–1107 is a serious defect, discussed in Category C. It remains a general failure of feasibility reporting.

### B.3 Scene-layout priors

**Files:** `src/libero_env.py`, `src/visual_perception.py`, `src/streaming_otg.py`.

The effective current workspace defaults are:

- Symmetric X and Y bounds derived from nominal arm reach.
- A shoulder-centered reach sphere.
- A minimum base exclusion radius.
- A calibrated or visually estimated support plane.
- A shoulder-dependent vertical ceiling.
- Optional user-specified workcell bounds.

Relevant evidence:

- `libero_env.py:78–83, 141–156, 285–380, 395–424`
- `visual_perception.py:1391–1437, 1656–1682`
- `streaming_otg.py:138–145, 373–508`

The older asymmetric frontal bounds remain in the `libero_env.py:10–11` module documentation. They are not the active defaults at lines 81–83 or 142–156.

This distinction matters. A stale comment is insufficient evidence of an executed workspace hack.

**Assessment:** No current hardcoded LIBERO frontal-scene box detected.

### B.4 Articulated furniture and mechanism manipulation

**Files:** `src/visual_perception.py`, `src/prompts.py`  
**Lines:** `visual_perception.py:472–547, 1531–1552`, `prompts.py:223–226`.

The handle estimator:

- Samples local depth around the detected image mask.
- Fits a three-dimensional plane.
- Retains the full estimated normal.
- Withholds unreliable hypotheses.
- Marks motion-axis verification as false.

The system prompt distinguishes translating sliders, hinged panels, rotary controls, toggles, and linear presses.

It requests observed actuation geometry and guarded incremental interaction.

No fixed drawer displacement, prescribed microwave-door angle, known cabinet height, universal knob rotation, or benchmark-specific handle offset is present.

The distinction between a surface normal and an articulation axis is explicitly acknowledged.

**Assessment:** General articulated-manipulation reasoning.

The runtime does not fully implement the promised guarded force and torque interaction. That is a Category C limitation.

### B.5 Prompt motion recipes

**File:** `src/prompts.py`  
**Lines:** 185–240.

The prompt contains general macro patterns for pickup, transport, placement, lift-and-hold, and articulated interaction.

It also contains numerical assumptions, including:

- An approximately 80 mm gripper aperture.
- A nominal approximately 80 mm obstacle clearance.
- A nominal 10 mm placement margin.
- Parallel-jaw symmetry adjustments.
- A 90-degree alternative grasp orientation during recovery.

These are general physical and motion-planning heuristics. They do not encode a particular LIBERO furniture geometry or task solution.

The 90-degree retry concerns grasp orientation. It does not prescribe a universal 90-degree actuation of a knob, hinge, or other mechanism.

Their physical sufficiency is unproven and should be evaluated during transfer testing.

### B.6 Controller calibration inherited from LIBERO

**File:** `src/fast_controller.py`  
**Lines:** 634–700.  
**Historical evidence:** Supplied controller diff.

The historical patch explicitly describes the previous profiles as calibrated to LIBERO's simulated Panda OSC behavior.

Several current parameters are exact SI-unit conversions of those older values.

| Profile | Previous per-tick value | Current SI value at 50 ms |
|---|---:|---:|
| Fast axis advance | 0.0132 m | 0.264 m/s |
| Fast Euclidean advance | 0.0168 m | 0.336 m/s |
| Normal axis advance | 0.0110 m | 0.220 m/s |
| Normal Euclidean advance | 0.0135 m | 0.270 m/s |
| Precise axis advance | 0.0085 m | 0.170 m/s |
| Precise Euclidean advance | 0.0102 m | 0.204 m/s |

The change improves parameterization but does not demonstrate independently validated hardware calibration.

This is genuine evidence of simulator-specific controller tuning. The profiles are configurable and apply across tasks and objects. No connection to a particular benchmark asset, goal predicate, or furniture layout is established.

I therefore classify the inherited calibration as a transferability concern in Category C.

### B.7 Suite and task dispatch

**File:** `src/libero_env.py`  
**Lines:** 112–192.

Suite name, task ID, initial state index, benchmark task language, and BDDL path are used for benchmark initialization.

No supplied perception, prompt, VLM, controller, or trajectory-generation module selects behavior according to a LIBERO suite or task index.

The task language is a permitted input.

**Assessment:** Clean.

### Category B conclusion

The current working tree contains general robotics algorithms, linguistic heuristics, and inherited controller tuning. I found no sufficiently supported benchmark-specific shortcut that warrants a Category B issue.

This conclusion does not establish out-of-distribution performance. That requires experimental evidence.

---

## 5. Category C — Real-Robot Transferability & Skydive Streaming Fidelity

### Overall assessment

| Property | Assessment |
|---|---|
| **Real-robot transferability** | **5/10** |
| **Skydive Streaming status** | **`partial`** |
| Visual sensor abstraction | Strong |
| General grasp geometry | Promising, incomplete collision rejection |
| SSE First-Phase Liftoff | Implemented |
| Mid-flight target replacement | Implemented conditionally |
| Persistent OTG within macros | Implemented |
| Strict jerk guarantees on emitted commands | Unproven and contradicted by output projection |
| Hardware safety independence | Inadequate |
| Closed-loop terminal verification | Incomplete |
| Direct real-robot deployment readiness | Insufficient |

### Category C severity counts

| Severity | Count |
|---|---:|
| Critical | 2 |
| High | 9 |
| Medium | 5 |
| Low | 0 |
| **Total** | **16** |

These findings do not contribute to the prescribed Category A/B blocking count.

### 5.1 Architectural strengths

#### Genuine incremental streaming

`src/vlm_client.py:481–698, 831–1088, 1401–1545` implements an incremental phases parser, background HTTP execution, producer-side timestamps, asynchronous queue publication, and cooperative cancellation.

`src/harness_loop.py:1832–2161` consumes the first phase before awaiting the final normalized plan.

The implementation genuinely permits execution to overlap remaining decoding. It is substantially more than a conventional batch request followed by sequential motion.

#### Coherent target publication

`src/streaming_otg.py:157–342` uses frozen command snapshots and atomic reference replacement. Target pose, gripper state, speed scale, and revision can be read consistently through `snapshot()`.

This is a reasonable foundation for asynchronous command publication.

#### Explicit trajectory derivatives

`src/streaming_otg.py:733–867` maintains position, velocity, acceleration, orientation, angular velocity, and angular acceleration.

The internal translational integrator uses piecewise-constant jerk and exact cubic updates.

The retained derivative state is a meaningful improvement over restarting independent interpolations at every waypoint.

#### Sensor-based calibration

`src/libero_env.py:285–424, 586–717` implements calibrated metric depth, camera transforms, support-plane estimation, an explicit mounting frame, and forward projection.

The gateway rejects an invalid support plane when invoked.

#### Explicit visual geometry

The implementation contains actual geometric computations for grasp synthesis, handle normals, clearance, and multi-view depth fusion.

These components provide a credible starting point for real-world adaptation.

#### Historical removal of privileged termination

Current controller and harness receipts are separated from external benchmark outcomes.

This is an important experimental-integrity improvement.

---

## 5.2 Detailed Category C findings

### C-01 — Critical — Emitted trajectory can violate claimed continuity and workspace guarantees

**File:** `src/streaming_otg.py`  
**Lines:** 514–592, 788–838, 936–982.

**Issue**

The internal integrator bounds the jerk vector, but the actual emitted command is subsequently modified through `clamp_safety_envelope()`.

The resulting projected position is returned without reconciling `self.pos`, `self.vel`, or `self.acc` with the projected output.

Consequently:

- The internal derivative history need not describe the emitted command history.
- A projection can introduce a velocity or acceleration discontinuity.
- The internal trajectory can continue progressing behind an active boundary.
- Leaving a projected boundary can create an abrupt command change.

The internal braking calculations address the six axis-aligned workspace faces. They do not equivalently enforce braking feasibility for the base exclusion cylinder and shoulder reach sphere.

There is also a concrete constraint-composition defect. With the default shoulder at `[0, 0, 0.333]`, consider a candidate at `[0.14, 0, 1.293]`. The radius check initially accepts its horizontal radius. The subsequent sphere projection reduces that radius to approximately 0.1385 m, violating the 0.14 m base exclusion condition.

The earlier constraint is never rechecked.

**General real-robot replacement**

Use constrained trajectory generation that enforces position, velocity, acceleration, jerk, and workspace viability together. Include the exclusion cylinder, reach sphere, and calibrated workcell in the trajectory calculation.

Treat infeasible commands as controlled braking or rejection events. Verify bounds against the actual emitted sequence and the hardware interpolation interface.

### C-02 — Critical — Safety latch lifecycle and force telemetry are insufficiently enforced

**Files:** `src/harness_loop.py`, `src/streaming_otg.py`  
**Lines:** `harness_loop.py:999, 1154–1175, 1250–1291, 2002–2007, 2495–2499`, `streaming_otg.py:682–731, 984–1046`.

**Issue**

The harness clears the OTG safety latch and resets the OTG whenever a fresh turn is admitted.

There is no independent verification that the physical overload, invalid sensor condition, or obstructed state has cleared.

The harness also:

- Initializes `last_force` to zero at the start of each phase.
- Supplies the previous controller feedback to the OTG.
- Omits the force timestamp.
- Leaves `require_force_telemetry=False`.
- Returns from phase execution immediately following watchdog activation.

The OTG contains an active braking branch, but the harness does not guarantee continued servo execution until measured rest after a latch.

Furthermore, the support-plane safety latch at `streaming_otg.py:1003–1004` is conditional on `z_min is None`. The harness explicitly supplies `z_min`, so that independent protection does not activate for an invalid plane through this path. The enabled gateway still provides a separate protection.

`reset()` also defaults its preserved gripper command to fully open. A fault immediately after reset can therefore use an inappropriate gripper fallback when a payload is held.

**General real-robot replacement**

Implement a continuously running safety supervisor independent of planning and model inference. Require timestamped, finite safety measurements, preserve the actual safe gripper state, enforce controlled stopping to measured rest, and permit recovery only after verified fault clearance through an explicit recovery state machine.

### C-03 — High — Collision-rejected grasps are promoted to feasible grasps

**File:** `src/visual_perception.py`  
**Lines:** 1037–1107.

**Issue**

Candidates meeting all corridor and housing checks enter the primary candidate set.

Candidates failing those checks enter a penalized fallback set.

Lines 1093–1095 then perform:

`best_pt = fb_pt`

when no primary candidate survives.

Lines 1102–1105 subsequently set:

- `whole_grasp_feasible=True`
- `grasp_feasible=True`
- `grasp_point=...`

A candidate rejected because of finger obstruction, hand-housing interference, or excessive surrounding span can therefore become an explicitly feasible grasp.

The VLM receives no mandatory indication that the selected pose failed the implementation's own clearance criterion.

This is particularly hazardous on cluttered shelves and tightly packed real-world objects.

**General real-robot replacement**

Separate geometric feasibility from preference scoring. Reject candidates that violate hard collision constraints. If no valid grasp remains, return an explicit infeasible or uncertain state and request another observation or a different manipulation strategy.

### C-04 — High — IK admission can ignore orientation and path feasibility

**Files:** `src/libero_env.py`, `src/visual_perception.py`  
**Lines:** `libero_env.py:722–824, 826–905`, `visual_perception.py:549–564`.

**Issue**

The DLS solver tests position and orientation during normal convergence.

After exhausting its iterations, line 771 returns success solely when position error is below 32 mm.

The final orientation residual is discarded.

Additionally:

- Missing IK scratch data can produce unconditional success.
- The visual IK probe accepts targets within 0.72 m without solving IK.
- The preview evaluates waypoint poses without establishing collision-free connecting trajectories.
- The preview does not explicitly test complete robot self-collision or environmental swept volumes.

The system can admit an approximately reachable TCP position that requires an infeasible wrist orientation.

This is especially consequential for angled handles and constrained placements.

**General real-robot replacement**

Require simultaneous translational and rotational convergence, validate joint-limit margins and conditioning, and evaluate collision-free connecting paths with the robot, gripper, payload, and current obstacle representation. Treat unavailable IK validation as an admission failure.

### C-05 — High — The force observer and collision thresholds lack hardware validation

**Files:** `src/libero_env.py`, `src/fast_controller.py`, `src/streaming_otg.py`  
**Lines:** `libero_env.py:1011–1090, 1126–1128`, `fast_controller.py:641–647, 1036–1069`, `streaming_otg.py:361–365, 1009–1027`.

**Issue**

The observer is based on permitted measurements, but its equivalence to a calibrated Franka external-wrench estimator is unestablished.

The code:

- Zeroes residual components near mechanical joint limits.
- Incorporates finger positions and velocities into its dynamics calculations.
- Uses simulator model damping and armature parameters.
- Does not establish payload, friction, encoder-noise, or motor-effort calibration.
- Applies a damped pseudoinverse to estimate a Cartesian wrench.

The controller uses a 350 N nominal threshold and a 750 N hard threshold. The OTG defaults to 350 N with a derived 700 N hard limit. The environment fallback uses 350 N and 600 N.

These thresholds are inconsistent and have no supplied physical validation.

The fast controller's hard threshold also operates on filtered force. A large one-tick raw measurement can be attenuated before comparison.

At a 50 ms controller period and 120 ms filter time constant, the filter coefficient is approximately 0.294. A single large impulse following a near-zero estimate can therefore be substantially suppressed.

**General real-robot replacement**

Use a hardware-validated robot dynamics model and measured external joint-torque or wrench interface. Calibrate the observer across payloads, arm configurations, accelerations, and contact directions. Establish independently validated safety limits and retain a separate immediate fault-handling pathway for invalid or excessive raw measurements.

### C-06 — High — The servo is coupled to blocking inference, rendering, and network availability

**Files:** `src/harness_loop.py`, `src/visual_perception.py`  
**Lines:** `harness_loop.py:912–927, 1138–1165, 1226–1248, 1330–1408, 2072–2084`, `visual_perception.py:281–309`.

**Issue**

The main servo advances through a Python asynchronous execution loop.

Within the same execution pathway, the implementation performs synchronous:

- Camera observation acquisition.
- Rendering.
- HUD construction.
- Lookahead perception.
- Image encoding and vision-server access.

The vision-server request permits a timeout of 30 seconds.

The trajectory generator advances using configured `otg_dt=0.05`, independent of actual elapsed wall time.

`await asyncio.sleep(0)` enables cooperative scheduling but provides no physical servo deadline.

The harness can also finish one phase and await the next SSE event indefinitely relative to the servo period.

A simulator permits physics to pause during these operations. A real robot continues evolving.

**General real-robot replacement**

Run a dedicated deadline-monitored low-level servo with an independent clock. Exchange timestamped targets through bounded queues or snapshots. Move rendering, networking, vision inference, and planning away from the servo. Define a safe hold or braking policy for command starvation and missed deadlines.

### C-07 — High — Streamed execution is not reconciled with the final validated plan

**Files:** `src/vlm_client.py`, `src/harness_loop.py`  
**Lines:** `vlm_client.py:418–458, 481–698, 947–998, 1047–1056, 1141–1169`, `harness_loop.py:1901–1964, 2086–2161`.

**Issue**

The incremental parser emits individual phase elements while the final response remains incomplete.

The harness subsequently checks `plan.parse_ok`, but does not establish that:

- The streamed phases equal the final normalized phases.
- Their ordering and count match.
- All deltas belonged to the same function-call identity.
- The parser completed without a fault.
- The final response status is actually complete.

A concrete counterexample is a JSON object containing duplicate top-level `phases` keys. The incremental parser stops after the first array, whereas ordinary final JSON parsing can retain the later key.

Another counterexample is a malformed array separator. The incremental parser skips commas and whitespace without enforcing the complete array grammar, allowing phase publication before final JSON rejection.

A final parse failure cannot undo executed physical motion.

**General real-robot replacement**

Bind all incremental events to a single response and tool-call identity. Use a strict incremental grammar with duplicate-key rejection, contiguous phase sequencing, explicit parser-fault propagation, and final canonical-prefix equality checks.

Permit speculative execution only for independently safe, interruptible segments. Require stronger confirmation before contact-changing or irreversible actions.

### C-08 — High — Mid-flight target replacement loses obstacle context and target identity

**Files:** `src/visual_perception.py`, `src/harness_loop.py`  
**Lines:** `visual_perception.py:1615–1766`, `harness_loop.py:803–859, 1038–1148, 1620–1684, 1933–1974`.

**Issue**

The mid-flight tracker associates detections using proximity and confidence, with a default maximum horizontal jump of 0.40 m.

It lacks persistent appearance identity, robust multi-object association, and an explicit ambiguity rejection condition.

The grasp recomputation at `visual_perception.py:1745–1747` omits `scene_depth_pts` and `workcell_z_max`. Consequently, the normal fused-depth corridor and housing checks are unavailable during this recomputation.

The harness then applies the result to a turn-wide tracking context.

Additional defects include:

- `is_fixture=False` is assigned broadly by the visual producer.
- The target matcher excludes fixtures through that unreliable field.
- The tracking context is not explicitly reset for subsequent objects in a chained macro.
- A `move` hot-swap can replace transit height with the grasp-point height.
- A propagated batch-plan adjustment occurs after the original batch gateway preview.

A real scene containing two similar containers and an intervening obstacle provides a plausible failure case.

**General real-robot replacement**

Use persistent instance tracking with appearance, depth consistency, uncertainty, and temporal association. Recompute clearance against the complete latest obstacle representation. Bind each update to a specific manipulation subgoal and revalidate every modified downstream segment before execution.

### C-09 — High — Gripper actuation begins before verified TCP arrival

**Files:** `src/harness_loop.py`, `src/streaming_otg.py`  
**Lines:** `harness_loop.py:915–933, 1154–1165, 1411–1436`, `streaming_otg.py:1063–1072`.

**Issue**

The harness publishes the new gripper target at phase entry.

The OTG immediately returns the snapshot's target gripper command, which is passed to the controller on every tick.

The later `tcp_arrived` check controls convergence accounting. It does not prevent the gripper command from being issued while the arm is still approaching.

Thus a sufficiently displaced grasp or release phase can close early or release a payload before reaching the intended support.

The release arrival criterion also permits positional error up to the configured 65 mm touchdown allowance.

**General real-robot replacement**

Separate transport, contact acquisition, gripper actuation, and verification into explicit controller states. Preserve the previous gripper command until measured TCP pose, orientation, velocity, and clearance satisfy the appropriate transition conditions.

### C-10 — High — Nonconverged phases can produce an `OK` execution receipt

**File:** `src/harness_loop.py`  
**Lines:** 995, 1410–1499, 1572, 1681–1693.

**Issue**

For OTG motion, the timeout branch reports failure only when the phase is a gripper phase or the remaining position error exceeds 50 mm.

A non-gripper phase can therefore time out with:

- A 40 mm position error.
- An unacceptable orientation residual.
- Excessive residual velocity.

It can then fall through to ordinary completion.

The non-OTG path initializes `phase_converged` to true, and trajectory exhaustion does not require a final measured convergence check.

The loaded-descent touchdown branch also accepts low displacement near the intended goal without requiring positive evidence that the payload contacted the correct support surface. An obstruction can satisfy this condition.

**General real-robot replacement**

Require explicit convergence or independently verified contact termination for every phase. Measure position, rotation, linear and angular velocity, and task-appropriate gripper state. Report deadline expiry as a distinct failure whenever the required condition remains unsatisfied.

### C-11 — High — Agent-declared completion can bypass physical outcome verification

**Files:** `src/prompts.py`, `src/harness_loop.py`, `src/vlm_client.py`  
**Lines:** `prompts.py:236–240, 300–306`, `harness_loop.py:2501–2503, 2559–2565, 2589–2599`, `vlm_client.py:435–458`.

**Issue**

The model can set `end_after_macro=True`, causing the harness to declare success after an `OK` execution receipt.

The runtime does not independently verify the prompt's restrictions on single-object tasks, enclosures, articulation, or multi-object macros.

It also accepts the additional `finish_if_clean` argument, which is neither included in the declared schema nor strictly type-validated by the client.

The controller can complete every waypoint while:

- Transporting the wrong object.
- Releasing outside the intended support.
- Dropping a payload that escaped width monitoring.
- Leaving an object unstable.
- Failing to achieve the requested spatial relation.

The externally evaluated benchmark success field remains independent. The defect affects agent reliability and interpretation of completion metrics.

**General real-robot replacement**

Require post-action sensor evidence for physical success. Verify object identity, placement, support, stability, and requested gripper state. Enforce terminal-policy eligibility programmatically and reject undeclared termination aliases.

### C-12 — Medium — Pixel-query coordinates are inconsistent with transmitted image resolution

**Files:** `src/prompts.py`, `src/vlm_client.py`, `src/visual_perception.py`  
**Lines:** `prompts.py:314–327, 395–435, 495–555`, `vlm_client.py:716–722`, `visual_perception.py:229–276`.

**Issue**

The pixel-query tool explicitly requests native camera coordinates.

The default VLM client downsizes:

- Third-person imagery from 640 × 480 to a maximum side of 512 pixels.
- Wrist imagery from 512 × 512 to a maximum side of 320 pixels.

The structured observation does not supply the original and transmitted dimensions or a coordinate transformation.

The unprojection function interprets supplied pixel coordinates directly against native-resolution depth.

For example, a third-person center at transmitted coordinates `(256, 192)` corresponds to native coordinates `(320, 240)` under the default resize. No inverse transformation is applied.

This introduces systematic spatial error whenever the model uses displayed-image coordinates.

**General real-robot replacement**

Define queries using normalized image coordinates or return explicit native-to-transmitted transforms with each image. Bind queries to a timestamped frame and reject out-of-range samples instead of silently clamping them.

### C-13 — Medium — Hardware-equivalence and motion-profile claims exceed supplied evidence

**Files:** `src/fast_controller.py`, `src/libero_env.py`  
**Lines:** `fast_controller.py:1–16, 382–405, 483–522, 634–700, 975–1003`, `libero_env.py:1011–1076`.

**Issue**

The historical diff establishes that several current velocity profiles are direct conversions of earlier LIBERO-calibrated per-tick values.

The controller also retains normalized OSC scaling factors of 0.05 m and 0.50 rad, simulator-specific stepping, and a simulator-derived robot dynamics model.

Both the OSC and force observer populate finger encoder information in their scratch dynamics calculations. This is physically observable, but it exceeds a literal seven-arm-encoder-only dynamics implementation.

The former full-state numerical equivalence helper was removed. The supplied material consequently provides no current independent numerical demonstration of the stated bit-exact equivalence.

**General real-robot replacement**

Separate simulator and hardware control adapters, use a documented robot-only dynamics model, establish the exact encoder and tool-state contract, and independently validate controller gains, command scaling, tracking error, and force residuals on recorded hardware data.

### C-14 — Medium — Streaming lookahead and benchmark feature activation are incomplete

**File:** `src/harness_loop.py`  
**Lines:** 62–104, 947–967, 1832–1836, 2022–2023, 2508–2534.  
**Additional evidence:** Supplied `src/eval_libero.py` patch, `build_ablation_config` and `build_arg_parser`.

**Issue**

The streaming execution branch explicitly supplies:

`can_prefetch_fn=(lambda: False)`

Therefore next-turn lookahead cannot activate during ordinary streamed execution.

The batch pathway supports it, but the nominal full streaming architecture does not combine both capabilities.

Separately, although `HarnessConfig.enable_midflight_hotswap` defaults to true, the supplied evaluator patch defines `enable_midflight_hotswap=False` and exposes a `store_true` CLI switch. The nominal full benchmark preset passes this disabled default into the harness.

The advertised full preset consequently does not exercise live mid-flight target tracking unless explicitly requested.

**General real-robot replacement**

Expose and record the effective execution configuration for every episode. Enable safe lookahead after terminal intent and the final phase are established. Report streaming liftoff, lookahead, and tracking as distinct enabled and actually exercised capabilities.

### C-15 — Medium — Streaming telemetry does not consistently measure actual physical overlap

**Files:** `src/harness_loop.py`, `src/vlm_client.py`  
**Lines:** `harness_loop.py:1150–1165, 1901–1916, 2104–2145, 2175–2200, 2610–2665`, `vlm_client.py:937–945, 1466–1489`.

**Issue**

Several measurement definitions can distort performance interpretation.

- A streaming liftoff is counted immediately upon first-phase dequeue, before gateway acceptance.
- The first-command timestamp is recorded before OTG computation and controller dispatch.
- The overlap calculation subtracts aggregate queue and HUD durations even when they occur outside the actual overlap interval.
- Lookahead completion is measured when the harness awaits the result, which can be later than producer completion.
- TTFT may include initial output-item metadata.
- Simulation motion time is estimated from step counts and frequency, while actual execution wall time can differ substantially.

Producer-side completion timestamps are a positive improvement, but the aggregate measurements do not yet establish physical latency hiding.

**General real-robot replacement**

Timestamp sensor capture, inference dispatch, phase emission, gateway acceptance, hardware command acknowledgment, measured motion onset, and completion separately. Compute overlap through interval intersections and distinguish attempted streaming from successfully executed liftoff.

### C-16 — Medium — Calibration robustness, visual association, and sensor uncertainty remain incomplete

**Files:** `src/libero_env.py`, `src/visual_perception.py`, `src/harness_loop.py`  
**Lines:** `libero_env.py:285–424, 605–691`, `visual_perception.py:1352–1360, 1389–1489, 1568–1596`, `harness_loop.py:701–763, 1837–1846`.

**Issue**

The supplied implementation has credible geometric foundations but several real-world limitations.

- The support-plane estimator assumes a horizontal surface.
- Explicit calibration assigns fixed confidence and extent metadata without measurement evidence.
- Camera observations have no explicit capture timestamps.
- Multi-view fusion uses a spatial footprint without robust cross-view instance association.
- A 105 mm robot-link exclusion radius can remove legitimate grasped or nearby objects.
- Visual object IDs are regenerated by sorting each scene.
- Scene displacement is estimated by greedy matching using hand-selected label and color penalties.
- The initial planning observation omits wrist imagery regardless of scene ambiguity.

These conditions limit reliable detection of small displacements, object identity preservation, occluded payloads, and physical outcome verification.

**General real-robot replacement**

Use timestamp-synchronized RGB-D and encoder measurements, robust plane fitting with orientation and covariance, calibrated robot silhouette masking, persistent instance tracks, uncertainty-aware data association, and active selection of additional observations when confidence is insufficient.

---

## 5.3 Skydive Streaming fidelity matrix

| Architectural requirement | Status | Evidence |
|---|---|---|
| Streaming-first function schema | Implemented | `prompts.py:270–312` |
| Incremental SSE phase extraction | Implemented | `vlm_client.py:481–698` |
| Background producer thread | Implemented | `vlm_client.py:1491–1545` |
| First-phase execution before full decode | Implemented | `harness_loop.py:1901–2013` |
| Cooperative stream cancellation | Implemented | `vlm_client.py:169–178`, `harness_loop.py:2053–2065` |
| Per-streamed-phase gateway preview | Implemented | `harness_loop.py:1975–1997` |
| Final streamed-plan consistency | Incomplete | `harness_loop.py:2149–2161` |
| Persistent OTG across phases | Implemented within a turn | `harness_loop.py:1726–1749, 2002–2007` |
| Derivative continuity across planning turns | Incomplete | OTG reset at fresh-turn admission |
| Internal bounded-jerk integration | Implemented | `streaming_otg.py:788–867` |
| Bounded jerk on actual emitted commands | Incomplete | `streaming_otg.py:963–982` |
| Live RGB-D target tracking | Implemented conditionally | `visual_perception.py:1615–1766` |
| Asynchronous target replacement | Implemented | `harness_loop.py:1038–1148` |
| Downstream target propagation | Partial | `harness_loop.py:836–859` |
| Obstacle-aware replacement verification | Incomplete | `visual_perception.py:1745–1747` |
| Lookahead during streamed execution | Disabled | `harness_loop.py:2023` |
| Independent continuous hardware servo | Missing | `_execute_single_phase` |
| Persistent fault latch with verified recovery | Incomplete | `harness_loop.py:2002–2007, 2495–2499` |
| Timestamped safety telemetry enforcement | Incomplete | `streaming_otg.py:984–1031` |

**Streaming conclusion:** The architecture contains functioning SSE liftoff, persistent within-turn trajectory state, and visual retargeting. Their integration remains incomplete, particularly around command integrity, safety supervision, trajectory constraints, and simultaneous feature activation.

---

## 5.4 Per-module real-robot assessment

| Module | Score | Assessment |
|---|---:|---|
| `src/visual_perception.py` | 6/10 | Strong sensor-grounded geometry. Collision fallback, tracking identity, depth uncertainty, and self-masking require substantial improvement. |
| `src/prompts.py` | 7/10 | Generalizable physical guidance without identifiable benchmark recipes. Pixel conventions, verification authority, and contact-control assumptions require refinement. |
| `src/harness_loop.py` | 4/10 | Genuine streaming execution. Blocking operations, safety-latch resets, premature gripper action, incomplete convergence, and disabled streaming lookahead materially limit deployment. |
| `src/libero_env.py` | 6/10 | Appropriate visual/proprioceptive boundary and support-plane validation. Endpoint-only IK and simulator-specific interfaces require replacement or strengthening. |
| `src/fast_controller.py` | 5/10 | Robot-indexed operational-space control and encoder-derived force estimation are conceptually transferable. Physical calibration and independent safety validation are absent. |
| `src/vlm_client.py` | 6/10 | Credible streaming producer with defensive parsing and cancellation. Incremental/final plan consistency and command-contract enforcement remain incomplete. |
| `src/streaming_otg.py` | 5/10 | Useful standalone trajectory-generation foundation. Output projection, constraint composition, and incomplete telemetry enforcement invalidate unconditional safety claims. |

The overall score is risk-weighted. Safety-critical integration defects receive greater weight than isolated module quality.

---

## 5.5 Required reproducibility experiments

No results for the following experiments were supplied or generated during this text-only audit.

| Priority | Experiment | Required evidence |
|---|---|---|
| P0 | Oracle-access instrumentation | No forbidden live scene reads or success-predicate calls during visual-policy execution |
| P0 | Hidden-state counterfactual | Identical permitted sensor inputs and robot state produce identical policy behavior despite changes to hidden simulator state |
| P0 | Empty and failed perception | No privileged fallback when masks, depth, or segmentation responses are unavailable |
| P0 | Emitted-command derivative testing | Verified bounds on actual output under reversals, boundary approaches, lag, and hot-swaps |
| P0 | Persistent safety-fault injection | Continued safe stopping and blocked recovery while faults remain active |
| P0 | Gripper timing verification | No premature closure or release under delayed TCP convergence |
| P0 | Streaming corruption tests | Safe handling of malformed phases, duplicate keys, missing deltas, incomplete responses, and plan disagreement |
| P1 | IK and collision testing | Orientation, self-collision, payload clearance, and connecting-path validation |
| P1 | Multi-object disturbance testing | Correct identity retention among similar distractors and changing occlusions |
| P1 | Camera calibration perturbation | Quantified robustness to depth noise, spatial calibration error, and timestamp skew |
| P1 | Unseen-object and furniture transfer | Performance across novel shapes, scales, packaging, orientations, articulation types, and workcell layouts |
| P1 | Streaming ablation | Independently controlled SSE, OTG, tracking, lookahead, and batch execution |
| P1 | Hardware-in-the-loop timing | Actual command deadlines, measured motion onset, inference overlap, and recovery latency |
| P2 | Controller equivalence regression | Independent numerical comparison between accelerated stepping and the reference controller under identical initial conditions |

Hardware experiments should follow resolution and independent validation of the critical safety findings.

---

## 6. Final Area Chair Decision

### Anti-hack verdict — `PASS`

The supplied current source satisfies the user's binary anti-oracle and anti-overfitting decision criterion.

- **Category A blocking issues:** 0
- **Category B blocking issues:** 0
- **Combined blocking issues:** 0

The implementation deserves credit for removing direct benchmark-success feedback and live whole-scene inertia expansion from the historical controller, and for maintaining sensor-derived visual geometry throughout the audited perception pathways.

### Real-robot transferability — `5/10`

The architecture is a credible research prototype. Its hardware readiness remains unestablished.

The strongest publication claims supported by this review concern visual grounding, permitted proprioceptive feedback, and implemented incremental streaming.

The following claims require revision or additional evidence:

- Fully hardware-ready manipulation.
- Unconditional C2 continuity of emitted commands.
- Guaranteed bounded jerk throughout safety intervention.
- Independently enforced hardware safety.
- Reliable terminal success verification.
- Simultaneous activation of all advertised streaming features.
- Independently demonstrated bit-exact controller equivalence.

**Final determination:** The anti-hack gate passes. The real-robot deployment and complete streaming-fidelity claims remain insufficiently substantiated.

---

## 7. Machine-Readable Audit Summary

```json
{
  "verdict": "PASS",
  "blocking_issue_count": 0,
  "summary": "Complete static inspection of the seven supplied current runtime modules found no demonstrated simulator-state oracle leak or LIBERO-specific task, asset, brand, or layout shortcut. The supplied historical diff confirms removal of policy-side benchmark success checks and live whole-scene inertia expansion. Genuine incremental SSE liftoff, robot-indexed dynamics, RGB-D geometry, and visual target replacement are implemented. Real-robot readiness remains limited by safety-latch handling, emitted-command projection, collision-feasibility fallbacks, incomplete convergence checks, premature gripper actuation, and streaming integrity defects. The supplied patch is truncated and no runtime or hardware experiments were performed. Model and reasoning fields reproduce the requested audit metadata and are not independently verified backend provenance.",
  "model": "gpt-6.3-astra",
  "reasoning_effort": "high",
  "sim_oracle_issues": [],
  "overfitting_rule_hacks": [],
  "real_robot_transferability": {
    "score_1_to_10": 5,
    "skydive_streaming_status": "partial",
    "strengths": [
      "Default allow_sim_oracle=False with guarded diagnostic scene and geometry access.",
      "Pure RGB-D segmentation, calibrated depth unprojection, PCA geometry, convex-axis fitting, and local cavity reasoning.",
      "No identified benchmark-specific brand dictionaries, task-ID policies, fixed furniture geometry, or universal mechanism strokes.",
      "Current policy and controller omit simulator success predicates, with external post-episode scoring shown in the evaluator patch.",
      "Robot-indexed scratch dynamics and encoder-derived acceleration replace live whole-scene inertia expansion.",
      "Incremental SSE phase parsing, asynchronous queue publication, first-phase execution, and cooperative cancellation are implemented.",
      "Coherent command snapshots and persistent within-turn trajectory derivative state.",
      "Explicit internal jerk limiting and cubic integration.",
      "Live RGB-D target tracking and conditional mid-flight target replacement.",
      "Calibrated support-plane estimation and gateway rejection of invalid support-plane calibration."
    ],
    "gaps": [
      {
        "severity": "critical",
        "file": "src/streaming_otg.py",
        "line_or_symbol": "514-592, 788-838, 936-982",
        "issue": "Post-integration safety projection can change emitted positions without reconciling internal derivatives. Sequential constraint projection can also invalidate an earlier constraint, including the base exclusion radius.",
        "recommendation": "Enforce jerk, acceleration, velocity, stopping feasibility, and intersecting workspace constraints within trajectory generation. Validate the actual emitted command sequence."
      },
      {
        "severity": "critical",
        "file": "src/harness_loop.py",
        "line_or_symbol": "999, 1154-1175, 1250-1291, 2002-2007, 2495-2499; src/streaming_otg.py:682-731, 984-1046",
        "issue": "Fresh-turn admission clears safety latches without verified fault clearance. Force freshness is not required, phase-local force starts at zero, explicit z_min bypasses the OTG invalid-plane latch, and continued braking to rest is not guaranteed.",
        "recommendation": "Use an independent continuous safety supervisor with mandatory timestamped telemetry, persistent fault latching, verified controlled stopping, preserved gripper state, and explicit verified recovery."
      },
      {
        "severity": "high",
        "file": "src/visual_perception.py",
        "line_or_symbol": "1037-1107, _synthesize_grasp_from_pointcloud",
        "issue": "When all primary grasps fail collision checks, a penalized fallback candidate can be returned with grasp_feasible=True despite finger, housing, or span interference.",
        "recommendation": "Keep hard collision constraints separate from preference scoring and return infeasible or uncertain when no collision-free candidate survives."
      },
      {
        "severity": "high",
        "file": "src/libero_env.py",
        "line_or_symbol": "722-824, 826-905; src/visual_perception.py:549-564",
        "issue": "The IK iteration-exhaustion fallback accepts position error below 32 mm without checking orientation. Missing IK data and short-range perception probes can also return unconditional feasibility. Endpoint admission does not establish swept-path safety.",
        "recommendation": "Require simultaneous pose convergence, valid joint margins, conditioning checks, and collision-free connecting paths. Reject unavailable validation."
      },
      {
        "severity": "high",
        "file": "src/fast_controller.py",
        "line_or_symbol": "641-647, 1036-1069; src/libero_env.py:1011-1090, 1126-1128; src/streaming_otg.py:361-365, 1009-1027",
        "issue": "The external-force estimate lacks hardware calibration. Collision thresholds differ between pathways, joint-limit residual components are suppressed, and the fast controller applies its hard threshold to filtered force.",
        "recommendation": "Validate a robot-only wrench observer with hardware measurements, payload compensation, and independently established safety limits. Handle invalid or excessive raw measurements through a separate immediate fault path."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "912-927, 1138-1165, 1226-1248, 1330-1408, 2072-2084; src/visual_perception.py:281-309",
        "issue": "Synchronous rendering, observation capture, perception, and streamed-phase waits share the servo execution pathway. Configured integration time does not necessarily match physical elapsed time.",
        "recommendation": "Run a deadline-monitored independent servo and move inference, rendering, and networking to separate workers. Implement safe command-starvation behavior."
      },
      {
        "severity": "high",
        "file": "src/vlm_client.py",
        "line_or_symbol": "418-458, 481-698, 947-998, 1047-1056, 1141-1169; src/harness_loop.py:1901-1964, 2086-2161",
        "issue": "Streamed phases are executed without final canonical-prefix equality checks, strict duplicate-key rejection, complete tool-call identity binding, or mandatory completed-response status.",
        "recommendation": "Bind incremental events to one response and function call, enforce a strict grammar and contiguous sequence, propagate parser faults, compare streamed and final phases, and restrict speculative execution to independently safe segments."
      },
      {
        "severity": "high",
        "file": "src/visual_perception.py",
        "line_or_symbol": "1615-1766; src/harness_loop.py:803-859, 1038-1148, 1620-1684, 1933-1974",
        "issue": "Mid-flight association relies on proximity and confidence without robust instance identity. Grasp recomputation omits the full scene-depth obstacle context. Turn-wide updates can alter unrelated downstream phases and replace transit height with grasp height.",
        "recommendation": "Use persistent uncertainty-aware tracking, complete obstacle-aware grasp recomputation, subgoal-specific target revisions, and admission of every modified downstream segment."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "915-933, 1154-1165, 1411-1436; src/streaming_otg.py:1063-1072",
        "issue": "The gripper target is applied immediately at phase entry. TCP arrival controls convergence accounting but does not gate actual grasp or release actuation.",
        "recommendation": "Separate transport and gripper actuation states. Issue closure or opening only after measured pose, velocity, orientation, and clearance conditions are satisfied."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "995, 1410-1499, 1572, 1681-1693",
        "issue": "Non-gripper OTG timeouts can return clean completion when position error is at most 50 mm despite failed orientation or velocity convergence. Non-OTG exhaustion and ambiguous touchdown can also pass without sufficient verification.",
        "recommendation": "Require explicit measured convergence or independently verified contact termination for every phase and return a failure receipt on unsatisfied deadlines."
      },
      {
        "severity": "high",
        "file": "src/harness_loop.py",
        "line_or_symbol": "2501-2503, 2559-2565, 2589-2599; src/prompts.py:236-240, 300-306; src/vlm_client.py:435-458",
        "issue": "An OK macro receipt can trigger agent-declared success without physical outcome verification. Prompt-only eligibility restrictions and the undeclared finish_if_clean alias are not rigorously enforced.",
        "recommendation": "Verify physical goal conditions with fresh sensor evidence, enforce terminal eligibility programmatically, and reject undeclared termination fields."
      },
      {
        "severity": "medium",
        "file": "src/prompts.py",
        "line_or_symbol": "314-327, 395-435, 495-555; src/vlm_client.py:716-722; src/visual_perception.py:229-276",
        "issue": "The VLM receives resized images while query_3d_point expects native-resolution pixels. The observation lacks an explicit resize transform and unprojection silently clamps coordinates.",
        "recommendation": "Use normalized image coordinates or explicit native-to-transmitted coordinate transforms tied to the captured depth frame."
      },
      {
        "severity": "medium",
        "file": "src/fast_controller.py",
        "line_or_symbol": "1-16, 382-405, 483-522, 634-700, 975-1003; src/libero_env.py:1011-1076",
        "issue": "SI-unit motion profiles retain historical LIBERO controller tuning. Simulator-normalized command scaling and a dynamics model incorporating finger encoders do not establish literal seven-arm-encoder-only hardware equivalence or the claimed numerical equivalence.",
        "recommendation": "Separate simulator and hardware adapters, specify the robot-only dynamics input contract, and independently validate gains, scaling, dynamics, and force residuals using hardware data."
      },
      {
        "severity": "medium",
        "file": "src/harness_loop.py",
        "line_or_symbol": "62-104, 947-967, 1832-1836, 2022-2023, 2508-2534; supplied src/eval_libero.py patch, build_ablation_config and build_arg_parser",
        "issue": "The streamed execution path explicitly disables next-turn lookahead. The supplied benchmark evaluator defaults mid-flight tracking to disabled even for its nominal full streaming preset.",
        "recommendation": "Record effective feature flags, implement safe streaming-compatible lookahead, and independently report activation and exercise of streaming, tracking, and prefetch."
      },
      {
        "severity": "medium",
        "file": "src/harness_loop.py",
        "line_or_symbol": "1150-1165, 1901-1916, 2104-2145, 2175-2200, 2610-2665; src/vlm_client.py:937-945, 1466-1489",
        "issue": "Streaming liftoff is counted before admission, the first command timestamp precedes dispatch, and overlap calculations can include or subtract time outside the actual motion-decode intersection.",
        "recommendation": "Measure producer, admission, hardware acknowledgment, motion onset, and completion timestamps independently. Compute exact overlap intervals and distinguish attempted from executed liftoff."
      },
      {
        "severity": "medium",
        "file": "src/libero_env.py",
        "line_or_symbol": "285-424, 605-691; src/visual_perception.py:1352-1360, 1389-1489, 1568-1596; src/harness_loop.py:701-763, 1837-1846",
        "issue": "Horizontal-plane assumptions, missing sensor timestamps, approximate cross-view fusion, broad robot-link masking, regenerated object IDs, and greedy scene association weaken robustness to calibration error, occlusion, and object ambiguity.",
        "recommendation": "Use synchronized sensor frames, uncertainty-aware plane calibration, calibrated robot silhouettes, persistent instance tracking, robust cross-view association, and active additional viewpoints."
      }
    ],
    "module_assessments": {
      "src/visual_perception.py": "6/10. Sensor-grounded RGB-D geometry without detected oracle or asset-specific rules. Collision-rejected fallback grasps, identity association, and incomplete tracking-time clearance checks limit transfer.",
      "src/prompts.py": "7/10. General physical and linguistic reasoning without identified LIBERO-specific recipes. Native-pixel conventions, terminal verification, and contact-control assumptions require improvement.",
      "src/harness_loop.py": "4/10. Genuine SSE liftoff and conditional retargeting. Blocking servo operations, automatic safety-latch reset, premature gripper commands, incomplete convergence, and disabled streaming lookahead materially limit hardware readiness.",
      "src/libero_env.py": "6/10. Appropriate visual and proprioceptive boundary with calibrated support-plane handling. Incomplete six-dimensional IK admission, missing swept-path validation, and simulator-specific integration remain significant gaps.",
      "src/fast_controller.py": "5/10. Robot-indexed scratch dynamics and encoder-derived residuals are conceptually transferable. Hardware force calibration, consistent safety limits, motion-profile validation, and numerical equivalence evidence remain insufficient.",
      "src/vlm_client.py": "6/10. Functional incremental SSE producer, background execution, cooperative cancellation, and structured phase normalization. Stream-to-final-plan integrity and strict command-contract enforcement need strengthening.",
      "src/streaming_otg.py": "5/10. Credible standalone internal jerk-limited integration and coherent target snapshots. Post-integration projection, incomplete constraint composition, optional safety telemetry, and recovery semantics prevent unconditional emitted-command and hardware-safety guarantees."
    }
  }
}
```