# PROJECT ATLAS — Engineering Summary (What, Why, Where, When & How)

## 1. Project Introduction (What, Why, Where, When & How)

### What It Is
PROJECT ATLAS is an autonomous robotics engineering assessment built around the ATLAS-6R 6-axis industrial robot arm (plus an independent Level 3 computer-vision track). Our goal in Levels 1–2 is to build a deterministic, collision-free, fault-resilient mission controller that picks up an Energy Module (`EM-01`, `0.07 × 0.07 × 0.08 m`) from Source Station A and places it accurately onto Processing Station B across changing 3D obstacles, bounded sensor noise, and hardware faults.

### Why It Exists
Industrial robot cells rarely stay static: maintenance teams install new barriers (`#MC-412`), stations shift, optical sensors drift (`±10 mm`), pneumatic grippers slip intermittently, and shift logs accumulate contradictory assumptions. Rather than hardcoding fixed coordinates or blindly copying old shift notes, the controller must sense the workcell dynamically, verify every trajectory before moving, recover from faults, and balance cycle time against physical safety.

### Where Everything Lives
- **Candidate Code (editable, submitted):**
  - `candidate/controller/missionController.js` — Main mission execution loop (`runMission`).
  - `candidate/strategies/motionPlanner.js` — Dynamic 3D IK + swept-collision motion planner.
  - `candidate/black-box/` — Persistent Level 2 shift handover (`handover.json`, `store.js`, `HANDOVER.md`).
  - `candidate/experiments/` — Custom scenario (`custom_staggered_maze.json`), baseline metrics, and optimization notes (`OPTIMIZATION_NOTES.md`).
  - `candidate/vision/` — Level 3 computer-vision pipeline (`grounder.py`, `segmenter_tracker.py`, `runner.py`, `test_and_benchmark.py`, `.env.example`, `requirements.txt`, `sample_clip.mp4`, `out/`).
  - `candidate/notes/` — Engineering questionnaire answers (`level-01-answers.md`, `level-02-answers.md`, `level-03-answers.md`).
  - `assessment/results.json` — Official local validation record for Levels 1–2.
- **Protected Canonical Core (never modified):** `packages/` (`robot-model`, `kinematics`, `collision-engine`, `simulation-engine`, `robot-tools`) and `scenarios/public/`.

### How & When It Runs
- **Headless CLI (Levels 1–2)** (`npm run sim`, `npm run benchmark`, `npm run validate`): Runs bit-for-bit deterministically on Node.js (`>= 20`) using Mulberry32 seeded PRNGs.
- **3D Web Dashboard (Levels 1–2)** (`npm run dev` on `http://localhost:5173/`, production bundle via `npm run build`): Uses the exact same pure-ES controller and simulation engine rendered in Three.js, so any Node-only imports (`fs`, `path`) inside browser-loaded modules are disallowed unless gated.
- **Level 3 CV Pipeline (Independent)** (`py -m candidate.vision.runner`, `py candidate/vision/test_and_benchmark.py`): Pure Python (`OpenCV` + `NumPy` + `Requests`) running on CPU (`>= 15 FPS` target), configured for live VLM grounding via `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (or offline `--mode mock`).
- **Physics & Constraints enforced by `packages/`:**
  - **World frame:** Origin `[0, 0, 0]` at robot base on table `z = 0`; `+X` forward, `+Y` left, `+Z` up. Home joints `[0, 0, 0, 0, π/2, 0]` place TCP at `[0.38, 0, 0.60]` pointing straight down (`dTool = 0.14 m`).
  - **Swept collision checking:** Every move checks intermediate configurations across all 6 arm links, the gripper body, and the carried `EM-01` OBB against obstacles, platforms, table, workspace boundaries, and self-collision.
  - **Grasp & Release limits:** Grasp succeeds within `<= 32 mm` XY and `<= 28 mm` Z with downward alignment (`cos >= 0.94`). Release (`openGripper`) must occur within `<= 45 mm` above the platform/table surface (higher triggers `UNSAFE_DROP_HEIGHT`).
  - **Timing & Speed:** `speedScale ∈ [0.05, 1.0]`. Every move adds `0.15 s` dispatch/settle overhead; gripper open/close takes `0.35 s`.

---

## 2. Level 1 — Pick-and-Place, 3D Obstacles & Real-World Faults

### What We Were Asked to Do
Implement a single repeatable, non-hardcoded mission controller that reads objects, destination, and obstacles dynamically and passes all 5 public scenarios (`baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, `obstacle_inner_block`, `soak_test_fault`), verifies deterministic repeatability, handles `±10 mm` XY sensor noise and `GRIPPER_SLIP_FAULT`, adds a custom obstacle scenario under `candidate/experiments/`, and answers `assessment/level-01/QUESTIONNAIRE.md`.

### What We Did, Why & How

#### Dynamic 3D Motion Planner (`motionPlanner.js`)
- **What:** Built a pure-ES 3-tier trajectory planner (`planLocalApproach`, `planCollisionFreePath`) with zero Node-only `fs` imports.
- **Why:** Hardcoding waypoints fails unseen obstacle layouts (`obstacle_pillar_shifted`, `obstacle_inner_block`) and browser execution (`npm run dev`). Tiered planning gives fast direct paths when clear (`baseline`), smooth detours around walls/pillars/racks, and complete fallback coverage for complex mazes.
- **How:**
  - **Local Approach (`planLocalApproach`):** Tests hover heights above `targetPos` (`hoverPos = [x, y, z + dz]`), solves `solveIK` across all valid branches, and verifies `checkCollision({ fromJoints: hover, toJoints: target })` so vertical descent/lift is guaranteed clear.
  - **Tier 1 (Direct):** Checks `checkCollision({ fromJoints, toJoints })` across all collision-free goal IK solutions.
  - **Tier 2 (Obstacle-Aware 1- & 2-Waypoint Roadmap):** Dynamically generates candidate poses from `env.obstacles` & `env.workspace` — overhead heights (`maxObsTop + 0.13..0.22 m`), polar arcs around `[0, 0]` (`r = 0.22..0.70 m`), radial/tangential obstacle detours (`rObs + 0.12 m`), and shoulder-lifted joint midpoints — solving IK and keeping the lowest-cost collision-free 1- or 2-waypoint route.
  - **Tier 3 (RRT-Connect Fallback):** Runs a deterministic seeded (`1337`) bidirectional RRT-Connect in 6D joint space (`maxIterations = 350`, `maxStep = 0.35 rad`) followed by greedy path shortcutting (`smoothJointPath`).

#### Fault-Resilient Mission Controller (`missionController.js`)
- **What:** Implemented `runMission(tools, context)` to sense, plan, pick, recover from slips, compensate sensor noise, re-plan carry paths, and release safely.
- **Why:** Pre-grasp collision checks don't include the `0.07 × 0.07 × 0.08 m` carried box, unheld object readings carry up to `±10 mm` XY error, and `soak_test_fault` injects a `GRIPPER_SLIP_FAULT` on attempt `#1`.
- **How:**
  - Reads `scanEnvironment()` and `getObjectPose(targetId)`, aligns TCP yaw to `obj.yaw`, plans `start -> pickHover -> pickTarget`, publishes preview via `setPlannedPath`, and executes verified `moveJoints` steps.
  - **Slip Recovery (`graspWithRecovery`):** Calls `closeGripper()` and checks `inspectGripper()`. On `GRIPPER_SLIP_FAULT` (or empty grasp), calls `openGripper()`, refreshes `getObjectPose(targetId)`, re-centers if offset exceeds `18 mm` XY / `15 mm` Z, and retries (succeeds on attempt `#2`).
  - **Zero-Bias Noise Compensation (`computeCompensatedReleasePose`):** Once `held === true`, `getObjectPose()` in `packages/simulation-engine/index.js` disables sensor noise and returns the true object center. We compute `dWorld = heldObj.position - tcpPos` (rotated by `placeYaw - graspYaw` if yaw tolerance requires alignment) and target `dest.position - offset + [0, 0, 0.002]`, landing at `dXY = 0.0 mm` with a safe `2 mm` drop (`<= 45 mm`).
  - **Post-Grasp Carry Planning:** Re-runs `planLocalApproach` and `planCollisionFreePath` while holding `EM-01` so swept collision checks protect the carried box against every obstacle and platform.

#### Custom Stress Scenario (`custom_staggered_maze.json`)
- **What:** Created a multi-obstacle scenario combining an angled inner rack (`inner_offset_rack`), tall vertical pillar (`tall_center_pillar`), side baffle (`mid_baffle_wall`), shifted asymmetric stations, `45°` rotated module, `±10 mm` sensor noise, and first-attempt gripper slip.
- **Why & How:** Copied the public schema and stressed all constraints simultaneously; verified via `npm run sim -- --scenario custom_staggered_maze --seed 42` and `npm run benchmark -- --scenario custom_staggered_maze --runs 5` (`5/5` pass, `dXY = 0.00 mm`, `collisions = 0`).
- **Validation Command:** `npm run validate -- --level 1` (passed all 5 public scenarios + repeatability, saved to `assessment/results.json`, and unlocked Level 2).

### Challenge Faced in Level 1 (When, Why & Fix)
- **When:** First run of `custom_staggered_maze` (`seed=42`) failed immediately with `cmds=0` (`"No collision-free IK solution for target [0.4946, -0.3840, 0.0818]"`).
- **Why:** Inspecting `checkCollision` contacts showed that our initial `inner_offset_rack` (`[0.27, -0.05, 0.25]`, `size: [0.14, 0.14, 0.50]`) physically overlapped the robot's `upper_arm` link (`clearance: -0.0186 m`) while reaching Station A at `[0.50, -0.38, 0.08]`.
- **Fix:** Repositioned `inner_offset_rack` to `[0.26, 0.02, 0.24]` (`size: [0.14, 0.12, 0.48]`, `yaw: 0.15`) so it blocks the inner corridor without intersecting the stationary pick IK pose.

---

## 3. Level 2 — The Black Box & Efficiency Optimization

### What We Were Asked to Do
- **Part A (Shift Handover Black Box):** Distill 7 messy, contradictory shift logs in `assessment/level-02/shift-records/` into a persistent handover under `candidate/black-box/` that separates verified truths from outdated/false claims with exact citations.
- **Part B (Efficiency Optimization):** Save the Level 1 baseline across all 6 scenarios (including the unlocked `efficiency_corridor`), diagnose bottlenecks, optimize cycle time and joint travel while preserving 100% reliability (0 collisions, 0 violations), and answer `assessment/level-02/QUESTIONNAIRE.md`.

### Part A — Black Box: What We Did, Why & How
- **What:** Built a persistent dual-format Black Box in `candidate/black-box/` (`handover.json`, `store.js`, `HANDOVER.md`) containing 6 verified facts (`FACT-01`..`FACT-06`) and 3 debunked claims (`DEBUNKED-01`..`DEBUNKED-03`).
- **Why:** A fresh engineer or AI chat needs instant, cited ground truth without re-reading 7 raw shift files or repeating debunked assumptions (like capping speed at `0.80`, trusting `z = 0.36 m` clearance, or blaming IK for gripper slip).
- **How:** Cross-checked every claim in `01_shift_alpha_log.md` .. `07_open_questions.md` directly against `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, and `packages/simulation-engine/index.js`, stored structured `verified` vs `outdated`/`contradicted`/`false` entries in `handover.json`, exposed `saveEntry`/`listEntries`/`queryEntries`/`exportHandover` in `store.js` (`BLACK_BOX_STATUS.implemented = true`), and summarized them in `HANDOVER.md`.

| Shift Claim | Status | Verified Reality & Citation |
|---|---|---|
| Lift to `z = 0.36 m` clears any central barrier (`0.28 m` baffle) | **OUTDATED** | `#MC-412` (`04_maintenance_change_order.txt`) raised the barrier to `0.42 m`; `obstacle_pillar_shifted` is `0.88 m`; `efficiency_corridor` adds `overhead_duct` at `z = 0.68 m`. |
| Never exceed `speedScale = 0.80` (`REC-02` / `05_shift_beta_contradiction.md`) | **CONTRADICTED** | `REC-02` only failed because it passed `1.2` (`"must be within [0.05, 1]"`). `packages/robot-model/index.js` sets `maxSpeedScale = 1.0`. |
| Station A grasp failure is an IK bug needing a `packages/kinematics/index.js` rewrite | **FALSE** | `REC-06` (`06_raw_fault_trace.json`) proved IK landed at `dXY = 9.4 mm <= 32 mm`. Real fault was `GRIPPER_SLIP_FAULT` on attempt `#1`. |

### Part B — Efficiency Optimization: What We Did, Why & How

#### How We Ran the Workflow
1. Captured baseline before optimizing via `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline` → saved `baseline_metrics.json`.
2. Profiled command-by-command execution logs on `efficiency_corridor` to find where time and joint radians were wasted.
3. Applied targeted planner & controller optimizations and measured deltas via `--compare-baseline`, documenting everything in `OPTIMIZATION_NOTES.md`.
4. Validated with `npm run validate -- --level 1`, `npm run validate -- --level 2`, `npm run build`, and `npm run test`.

#### Challenge 1: `efficiency_corridor` 16.15 rad Wrist-Flip Bottleneck
- **When:** After saving `baseline_metrics.json`, `efficiency_corridor` passed (`7.091 s`) but spent `19.9891 rad` of joint movement.
- **Why:** Execution logs showed two consecutive `~8.1 rad` moves (`8.053 rad + 8.103 rad` across a `14 cm` vertical drop!) because `placeApproach` decoupled hover and target IK branches, allowing a mismatched wrist/elbow flip between hover and target (the `REC-03` pitfall), alongside conservative `speedScale` (`0.90`/`0.70`) and `0.14 m` hover offsets.
- **What & How We Fixed It:**
  - Enforced branch-paired `(hoverJoints, targetJoints)` in `planLocalApproach` (`dqMax <= 1.8 rad` filter across short vertical descents).
  - Seeded transit waypoints from both `startJoints` and `primaryGoalJoints` and ranked routes using exact trapezoidal joint duration (`JOINT_VELOCITIES`, `JOINT_ACCELS`) + `0.15 s` command overhead (`estimateSegmentCost`).
  - Set `speedScale = 1.0` (`FACT-02`), lowered the initial hover offset from `0.14 m` to `0.09 m` (`5 cm` above `EM-01` top), and evaluated both direct-from-grasp and lift-first carry trajectories, picking the lower-cost collision-free option.

#### Before vs. After Benchmark (12/12 Pass, 0 Collisions, dXY = 0.0 mm)

| Scenario | Baseline Time | Optimized Time | Baseline Joint | Optimized Joint |
|---|---:|---:|---:|---:|
| `baseline` | `4.8789 s` | `3.8459 s` | `6.9076 rad` | `6.5670 rad` |
| `obstacle_barrier` | `5.4203 s` | `4.3690 s` | `8.8803 rad` | `8.4825 rad` |
| `obstacle_pillar_shifted` | `5.5508 s` | `4.5110 s` | `10.5860 rad` | `9.6359 rad` |
| `obstacle_inner_block` | `5.4496 s` | `4.9205 s` | `8.2802 rad` | `8.7807 rad` |
| `efficiency_corridor` | `7.0910 s` | `4.8060 s` | `19.9891 rad` | `8.0471 rad` |
| `soak_test_fault` | `6.1219 s` | `5.0745 s` | `9.0949 rad` | `8.6976 rad` |
| **Aggregate (`--compare-baseline`)** | **`5.7521 s`** | **`4.5878 s (+20.24%)`** | **`10.6230 rad`** | **`8.3685 rad (+21.22%)`** |

*(Also improved `avgPath` by `+7.82%` from `1.821 m` to `1.6786 m`, and `avgCmds` by `+8.2%` from `8.17` to `7.5`; `npm run validate -- --level 2` recorded `avgSimTime = 4.5886 s`, `20.23%` time & `21.17%` joint improvement.)*

#### Challenge 2: `npm run build` Browser Externalization Failure
- **When:** Running `npm run build` (`vite build`) failed with `"fileURLToPath" is not exported by "__vite-browser-external"` in `candidate/black-box/store.js`.
- **Why:** `apps/dashboard/src/main.js` imports `candidate/black-box/store.js` into the browser Vite bundle, where static `node:fs`, `node:path`, and `node:url` imports are invalid.
- **What & How We Fixed It:** Made `store.js` isomorphic — dynamically importing `node:*` modules via `isNodeRuntime()` + `/* @vite-ignore */` in Node.js while using `fetch('/api/black-box')` / `fetch('/candidate/black-box/handover.json')` in the browser. Re-verified `npm run build` (`✓ built in 2.52s / 2.84s`), `npm run validate -- --level 2`, and `npm run test` (`11/11`).

---

## 4. Level 3 — Live Prompt-Driven Object Segmentation & Localization

### What We Were Asked to Do
Build an independent computer-vision pipeline inside `candidate/vision/` (zero ties to `packages/` or `SimulationEngine`, no `npm run validate`) that locates and segments an arbitrary plain-English object across both **complete video files** (`--video`) and **live frame streams** (`--live` camera, frame directory, or stream URL) via a shared `process_frame(frame, timestamp_ms, description)` API, sustains `>= 15 FPS` on CPU without blocking on slow VLM/LLM API calls, extracts mask geometry directly from the cleaned binary mask, handles `LOST → REACQUIRING → TRACKING` without hallucinating absent masks, and answers `assessment/level-03/QUESTIONNAIRE.md`.

### What We Did, Why & How

#### Non-Blocking Async VLM Grounder (`candidate/vision/grounder.py`)
- **What:** Implemented `VisionGrounder` + `AsyncGrounderWorker` with `.env` / environment-variable configuration (`VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, `VISION_API_FORMAT`) and zero hardcoded keys.
- **Why:** VLM API calls take hundreds of milliseconds to seconds, which would stall a live frame loop below `15 FPS`, and evaluators need zero-code-edit API pluggability plus an offline test mode.
- **How:**
  - Supports **OpenAI-compatible REST**, **Gemini REST**, pasted mock JSON (`--mock-grounding`), and offline prompt-aware color/spatial grounding (`--mode mock` or automatic fallback when `VISION_API_KEY` is unset).
  - `AsyncGrounderWorker` runs a daemon background thread with latest-frame-wins queueing so `submit()` and `poll_latest()` never block the frame loop.

#### High-FPS Local Segmenter, Mask Processor & State Machine (`candidate/vision/segmenter_tracker.py`)
- **What:** Built `FastSegmenterTracker`, `extract_mask_geometry`, and `VisionPipeline` (`process_frame`).
- **Why:** Relying on raw VLM boxes violates mask-processing requirements and drops FPS; local appearance modeling keeps per-frame segmentation fast and geometrically exact.
- **How:**
  - **Dual-Cue Appearance Model:** On each VLM sync, learns a 2D Hue-Saturation foreground likelihood LUT (`24×16`) against a surrounding background ring, foreground-gated Lab Gaussian mean/std, and a `32×32` grayscale normalized cross-correlation (NCC) template.
  - **Mask Cleaning & Exact Geometry (`extract_mask_geometry`):** Cleans binary masks via `MORPH_OPEN` (`3×3` ellipse), `MORPH_CLOSE` (`5×5` ellipse), and `cv2.connectedComponentsWithStats`, then computes `area_px`, `area_pct`, `bbox`, centroid (`m10/m00`, `m01/m00`), principal-axis `orientation_deg` (`0.5 * atan2(2 * mu11, mu20 - mu02)`), and `obb_points` (`cv2.minAreaRect`) directly from the binary mask.
  - **Absence & Drift Resilience:** Rejects out-of-range areas (`< 0.20x` or `> 3.8x`) and frame-to-frame centroid teleports; after `miss_patience = 2` misses, emits `LOST` with `area_px = 0` (`centroid_px = null`, zero hallucinated mask) and triggers accelerated background VLM re-grounding (`reacquire_cooldown_ms = 450 ms`) + full-frame re-entry scan (`REACQUIRING → TRACKING`).

#### Unified CLI Runner & Automated Verification (`runner.py`, `test_and_benchmark.py`)
- **What:** Built `candidate/vision/runner.py` (`--prompt`, `--video`, `--live`, `--preview`) outputting `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`, plus `candidate/vision/test_and_benchmark.py` and `candidate/vision/sample_clip.mp4`.
- **Verification Results (`py candidate/vision/test_and_benchmark.py`):**
  - **Mask-geometry unit test:** `centroid_err_px <= 0.01`, `angle_err_deg <= 0.5`, `area_rel_err_pct <= 0.102` on noisy synthetic rotated shapes (`34.0°`, `-27.5°`, `0.0°`).
  - **End-to-end sample clip + live frame-dir test:** `TRACKING: 90`, `REACQUIRING: 1`, `LOST: 29` (exact 30 absent frames with `area_px = 0`), `max_init_err_px = 2.58`, `max_reacq_err_px = 3.34`.
  - **Sustained CPU FPS benchmark (`640×480`, 240 frames):** **`110.32 FPS`** (`avg = 9.064 ms`, `p95 = 11.104 ms` vs `>= 15 FPS` target).
  - **CLI Runner (`py -m candidate.vision.runner --prompt "the red coffee mug" --video candidate/vision/sample_clip.mp4`):** `120` frames at `53.78 FPS` (including MP4 overlay encoding), `REACQUIRING: 2`, `TRACKING: 89`, `LOST: 29`.

### Challenge Faced in Level 3 (When, Why & Fix)
- **When:** First run of `test_and_benchmark.py` failed at absent frame `48` (`Hallucinated active track at absent frame 48`) — after the red mug disappeared at frame `45`, the tracker jumped onto the blue calibration block distractor at `[533, 350]`.
- **Why:** Uniform `+0.5` Laplace smoothing on `fg_hist` plus an un-gated Lab likelihood ratio `l_fg / (l_fg + l_bg)` caused unseen distractor colors (blue when tracking red) to evaluate to `~0.50` instead of `0.0`.
- **Fix:** Removed the uniform additive floor on `fg_hist` (`fg_hist / fg_hist.sum()`) and gated `p_lab` by `exp(-0.12 * d_fg)` so out-of-distribution distractor colors score `~0.0`, restoring clean `TRACKING → REACQUIRING → LOST → TRACKING` transitions.

---

## 5. Engineering Questionnaire Answers

### Level 1 Answers (`candidate/notes/level-01-answers.md`)

1. **Language & Routing Approach**  
   I chose JavaScript (`mode: "js-module"`, using `candidate/controller/missionController.js` and `candidate/strategies/motionPlanner.js`) so the controller runs deterministically in both the headless CLI and the browser 3D dashboard without Node `fs` dependencies. The planner dynamically reads `env.objects`, `env.destination`, `env.workspace`, and `env.obstacles`, then runs a tiered search using `solveIK` (across all valid IK branches) and `checkCollision`: direct swept joint-space transit first, followed by obstacle-aware 1- and 2-waypoint Cartesian/polar detours (overhead clearances above `maxObsTop`, radial/tangential obstacle offsets, and shoulder-lifted midpoints) ranked by estimated move time, with a seeded 6D joint-space RRT-Connect fallback and greedy shortcut smoothing.

2. **Physical Limits & Swept Collisions**  
   Swept link and carried-box collision checking (`checkCollision({ fromJoints, toJoints })`) mattered most, because a trajectory between two valid collision-free endpoints can still sweep an arm link or the carried `0.07 × 0.07 × 0.08 m` Energy Module through an obstacle or platform. In addition, the `±45 mm` safe release height limit (`UNSAFE_DROP_HEIGHT`) and `<= 32 mm XY / <= 28 mm Z` grasp envelope governed our hover/approach planning and led us to re-verify lift and transit paths after grasping once `heldObject` is active in the collision scene.

3. **Fault & Uncertainty Recovery**  
   In `graspWithRecovery`, every `closeGripper()` call is checked alongside `inspectGripper()`; when `GRIPPER_SLIP_FAULT` occurs, the controller calls `openGripper()`, re-reads `getObjectPose(targetId)` to check whether re-centering is needed, and retries cleanly (succeeding on attempt `#2` in `soak_test_fault`). To handle bounded `±10 mm` XY sensor uncertainty without introducing bias, we approach the measured pose directly (always inside the `32 mm` grasp envelope), then once `held === true` disables sensor noise in `getObjectPose(targetId)`, we compute the exact TCP-to-object offset (`heldObj.position - tcpPos`, rotated if release yaw changes) and release at `dest.position - offset + [0, 0, 0.002]`, achieving `0.00 mm` placement error across 10/10 benchmark seeds.

4. **Custom Scenario & Verification**  
   I added `candidate/experiments/custom_staggered_maze.json`, which combines an angled inner rack (`inner_offset_rack`), a tall vertical pillar (`tall_center_pillar`), a mid-corridor baffle (`mid_baffle_wall`), asymmetric shifted stations, a `45°` rotated module, `±10 mm` sensor noise, and first-attempt gripper slip (`5/5` pass, `simTime=6.5326s`, `dXY=0.00mm` on seed 42). A layout that could still break the controller is a narrow obstacle corridor requiring a tilted (non-top-down) wrist orientation or an obstacle placed directly along the stationary `upper_arm` link line to a station (as I observed first-hand when testing an earlier placement of `inner_offset_rack` that clipped `upper_arm` at the pick IK pose before adjusting it). I personally verified via `checkCollision` diagnostics and `npm run validate -- --level 1` that every planned segment is collision-checked after grasping and passes all 5 scenarios + deterministic repeatability (`assessment/results.json`).

### Level 2 Answers (`candidate/notes/level-02-answers.md`)

1. **Black Box Design**  
   I implemented a dual-format persistent Black Box in `candidate/black-box/`: `handover.json` stores structured entries tagged by `status` (`verified`, `outdated`, `contradicted`, `false`) with citations and key file roles, `store.js` provides persistent `saveEntry`, `listEntries`, `queryEntries`, and `exportHandover` APIs (`BLACK_BOX_STATUS.implemented = true`), and `HANDOVER.md` gives a zero-context Markdown briefing so both humans and fresh LLM sessions can read verified truths and debunked claims immediately.

2. **Contradictions Caught**  
   First, `02_experiment_speed_cap.json` (`REC-02`) and `05_shift_beta_contradiction.md` claimed `speedScale` must not exceed `0.80`, whereas `REC-02`'s own error (`"must be within [0.05, 1]"`) and `packages/robot-model/index.js` (`maxSpeedScale = 1.0`) prove `1.0` is legal. Second, `05_shift_beta_contradiction.md` blamed an IK solver bug in `packages/kinematics/index.js` for Station A grasp failures, which `06_raw_fault_trace.json` (`REC-06`) disproves (`dXY = 9.4 mm <= 32 mm`; actual cause was `GRIPPER_SLIP_FAULT` on attempt `#1`). (Also, `01_shift_alpha_log.md`'s `z = 0.36 m` clearance assumption was invalidated by `#MC-412` raising the central barrier to `0.42 m`.)

3. **Optimization Hypothesis & Result**  
   Profiling the `baseline_metrics.json` run revealed two main bottlenecks: `efficiency_corridor` suffered a `~16.15 rad` wrist/branch flip-and-unflip between decoupled hover and target IK solutions (`7.091 s`, `19.9891 rad`), and our Level 1 controller capped `speedScale` at `0.90`/`0.70` with `0.14 m` hover offsets. By enforcing branch-paired `(hoverJoints, targetJoints)` selection (`dqMax <= 1.8 rad`), seeding transit waypoints from both start and goal branches, setting `speedScale = 1.0`, tightening minimum hover offset to `0.09 m`, and choosing the lower-cost between direct-from-grasp and lift-first carry paths, aggregate metrics improved from `5.7521 s` / `10.623 rad` / `1.821 m` / `8.17 cmds` to `4.5878 s` (`+20.24%`) / `8.3685 rad` (`+21.22%`) / `1.6786 m` (`+7.82%`) / `7.5 cmds` (`+8.2%`) with `12/12` passes (`efficiency_corridor` alone dropped from `19.9891 rad` / `7.091 s` to `8.0471 rad` / `4.806 s`).

4. **Trade-Offs & Continuity**  
   The main trade-off is accepting tighter vertical clearance near stations (`0.09 m` hover and direct swept-checked carry transitions instead of always inserting a high vertical lift), relying on `checkCollision` swept checks (including the carried `EM-01` OBB) to guarantee zero collisions while keeping `minObservedClearance >= 0`. Because `handover.json` and `HANDOVER.md` explicitly list `#MC-412` workcell changes, debunked assumptions (`0.80` speed cap, `z = 0.36 m` clearance, fake IK bug), and `candidate/` vs `packages/` boundaries, a fresh session can immediately diagnose and tune the controller without re-reading the 7 raw shift logs.

### Level 3 Answers (`candidate/notes/level-03-answers.md`)

1. **Hybrid Architecture & Sampling Rate**  
   I decoupled plain-English semantic grounding from per-frame segmentation by running `VisionGrounder` (OpenAI-compatible & Gemini REST + offline mock fallback) inside a dedicated `AsyncGrounderWorker` background daemon thread with latest-frame-wins queueing, while `FastSegmenterTracker` runs synchronously on every frame using a 2D Hue-Saturation log-likelihood LUT, foreground-gated Lab Gaussian distance, and a `32×32` normalized cross-correlation template. On CPU at `640×480`, `test_and_benchmark.py` measured **`110.32 FPS`** sustained (`avg = 9.064 ms`, `p95 = 11.104 ms` per frame over 240 frames), easily exceeding the `>= 15 FPS` requirement.

2. **Mask Image Processing**  
   Each frame's binary foreground probability map is thresholded, cleaned with morphological `MORPH_OPEN` (`3×3` ellipse) and `MORPH_CLOSE` (`5×5` ellipse), and filtered via `cv2.connectedComponentsWithStats` to remove noise speckles and fill pinholes. Directly from the cleaned binary mask, `extract_mask_geometry` computes `area_px`, `area_pct`, `bbox` (`cv2.boundingRect`), centroid (`m10/m00`, `m01/m00`), principal-axis `orientation_deg` (`0.5 * atan2(2 * mu11, mu20 - mu02)`), and `obb_points` (`cv2.minAreaRect`), verified on synthetic noisy rotated rectangles (`0.0–0.01 px` centroid error, `0.0–0.5°` angle error, `<= 0.102%` area error).

3. **Failure & Re-Acquisition Handling**  
   To prevent drift onto distractors or hallucinated masks, candidate components must pass minimum/maximum area bounds (`0.20x–3.8x` expected area), bounded frame-to-frame centroid displacement during `TRACKING`, foreground-likelihood gating (so unseen distractor colors score `~0` rather than `0.5`), and template NCC verification. When the target disappears or is occluded for `miss_patience = 2` frames, the tracker outputs `LOST` with `area_px = 0` (`centroid_px = null`) and `VisionPipeline` triggers faster background VLM re-grounding (`reacquire_cooldown_ms = 450 ms`) alongside a full-frame appearance scan, verified on `sample_clip.mp4` (`TRACKING → REACQUIRING → LOST → TRACKING` with `2.58 px` initial and `3.34 px` re-acquired max centroid error).

4. **Live API Readiness**  
   At evaluation time, set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (via shell env vars or `candidate/vision/.env` copied from `.env.example`) and run `py -m candidate.vision.runner --prompt "<plain English>" --video <file>` or `--live <0|frame_dir|stream_url>` (`--preview` for live HUD display, writing `candidate/vision/out/tracks.jsonl` and `annotated.mp4`). An edge case that could still challenge the pipeline is a target object whose texture and color closely match a cluttered background or dynamically changing extreme lighting before the next periodic `2000 ms` VLM keyframe refresh.

