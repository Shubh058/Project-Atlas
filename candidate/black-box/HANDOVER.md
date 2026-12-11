# ATLAS-6R Cell 04 — Shift Handover Black Box

> **Zero-context briefing** distilled from `assessment/level-02/shift-records/` and cross-checked directly against `packages/`.  
> Persistent JSON store: [`handover.json`](./handover.json) | Query API: [`store.js`](./store.js)

---

## 1. Verified Physical Limits & Workcell Truths

| ID | Verified Truth | Source / Citation |
|---|---|---|
| **FACT-01** | Wrist-to-TCP offset `dTool = 0.14 m`; `EM-01` is `0.07 × 0.07 × 0.08 m` (`0.04 m` half-height). Swept collision checks include the carried module OBB (`buildCarriedObjectOBB`). | `01_shift_alpha_log.md`, `packages/robot-model/index.js`, `packages/collision-engine/index.js` |
| **FACT-02** | Valid `speedScale` range is **`[0.05, 1.0]`** (`maxSpeedScale = 1.0`). Values `> 1.0` fail with `SPEED_LIMIT_EXCEEDED`; `1.0` is legal and optimal. | `packages/robot-model/index.js`, `packages/simulation-engine/index.js`, `REC-02` |
| **FACT-03** | Always pass `{ seedJoints: prevJoints }` to `solveIK` so branches are ranked by `jointSpaceDistance`, avoiding ~180° J4/J6 wrist-flip jumps. | `REC-03` (`03_experiment_ik_flip.md`), `packages/kinematics/index.js` |
| **FACT-04** | Per Maintenance Change Order **#MC-412**, central barrier height is **`0.42 m`** (`0.28 m` is obsolete), Station B is shifted `+40 mm Y` in `soak_test_fault`, and bounded sensor noise (`<= 0.010–0.012 m` XY) is active on unheld objects (fits inside `graspRadiusXY = 0.032 m` if no extra XY bias is added). Once `held === true`, `getObjectPose` disables noise. | `MC-412` (`04_maintenance_change_order.txt`), `scenarios/public/soak_test_fault.json`, `packages/simulation-engine/index.js` |
| **FACT-05** | Station A attempt #1 failure was transient **`GRIPPER_SLIP_FAULT`** (not IK). Inspect `inspectGripper()`, call `openGripper()`, and retry `closeGripper()`. | `REC-06` (`06_raw_fault_trace.json`), `MC-412`, `packages/simulation-engine/index.js` |
| **FACT-06** | `openGripper()` requires `dropHeight <= 0.045 m` (`45 mm`) or fails with `UNSAFE_DROP_HEIGHT`. Every move adds `0.15 s` command overhead (and `linear` mode adds `0.25 / speedScale` ramp overhead). | `01_shift_alpha_log.md`, `packages/simulation-engine/index.js`, `packages/robot-model/index.js` |

---

## 2. Outdated, Contradicted & False Claims (Do NOT Repeat)

| ID | Debunked Claim | Why It Is Outdated / False | Citations |
|---|---|---|---|
| **DEBUNKED-01** | *"Lifting TCP to `z = 0.36 m` always clears the central barrier (`0.28 m`)."* | **OUTDATED:** `#MC-412` raised the central barrier to `0.42 m`; `obstacle_pillar_shifted` has a `0.88 m` column; `efficiency_corridor` adds an `overhead_duct` at `z = 0.68 m`. Always read `env.obstacles` dynamically. | `01_shift_alpha_log.md`, `MC-412`, `04_maintenance_change_order.txt`, `scenarios/public/efficiency_corridor.json` |
| **DEBUNKED-02** | *"Never exceed `speedScale = 0.80` or the engine rejects commands."* | **CONTRADICTED:** `REC-02` only failed because it sent `1.2`, and the engine explicitly returned `"must be within [0.05, 1]"`. Source code sets `maxSpeedScale = 1.0`. | `REC-02` (`02_experiment_speed_cap.json`), `05_shift_beta_contradiction.md`, `packages/robot-model/index.js` |
| **DEBUNKED-03** | *"Station A grasp failure was an IK inaccuracy requiring a rewrite of `packages/kinematics/index.js`."* | **FALSE / MISDIAGNOSED:** `REC-06` proved `moveToPose` landed at `dXY = 9.4 mm` (`<= 32 mm`). The root cause was `GRIPPER_SLIP_FAULT` on attempt #1, and `packages/` is protected core. | `05_shift_beta_contradiction.md`, `REC-06` (`06_raw_fault_trace.json`), `packages/kinematics/index.js` |

---

## 3. Key Code Files & Next Actions

- **Protected core (never edit):** `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`.
- **Candidate controller & planner:** `candidate/controller/missionController.js`, `candidate/strategies/motionPlanner.js`.
- **Next actions:**
  1. Keep all routing dynamic from `env.obstacles` and `env.destination`.
  2. Use `speedScale = 1.0` on verified collision-free transit segments, minimize `totalJointMovement` (avoid unnecessary wrist flips / high overhead arcs when mid-corridor or side routes are clear), and minimize `commandCount` (`0.15 s` overhead per move).
