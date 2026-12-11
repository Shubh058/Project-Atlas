# Level 2 Optimization Notes

## Baseline (`candidate/experiments/baseline_metrics.json`)
Captured across all 6 scenarios (2 runs each, `startSeed=100`, `12/12` pass):
- **Aggregate:** `avgTime = 5.7521 s` | `avgJoint = 10.623 rad` | `avgPath = 1.821 m` | `avgCmds = 8.17`
- **Key Bottleneck Observed (`efficiency_corridor`):** `7.091 s`, `19.9891 rad` (`8` cmds). Profiling showed a ~16.15 rad wrist/branch flip-and-unflip across the final 14 cm descent because `placeApproach` allowed decoupled `hover` and `target` IK branches, plus conservative `speedScale` (`0.90` transit / `0.70` approach) and `0.14 m` default hover offsets.

## Optimization Hypotheses & Changes
1. **Branch-Consistent `(hoverJoints, targetJoints)` Pairing (`REC-03`):** Updated `planLocalApproach` in `candidate/strategies/motionPlanner.js` to return paired approaches filtering out mismatched joint jumps (`dqMax > 1.8 rad` across short vertical descents), and updated `planCollisionFreePath` to seed transit waypoints from both `startJoints` and `primaryGoalJoints` while optimizing joint `transitCost + descentCost`.
2. **True Maximum `speedScale = 1.0` (`FACT-02`):** Per `packages/robot-model/index.js` (`maxSpeedScale = 1.0`), lifted the artificial `0.90 / 0.70` speed scales to `1.0` on verified swept-collision-free moves.
3. **Exact Trapezoidal Duration Cost & Tighter Safe Hover + Direct-vs-Lift Carry:** Lowered the starting hover offset from `0.14 m` to `0.09 m` (`5 cm` above `EM-01` top), scored paths with exact trapezoidal joint duration + `0.15 s` command overhead, and compared direct-from-grasp transit vs. vertical-lift-first transit in `candidate/controller/missionController.js`.

## Before / After Comparison (`npm run benchmark -- ... --compare-baseline`)
| Scenario | Baseline Time | Optimized Time | Baseline Joint | Optimized Joint | Pass |
|---|---:|---:|---:|---:|---|
| `baseline` | 4.8789 s | 3.8459 s | 6.9076 rad | 6.5670 rad | 2/2 |
| `obstacle_barrier` | 5.4203 s | 4.3690 s | 8.8803 rad | 8.4825 rad | 2/2 |
| `obstacle_pillar_shifted` | 5.5508 s | 4.5110 s | 10.5860 rad | 9.6359 rad | 2/2 |
| `obstacle_inner_block` | 5.4496 s | 4.9205 s | 8.2802 rad | 8.7807 rad | 2/2 |
| `efficiency_corridor` | 7.0910 s | 4.8060 s | 19.9891 rad | 8.0471 rad | 2/2 |
| `soak_test_fault` | 6.1219 s | 5.0745 s | 9.0949 rad | 8.6976 rad | 2/2 |
| **Aggregate** | **5.7521 s** | **4.5878 s (+20.24%)** | **10.6230 rad** | **8.3685 rad (+21.22%)** | **12/12** |

## Trade-Off Accepted
Reducing default hover height to `0.09 m` and permitting direct swept-verified lift-carry transitions (`direct:*`) when collision-free trades vertical clearance buffer above source/destination platforms for fewer move commands (`-8.2%`) and shorter cycle time (`-20.24%`), while relying on full `checkCollision` swept verification to guarantee zero collisions.
