/**
 * Dynamic, Collision-Free & Cycle-Time-Optimized 3D Motion Planner for ATLAS-6R.
 *
 * Pure ES module (no Node-only `fs`/`path` imports) so it runs identically
 * in both headless CLI evaluation and the browser Three.js dashboard.
 */

const DEFAULT_HOVER_OFFSETS = [0.09, 0.12, 0.16, 0.20, 0.25];

const JOINT_VELOCITIES = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];
const JOINT_ACCELS = [5.5, 5.0, 6.0, 8.0, 8.0, 10.0];
const MOVE_CMD_OVERHEAD = 0.15;

/**
 * Deterministic Mulberry32 PRNG for RRT-Connect fallback.
 * @param {number} seed
 */
function createDeterministicRng(seed = 1337) {
  let a = (seed >>> 0) || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Weighted joint-space distance matching ATLAS-6R kinematics preference.
 * @param {number[]} qA
 * @param {number[]} qB
 */
export function jointDistance(qA, qB) {
  const weights = [1.4, 1.2, 1.0, 0.7, 0.7, 0.5];
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    sum += weights[i] * d * d;
  }
  return Math.sqrt(sum);
}

/**
 * Exact trapezoidal joint move duration (at speedScale=1.0) + command overhead
 * plus a small total-joint-travel tiebreaker to discourage unnecessary wrist flips.
 * @param {number[]} qA
 * @param {number[]} qB
 */
export function estimateSegmentCost(qA, qB) {
  let maxTime = 0;
  let sumDelta = 0;
  for (let i = 0; i < 6; i++) {
    const dq = Math.abs(qB[i] - qA[i]);
    sumDelta += dq;
    if (dq < 1e-9) continue;
    const v = JOINT_VELOCITIES[i];
    const a = JOINT_ACCELS[i];
    const dAccel = (v * v) / a;
    const t = dq <= dAccel ? 2 * Math.sqrt(dq / a) : dq / v + v / a;
    if (t > maxTime) maxTime = t;
  }
  return maxTime + MOVE_CMD_OVERHEAD + 0.025 * sumDelta;
}

function clampToWorkspace(pos, workspace, margin = 0.05) {
  return [
    Math.max(workspace.xMin + margin, Math.min(workspace.xMax - margin, pos[0])),
    Math.max(workspace.yMin + margin, Math.min(workspace.yMax - margin, pos[1])),
    Math.max(workspace.zMin + 0.08, Math.min(workspace.zMax - margin, pos[2])),
  ];
}

function isSegmentClear(tools, fromJoints, toJoints, safetyMargin = 0) {
  const res = tools.checkCollision(
    { fromJoints, toJoints },
    safetyMargin > 0 ? { safetyMargin } : {}
  );
  return Boolean(res.ok && !res.data.colliding);
}

function isConfigClear(tools, joints, safetyMargin = 0) {
  const res = tools.checkCollision(
    joints,
    safetyMargin > 0 ? { safetyMargin } : {}
  );
  return Boolean(res.ok && !res.data.colliding);
}

function wrapAngle(a) {
  let x = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  if (x <= -Math.PI) x += 2 * Math.PI;
  return x;
}

/**
 * Solve IK and return all static-collision-free joint solutions sorted by
 * estimated move cost from `seedJoints`.
 */
export function getValidIKSolutions(tools, pose, seedJoints, safetyMargin = 0) {
  const ik = tools.solveIK(pose, { seedJoints });
  if (!ik.ok || !Array.isArray(ik.data?.allSolutions)) return [];
  const valid = [];
  for (const sol of ik.data.allSolutions) {
    const res = tools.checkCollision(
      sol.joints,
      safetyMargin > 0 ? { safetyMargin } : {}
    );
    if (res.ok && !res.data.colliding) {
      valid.push({
        joints: sol.joints,
        branch: sol.branch,
        clearance: res.data.minClearance,
        cost: estimateSegmentCost(seedJoints, sol.joints),
      });
    }
  }
  valid.sort((a, b) => a.cost - b.cost);
  return valid;
}

/**
 * Find collision-free, branch-consistent `(hoverJoints, targetJoints)` pairs
 * directly above `targetPos`.
 *
 * Returns `{ ok: true, pairs: Array<{ hoverPos, hoverJoints, targetJoints, descentCost }> }`
 * sorted by lowest descent + seed alignment cost, preventing 180-deg wrist flips.
 *
 * @param {object} tools
 * @param {number[]} targetPos
 * @param {number} yaw
 * @param {number[]} seedJoints
 * @param {{ workspace: object, hoverOffsets?: number[] }} options
 */
export function planLocalApproach(tools, targetPos, yaw, seedJoints, options) {
  const offsets = options.hoverOffsets || DEFAULT_HOVER_OFFSETS;
  const targetPose = { position: targetPos, yaw };
  const targetSols = getValidIKSolutions(tools, targetPose, seedJoints);
  if (targetSols.length === 0) {
    return { ok: false, reason: `No collision-free IK solution for target [${targetPos.join(', ')}].` };
  }

  const pairs = [];
  for (const dz of offsets) {
    const hoverPos = clampToWorkspace(
      [targetPos[0], targetPos[1], targetPos[2] + dz],
      options.workspace,
      0.04
    );
    const hoverPose = { position: hoverPos, yaw };

    for (const tSol of targetSols) {
      const hoverSols = getValidIKSolutions(tools, hoverPose, tSol.joints);
      for (const hSol of hoverSols) {
        // Reject mismatched branches that flip wrist/shoulder across a short vertical approach
        const dqMax = Math.max(
          ...hSol.joints.map((v, i) => Math.abs(v - tSol.joints[i]))
        );
        if (dqMax > 1.8) continue;

        if (isSegmentClear(tools, hSol.joints, tSol.joints)) {
          const descentCost = estimateSegmentCost(hSol.joints, tSol.joints);
          const seedBias = 0.05 * estimateSegmentCost(seedJoints, hSol.joints);
          pairs.push({
            hoverPos,
            hoverJoints: hSol.joints,
            targetJoints: tSol.joints,
            descentCost,
            rankCost: descentCost + seedBias,
          });
        }
      }
    }
    // Once we have clean unflipped pairs at the lowest safe hover offset, no need to go higher
    if (pairs.length > 0 && dz <= 0.14) break;
  }

  // Fallback: allow larger joint delta if all narrow-branch approaches were blocked
  if (pairs.length === 0) {
    for (const dz of offsets) {
      const hoverPos = clampToWorkspace(
        [targetPos[0], targetPos[1], targetPos[2] + dz],
        options.workspace,
        0.04
      );
      const hoverPose = { position: hoverPos, yaw };
      for (const tSol of targetSols) {
        const hoverSols = getValidIKSolutions(tools, hoverPose, tSol.joints);
        for (const hSol of hoverSols) {
          if (isSegmentClear(tools, hSol.joints, tSol.joints)) {
            const descentCost = estimateSegmentCost(hSol.joints, tSol.joints);
            pairs.push({
              hoverPos,
              hoverJoints: hSol.joints,
              targetJoints: tSol.joints,
              descentCost,
              rankCost: descentCost + 0.05 * estimateSegmentCost(seedJoints, hSol.joints),
            });
          }
        }
      }
      if (pairs.length > 0) break;
    }
  }

  if (pairs.length === 0) {
    return { ok: false, reason: `Could not find collision-free vertical approach to [${targetPos.join(', ')}].` };
  }

  pairs.sort((a, b) => a.rankCost - b.rankCost);
  return {
    ok: true,
    hoverPos: pairs[0].hoverPos,
    hoverJoints: pairs[0].hoverJoints,
    targetJoints: pairs[0].targetJoints,
    pairs,
  };
}

/**
 * Generate diverse, obstacle-aware Cartesian transit candidate waypoints
 * dynamically from start/goal TCP positions, workspace bounds, and obstacles.
 */
function generateCandidateTransitPoses(pStart, pGoal, yaw, env) {
  const ws = env.workspace;
  const obstacles = env.obstacles || [];
  const candidates = [];

  const pushPoint = (pos) => {
    candidates.push({ position: clampToWorkspace(pos, ws, 0.05), yaw });
  };

  const midX = 0.5 * (pStart[0] + pGoal[0]);
  const midY = 0.5 * (pStart[1] + pGoal[1]);

  // 1. Mid-corridor & overhead heights based on obstacles
  let maxObsTop = 0.25;
  for (const obs of obstacles) {
    const h = obs.type === 'cylinder' ? obs.height : (obs.size?.[2] || 0);
    const top = (obs.position?.[2] || 0) + 0.5 * h;
    if (top > maxObsTop) maxObsTop = top;
  }

  const zBands = new Set([
    0.34,
    0.40,
    0.46,
    0.54,
    Math.min(ws.zMax - 0.12, maxObsTop + 0.13),
    Math.min(ws.zMax - 0.10, maxObsTop + 0.22),
  ]);

  for (const z of zBands) {
    if (z > ws.zMax - 0.08 || z < 0.20) continue;
    pushPoint([midX, midY, z]);
    pushPoint([pStart[0], pStart[1], z]);
    pushPoint([pGoal[0], pGoal[1], z]);
  }

  // 2. Polar / azimuthal arc waypoints around base (covers inner, mid, and outer corridors)
  const thetaA = Math.atan2(pStart[1], pStart[0]);
  const thetaB = Math.atan2(pGoal[1], pGoal[0]);
  const dTheta = wrapAngle(thetaB - thetaA);
  const arcFracs = [0.5, 0.33, 0.67];
  const radii = [0.22, 0.32, 0.42, 0.52, 0.62, 0.70];
  const zLevels = [0.28, 0.38, 0.48, 0.60, 0.74];

  for (const frac of arcFracs) {
    const ang = thetaA + dTheta * frac;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    for (const r of radii) {
      for (const z of zLevels) {
        pushPoint([r * c, r * s, z]);
      }
    }
  }

  // 3. Explicit detours around every obstacle (inner, outer, and side tangents)
  for (const obs of obstacles) {
    const ox = obs.position[0];
    const oy = obs.position[1];
    const rObs = obs.type === 'cylinder'
      ? obs.radius
      : 0.5 * Math.hypot(obs.size[0], obs.size[1]);
    const obsTop = obs.position[2] + 0.5 * (obs.type === 'cylinder' ? obs.height : obs.size[2]);

    const distBase = Math.hypot(ox, oy);
    const ux = distBase > 1e-4 ? ox / distBase : 1;
    const uy = distBase > 1e-4 ? oy / distBase : 0;
    const tx = -uy;
    const ty = ux;

    const clearance = rObs + 0.12;
    const detourZs = [0.28, 0.38, 0.48, 0.62, Math.min(ws.zMax - 0.12, obsTop + 0.14)];

    for (const z of detourZs) {
      pushPoint([ox - ux * clearance, oy - uy * clearance, z]);
      pushPoint([ox + ux * clearance, oy + uy * clearance, z]);
      pushPoint([ox + tx * clearance, oy + ty * clearance, z]);
      pushPoint([ox - tx * clearance, oy - ty * clearance, z]);
      pushPoint([ox - ux * (clearance * 0.8), oy + ty * (clearance * 0.8), z]);
      pushPoint([ox - ux * (clearance * 0.8), oy - ty * (clearance * 0.8), z]);
      pushPoint([ox + ux * (clearance * 0.8), oy + ty * (clearance * 0.8), z]);
      pushPoint([ox + ux * (clearance * 0.8), oy - ty * (clearance * 0.8), z]);
    }
  }

  // Deduplicate nearby candidate poses (within 3 cm)
  const unique = [];
  for (const cand of candidates) {
    const dup = unique.some((u) => {
      const dx = u.position[0] - cand.position[0];
      const dy = u.position[1] - cand.position[1];
      const dz = u.position[2] - cand.position[2];
      return dx * dx + dy * dy + dz * dz < 0.03 * 0.03;
    });
    if (!dup) unique.push(cand);
  }
  return unique;
}

/**
 * Greedy shortcut smoothing on a collision-free joint-space path [q0, q1, ..., qN].
 */
function smoothJointPath(tools, path) {
  if (path.length <= 2) return path;
  const smoothed = [path[0]];
  let idx = 0;
  while (idx < path.length - 1) {
    let nextIdx = idx + 1;
    for (let j = path.length - 1; j > idx + 1; j--) {
      if (isSegmentClear(tools, path[idx], path[j])) {
        nextIdx = j;
        break;
      }
    }
    smoothed.push(path[nextIdx]);
    idx = nextIdx;
  }
  return smoothed;
}

/**
 * Deterministic bi-directional RRT-Connect in 6D joint space.
 */
function rrtConnectJointSpace(tools, startJoints, goalConfigs, env, yaw) {
  const spec = tools.getRobotSpec();
  const jointSpecs = spec.joints;
  const rng = createDeterministicRng(1337);
  const ws = env.workspace;

  const treeA = [{ q: [...startJoints], parent: -1 }];
  const treeB = goalConfigs.map((q) => ({ q: [...q], parent: -1 }));

  const maxStep = 0.35;
  const maxIterations = 350;

  const sampleConfig = () => {
    if (rng() < 0.45) {
      const r = 0.18 + rng() * 0.56;
      const theta = (rng() * 2 - 1) * 2.5;
      const z = 0.14 + rng() * Math.min(0.85, ws.zMax - 0.25);
      const pose = {
        position: clampToWorkspace([r * Math.cos(theta), r * Math.sin(theta), z], ws, 0.05),
        yaw,
      };
      const ik = tools.solveIK(pose, { seedJoints: startJoints });
      if (ik.ok && isConfigClear(tools, ik.data.joints)) {
        return ik.data.joints;
      }
    }
    const q = new Array(6);
    for (let i = 0; i < 6; i++) {
      const { min, max } = jointSpecs[i];
      q[i] = min + rng() * (max - min);
    }
    return q;
  };

  const nearestIndex = (tree, targetQ) => {
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDistance(tree[i].q, targetQ);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  };

  const extendToward = (tree, targetQ) => {
    let curIdx = nearestIndex(tree, targetQ);
    let advanced = false;
    for (let step = 0; step < 12; step++) {
      const curQ = tree[curIdx].q;
      const d = jointDistance(curQ, targetQ);
      if (d < 1e-4) return { status: 'reached', idx: curIdx };

      const alpha = Math.min(1, maxStep / d);
      const nextQ = curQ.map((v, i) => v + (targetQ[i] - v) * alpha);
      if (!isConfigClear(tools, nextQ) || !isSegmentClear(tools, curQ, nextQ)) {
        return { status: advanced ? 'advanced' : 'trapped', idx: curIdx };
      }
      const newIdx = tree.length;
      tree.push({ q: nextQ, parent: curIdx });
      curIdx = newIdx;
      advanced = true;
      if (alpha >= 1 - 1e-9) return { status: 'reached', idx: curIdx };
    }
    return { status: advanced ? 'advanced' : 'trapped', idx: curIdx };
  };

  const extractPath = (tree, idx) => {
    const seq = [];
    let cur = idx;
    while (cur !== -1) {
      seq.push(tree[cur].q);
      cur = tree[cur].parent;
    }
    return seq.reverse();
  };

  let aIsStart = true;
  for (let iter = 0; iter < maxIterations; iter++) {
    const tA = aIsStart ? treeA : treeB;
    const tB = aIsStart ? treeB : treeA;

    const qRand = sampleConfig();
    const extA = extendToward(tA, qRand);
    if (extA.status !== 'trapped') {
      const qTarget = tA[extA.idx].q;
      const extB = extendToward(tB, qTarget);
      if (extB.status === 'reached' || isSegmentClear(tools, qTarget, tB[extB.idx].q)) {
        const pathA = extractPath(tA, extA.idx);
        const pathB = extractPath(tB, extB.idx);
        const combined = aIsStart
          ? [...pathA, ...pathB.slice().reverse()]
          : [...pathB, ...pathA.slice().reverse()];
        return smoothJointPath(tools, combined);
      }
    }
    aIsStart = !aIsStart;
  }
  return null;
}

/**
 * Plan a collision-free, minimum-cost joint-space trajectory from `startJoints`
 * to one of `goalTargets` (`Array<number[] | { joints: number[], extraCost?: number }>`).
 *
 * Returns `{ ok: true, waypoints: number[][], goalIndex: number, totalCost: number }`.
 */
export function planCollisionFreePath(tools, startJoints, goalTargets, env, options = {}) {
  if (!goalTargets || goalTargets.length === 0) {
    return { ok: false, reason: 'No valid goal joint configurations available.' };
  }

  const normalizedGoals = goalTargets.map((g, idx) =>
    Array.isArray(g)
      ? { joints: g, extraCost: 0, idx }
      : { joints: g.joints, extraCost: g.extraCost || 0, idx }
  );

  const yaw = options.yaw ?? 0;

  // 1. Direct swept check — pick minimum total cost (segment + extraCost)
  let bestDirect = null;
  for (const g of normalizedGoals) {
    if (!isSegmentClear(tools, startJoints, g.joints)) continue;
    const totalCost = estimateSegmentCost(startJoints, g.joints) + g.extraCost;
    if (!bestDirect || totalCost < bestDirect.totalCost) {
      bestDirect = { ok: true, waypoints: [g.joints], goalIndex: g.idx, totalCost, strategy: 'direct' };
    }
  }
  if (bestDirect) {
    return bestDirect;
  }

  // 2. Structured 1- and 2-waypoint roadmap seeded from BOTH start and goal branches
  const rankedGoals = [...normalizedGoals].sort(
    (a, b) =>
      estimateSegmentCost(startJoints, a.joints) + a.extraCost -
      (estimateSegmentCost(startJoints, b.joints) + b.extraCost)
  );
  const primaryGoalJoints = rankedGoals[0].joints;

  const startFk = tools.computeFK(startJoints).data;
  const goalFk = tools.computeFK(primaryGoalJoints).data;
  const pStart = startFk.tcp.position;
  const pGoal = goalFk.tcp.position;

  const candidatePoses = generateCandidateTransitPoses(pStart, pGoal, yaw, env);
  const midJointNodes = [];

  for (const candPose of candidatePoses) {
    // Solve IK seeded from start AND seeded from goal to prevent wrist-flip penalties
    const seen = [];
    for (const seed of [startJoints, primaryGoalJoints]) {
      const ik = tools.solveIK(candPose, { seedJoints: seed });
      if (!ik.ok || !Array.isArray(ik.data?.allSolutions)) continue;
      const sol = ik.data.allSolutions[0];
      if (!sol || !isConfigClear(tools, sol.joints)) continue;
      const dup = seen.some((q) => jointDistance(q, sol.joints) < 0.05);
      if (!dup) {
        seen.push(sol.joints);
        midJointNodes.push(sol.joints);
      }
    }
  }

  // Add joint-space interpolated midpoints with shoulder lift
  for (const g of rankedGoals.slice(0, 2)) {
    const gQ = g.joints;
    const midQ1 = 0.5 * (startJoints[0] + gQ[0]);
    for (const q2Lift of [-0.55, -0.25, 0.0]) {
      for (const q3Lift of [-0.35, 0.0, 0.35]) {
        const qCand = [
          midQ1,
          q2Lift,
          q3Lift,
          0.5 * (startJoints[3] + gQ[3]),
          Math.PI / 2 - (q2Lift + q3Lift),
          0.5 * (startJoints[5] + gQ[5]),
        ];
        if (isConfigClear(tools, qCand)) {
          midJointNodes.push(qCand);
        }
      }
    }
  }

  // Check 1-waypoint paths: start -> mid -> goal
  let bestOneWp = null;
  let bestOneWpCost = Infinity;
  for (const mQ of midJointNodes) {
    if (!isSegmentClear(tools, startJoints, mQ)) continue;
    const c1 = estimateSegmentCost(startJoints, mQ);
    if (c1 >= bestOneWpCost) continue;
    for (const g of rankedGoals) {
      const totalCost = c1 + estimateSegmentCost(mQ, g.joints) + g.extraCost;
      if (totalCost >= bestOneWpCost) continue;
      if (isSegmentClear(tools, mQ, g.joints)) {
        bestOneWpCost = totalCost;
        bestOneWp = { ok: true, waypoints: [mQ, g.joints], goalIndex: g.idx, totalCost, strategy: '1-waypoint' };
      }
    }
  }
  if (bestOneWp) {
    return bestOneWp;
  }

  // Check 2-waypoint paths: start -> mA -> mB -> goal
  const fromStartNodes = midJointNodes.filter((mQ) => isSegmentClear(tools, startJoints, mQ));
  const toGoalEntries = [];
  for (const mQ of midJointNodes) {
    let bestG = null;
    let bestC = Infinity;
    for (const g of rankedGoals) {
      const c = estimateSegmentCost(mQ, g.joints) + g.extraCost;
      if (c < bestC && isSegmentClear(tools, mQ, g.joints)) {
        bestC = c;
        bestG = g;
      }
    }
    if (bestG) {
      toGoalEntries.push({ mQ, g: bestG, costToGoal: bestC });
    }
  }

  fromStartNodes.sort((a, b) => estimateSegmentCost(startJoints, a) - estimateSegmentCost(startJoints, b));
  toGoalEntries.sort((a, b) => a.costToGoal - b.costToGoal);

  let bestTwoWp = null;
  let bestTwoWpCost = Infinity;
  const maxStartExpand = Math.min(fromStartNodes.length, 45);
  const maxGoalExpand = Math.min(toGoalEntries.length, 45);

  for (let i = 0; i < maxStartExpand; i++) {
    const mA = fromStartNodes[i];
    const cStartA = estimateSegmentCost(startJoints, mA);
    if (cStartA >= bestTwoWpCost) continue;
    for (let j = 0; j < maxGoalExpand; j++) {
      const { mQ: mB, g, costToGoal } = toGoalEntries[j];
      const lowerBound = cStartA + estimateSegmentCost(mA, mB) + costToGoal;
      if (lowerBound >= bestTwoWpCost) continue;
      if (isSegmentClear(tools, mA, mB)) {
        bestTwoWpCost = lowerBound;
        bestTwoWp = { ok: true, waypoints: [mA, mB, g.joints], goalIndex: g.idx, totalCost: lowerBound, strategy: '2-waypoint' };
      }
    }
  }
  if (bestTwoWp) {
    return bestTwoWp;
  }

  // 3. Universal deterministic RRT-Connect fallback + shortcut smoothing
  const rrtPath = rrtConnectJointSpace(
    tools,
    startJoints,
    rankedGoals.map((g) => g.joints),
    env,
    yaw
  );
  if (rrtPath && rrtPath.length >= 2) {
    const endQ = rrtPath[rrtPath.length - 1];
    let matchedIdx = rankedGoals[0].idx;
    let minD = Infinity;
    for (const g of rankedGoals) {
      const d = jointDistance(endQ, g.joints);
      if (d < minD) {
        minD = d;
        matchedIdx = g.idx;
      }
    }
    return { ok: true, waypoints: rrtPath.slice(1), goalIndex: matchedIdx, totalCost: Infinity, strategy: 'rrt-connect' };
  }

  return { ok: false, reason: 'Failed to find a collision-free path to goal.' };
}
