/**
 * PROJECT ATLAS — Dynamic Fault-Resilient & Cycle-Time-Optimized Mission Controller
 *
 * Reads objects, destination, platforms, and obstacles dynamically from the
 * environment, plans minimum-duration collision-free 3D trajectories across
 * paired IK branches, handles sensor uncertainty without introducing bias, and
 * recovers cleanly from transient gripper slip faults.
 */

import {
  estimateSegmentCost,
  planLocalApproach,
  planCollisionFreePath,
} from '../strategies/motionPlanner.js';

const TRANSIT_SPEED_SCALE = 1.0;
const APPROACH_SPEED_SCALE = 1.0;
const MAX_GRASP_ATTEMPTS = 5;

/**
 * Execute a pre-verified sequence of joint-space waypoints.
 */
function executeJointWaypoints(tools, waypoints, speedScale) {
  for (const q of waypoints) {
    const res = tools.moveJoints(q, { speedScale });
    if (!res.ok) {
      return { ok: false, error: res };
    }
  }
  return { ok: true };
}

/**
 * Ensure gripper is open before approaching or retrying a grasp.
 */
function ensureGripperOpen(tools) {
  const grip = tools.inspectGripper().data;
  if (grip.state !== 'open') {
    return tools.openGripper();
  }
  return { ok: true, code: 'OK' };
}

/**
 * Attempt to grasp `targetId` with clean recovery on GRIPPER_SLIP_FAULT.
 */
function graspWithRecovery(tools, targetId, env) {
  for (let attempt = 1; attempt <= MAX_GRASP_ATTEMPTS; attempt++) {
    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;

    if (closeRes.ok && grip.holdingObjectId === targetId) {
      return { ok: true, attempts: attempt, gripper: grip };
    }

    tools.openGripper();

    if (closeRes.code !== 'GRIPPER_SLIP_FAULT' && closeRes.code !== 'OBJECT_NOT_IN_RANGE') {
      return { ok: false, code: closeRes.code, message: closeRes.message, attempts: attempt };
    }

    const refreshed = tools.getObjectPose(targetId);
    if (!refreshed.ok) {
      return { ok: false, code: refreshed.code, message: refreshed.message, attempts: attempt };
    }

    const tcpPos = tools.getEndEffectorPose().data.position;
    const objPos = refreshed.data.position;
    const dxy = Math.hypot(objPos[0] - tcpPos[0], objPos[1] - tcpPos[1]);
    const dz = Math.abs(objPos[2] - tcpPos[2]);

    if (dxy > 0.018 || dz > 0.015) {
      const curJoints = tools.getJointPositions().data;
      const reCenter = planLocalApproach(
        tools,
        objPos,
        refreshed.data.yaw || 0,
        curJoints,
        { workspace: env.workspace, hoverOffsets: [0.06, 0.10, 0.14] }
      );
      if (reCenter.ok) {
        const moveRes = executeJointWaypoints(
          tools,
          [reCenter.targetJoints],
          APPROACH_SPEED_SCALE
        );
        if (!moveRes.ok) {
          return { ok: false, code: moveRes.error.code, message: moveRes.error.message, attempts: attempt };
        }
      }
    }
  }

  return {
    ok: false,
    code: 'GRASP_RETRY_EXHAUSTED',
    message: `Failed to grasp "${targetId}" after ${MAX_GRASP_ATTEMPTS} attempts.`,
  };
}

/**
 * Compute world-space TCP release target so the held object center lands
 * squarely at destination center with a safe 2 mm settle margin.
 */
function computeCompensatedReleasePose(tools, targetId, graspYaw, dest) {
  const heldObj = tools.getObjectPose(targetId).data;
  const tcpPos = tools.getEndEffectorPose().data.position;

  const dWorld = [
    heldObj.position[0] - tcpPos[0],
    heldObj.position[1] - tcpPos[1],
    heldObj.position[2] - tcpPos[2],
  ];

  const placeYaw = dest.yawTolerance != null
    ? graspYaw + ((dest.yaw || 0) - heldObj.yaw)
    : graspYaw;

  const deltaYaw = placeYaw - graspYaw;
  const c = Math.cos(deltaYaw);
  const s = Math.sin(deltaYaw);
  const offsetAtPlace = [
    c * dWorld[0] - s * dWorld[1],
    s * dWorld[0] + c * dWorld[1],
    dWorld[2],
  ];

  const dropMarginZ = 0.002;
  return {
    position: [
      dest.position[0] - offsetAtPlace[0],
      dest.position[1] - offsetAtPlace[1],
      dest.position[2] - offsetAtPlace[2] + dropMarginZ,
    ],
    yaw: placeYaw,
  };
}

function failResult(env, context, message, tools) {
  return {
    controller: 'atlas-optimized-v2',
    ok: false,
    error: message,
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    missionStatus: tools.getMissionStatus().data,
  };
}

/**
 * Run the ATLAS-6R autonomous pick-and-place mission.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */
export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const dest = env.destination;
  const targetId = dest?.targetObjectId || env.objects?.[0]?.id;

  if (!targetId) {
    return failResult(env, context, 'No target object found in environment.', tools);
  }

  ensureGripperOpen(tools);

  const objPoseRes = tools.getObjectPose(targetId);
  if (!objPoseRes.ok) {
    return failResult(env, context, objPoseRes.message, tools);
  }

  const obj = objPoseRes.data;
  const graspYaw = obj.yaw || 0;
  const startJoints = tools.getJointPositions().data;

  // 1. Plan paired hover->pick approaches and jointly optimize transit to pick
  const pickApproach = planLocalApproach(
    tools,
    obj.position,
    graspYaw,
    startJoints,
    { workspace: env.workspace }
  );
  if (!pickApproach.ok) {
    return failResult(env, context, pickApproach.reason, tools);
  }

  const pickGoalTargets = pickApproach.pairs.map((p) => ({
    joints: p.hoverJoints,
    extraCost: p.descentCost,
  }));
  const toPickHover = planCollisionFreePath(
    tools,
    startJoints,
    pickGoalTargets,
    env,
    { yaw: graspYaw }
  );
  if (!toPickHover.ok) {
    return failResult(env, context, toPickHover.reason, tools);
  }

  const pickTargetJoints = pickApproach.pairs[toPickHover.goalIndex].targetJoints;

  const tcpPickPreview = [...toPickHover.waypoints, pickTargetJoints].map(
    (q) => tools.computeFK(q).data.tcp.position
  );
  tools.setPlannedPath([tools.getEndEffectorPose().data.position, ...tcpPickPreview]);

  // 2. Execute transit to pick hover and descend to pick
  let exec = executeJointWaypoints(tools, toPickHover.waypoints, TRANSIT_SPEED_SCALE);
  if (!exec.ok) {
    return failResult(env, context, exec.error.message, tools);
  }

  exec = executeJointWaypoints(tools, [pickTargetJoints], APPROACH_SPEED_SCALE);
  if (!exec.ok) {
    return failResult(env, context, exec.error.message, tools);
  }

  // 3. Grasp with slip-fault inspection & recovery
  const grasp = graspWithRecovery(tools, targetId, env);
  if (!grasp.ok) {
    return failResult(env, context, grasp.message, tools);
  }

  // 4. Plan carried trajectory WITH held box active: compare lift-first vs direct transit
  const postGraspJoints = tools.getJointPositions().data;
  const postGraspTcp = tools.computeFK(postGraspJoints).data.tcp.position;
  const releasePose = computeCompensatedReleasePose(tools, targetId, graspYaw, dest);

  const placeApproach = planLocalApproach(
    tools,
    releasePose.position,
    releasePose.yaw,
    postGraspJoints,
    { workspace: env.workspace }
  );
  if (!placeApproach.ok) {
    return failResult(env, context, placeApproach.reason, tools);
  }

  const placeGoalTargets = placeApproach.pairs.map((p) => ({
    joints: p.hoverJoints,
    extraCost: p.descentCost,
  }));

  // Candidate A: direct transit from post-grasp pose to place hover
  let bestCarry = null;
  const directCarry = planCollisionFreePath(
    tools,
    postGraspJoints,
    placeGoalTargets,
    env,
    { yaw: releasePose.yaw }
  );
  if (directCarry.ok) {
    bestCarry = {
      waypoints: directCarry.waypoints,
      placeTargetJoints: placeApproach.pairs[directCarry.goalIndex].targetJoints,
      totalCost: directCarry.totalCost,
      strategy: `direct:${directCarry.strategy}`,
    };
  }

  // Candidate B: vertical lift off source platform first, then transit
  const liftPlan = planLocalApproach(
    tools,
    postGraspTcp,
    graspYaw,
    postGraspJoints,
    { workspace: env.workspace }
  );
  if (liftPlan.ok) {
    for (const lp of liftPlan.pairs.slice(0, 2)) {
      const checkLift = tools.checkCollision({
        fromJoints: postGraspJoints,
        toJoints: lp.hoverJoints,
      });
      if (!checkLift.ok || checkLift.data.colliding) continue;
      const liftCost = estimateSegmentCost(postGraspJoints, lp.hoverJoints);
      const afterLift = planCollisionFreePath(
        tools,
        lp.hoverJoints,
        placeGoalTargets,
        env,
        { yaw: releasePose.yaw }
      );
      if (afterLift.ok) {
        const total = liftCost + afterLift.totalCost;
        if (!bestCarry || total < bestCarry.totalCost) {
          bestCarry = {
            waypoints: [lp.hoverJoints, ...afterLift.waypoints],
            placeTargetJoints: placeApproach.pairs[afterLift.goalIndex].targetJoints,
            totalCost: total,
            strategy: `lift+${afterLift.strategy}`,
          };
        }
      }
    }
  }

  if (!bestCarry) {
    return failResult(env, context, 'Failed to plan collision-free carried path to destination.', tools);
  }

  const carryPreview = [...bestCarry.waypoints, bestCarry.placeTargetJoints].map(
    (q) => tools.computeFK(q).data.tcp.position
  );
  tools.setPlannedPath([postGraspTcp, ...carryPreview]);

  // 5. Execute carried transit and descend to release
  exec = executeJointWaypoints(tools, bestCarry.waypoints, TRANSIT_SPEED_SCALE);
  if (!exec.ok) {
    return failResult(env, context, exec.error.message, tools);
  }

  exec = executeJointWaypoints(tools, [bestCarry.placeTargetJoints], APPROACH_SPEED_SCALE);
  if (!exec.ok) {
    return failResult(env, context, exec.error.message, tools);
  }

  // 6. Release safely
  const openRes = tools.openGripper();
  if (!openRes.ok) {
    return failResult(env, context, openRes.message, tools);
  }

  const missionStatus = tools.getMissionStatus().data;
  return {
    controller: 'atlas-optimized-v2',
    ok: missionStatus.success,
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    graspAttempts: grasp.attempts,
    transitStrategy: bestCarry.strategy,
    missionStatus,
  };
}

export default runMission;
