# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``learn_skill`` on a station: one stretch of an episode that a learned policy steers.

A script brings the arms to where the skill begins, calls ``learn_skill`` and goes
on afterwards. The parts are the published ones: ``RLInterface`` asks the PLD actor
for actions, and ``RecordEpisodeWrapper`` writes what the PLD learner reads. Actions
are those of ``delta_ee_pose``: a step of the hand in the frame of the station, added
to the last commanded pose.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from enpire.env.forge.cap.env.station.env import StationEnv
from enpire.env.forge.robot.station.model import SIDES, StationKinematics
from enpire.policy.rl.record_episode_wrapper import RecordEpisodeWrapper

_IMAGE_SIZE = (256, 256)
_POLICY_FREQ_HZ = 30.0
_IDENTITY_ROT6D = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)
_LOST_M = 0.003  # The hand cannot get closer to the pose than this: count on from where it can be


class StationLearningEnv(gym.Env):
    """The observations and actions of ``YamRealEnv`` in its mode ``delta_ee_pose``."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, env: StationEnv, sides: tuple[str, ...], *, translation_max: Any = None) -> None:
        self.station, self.sides = env, sides
        self.kinematics = StationKinematics()
        self._ticks = max(1, round(1.0 / _POLICY_FREQ_HZ / env.dt))  # Control steps per action
        self.control_period = self._ticks * env.dt
        self.policy_control_freq = 1.0 / self.control_period
        # With a limit the skill only shifts the hand; it neither turns it nor moves the jaws
        self._translation_max = None if translation_max is None else np.asarray(translation_max, dtype=np.float64)
        self.observation_space = gym.spaces.Dict()
        self.action_space = gym.spaces.Dict()
        self._target: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._last_dz = dict.fromkeys(SIDES, 0.0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Begin from the last command. The episode itself was started by the script runner."""
        self.kinematics.stand(self.station.arm_bases())
        for side in self.sides:
            pose = self.kinematics.hand_pose(side, self.station._command[side][:-1])
            self._target[side] = pose[:3, 3], pose[:3, :3]
        self._last_dz = dict.fromkeys(SIDES, 0.0)
        return self._observe(), {}

    def _observe(self) -> dict[str, np.ndarray]:
        obs: dict[str, np.ndarray] = {}
        for side in SIDES:
            state = self.station.get_observations(side)
            rotation = Rotation.from_quat(state["ee_quat"]).as_matrix()
            obs[f"{side}_ee_pos"] = state["ee_pos"].astype(np.float32)
            obs[f"{side}_ee_rot6d"] = np.concatenate([rotation[:, 0], rotation[:, 1]]).astype(np.float32)
            obs[f"{side}_gripper_pos"] = state["gripper_pos"].astype(np.float32)
        if self.station.environment.has_cameras:
            for camera in self.station._profile.camera_names:
                image = self.station.render_rgb(camera)
                obs[f"{camera}_camera_image"] = cv2.resize(image, _IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        return obs

    def step(self, action: dict[str, Any]):
        self.kinematics.stand(self.station.arm_bases())  # The arms may ride on another part
        rows = {side: self._rows(side, action) for side in self.sides}
        self.station._run(rows)
        over = self.station.environment.done
        # The pictures of the end are gone with the episode, and the last ones stand for them
        return ({} if over else self._observe()), 0.0, False, over, {}

    def _rows(self, side: str, action: dict[str, Any]) -> np.ndarray:
        """Commands of one arm and its jaws for the control steps of one action."""
        held = self.station._command[side]
        shift = np.asarray(action[f"{side}_ee_pos"], dtype=np.float64).reshape(3)
        turn, jaws = np.eye(3), held[-1]
        if self._translation_max is not None:
            shift = np.clip(shift, -self._translation_max, self._translation_max)
        else:
            from enpire.env.forge.robot.yam.kinematics import _rot6d_to_rot_matrix

            turn = _rot6d_to_rot_matrix(action[f"{side}_ee_rot6d"])
            share = float(np.clip(np.ravel(action[f"{side}_gripper_pos"])[0], 0.0, 1.0))
            # Closed means a grip here, as set_gripper(0) does
            jaws = share * self.station._grippers[side]["max_opening"] if share > 0.01 else -self.station._squeeze[side]
        position, rotation = (np.array(v) for v in self._target[side])
        if self._last_dz[side] < 0.0 < shift[2]:  # After pressing down, go up from where the hand is
            position[2] = self.station.get_observations(side)["ee_pos"][2]
        self._last_dz[side] = float(shift[2])
        position, rotation = position + shift, turn @ rotation
        joints, off, _ = self.kinematics.differential_ik(side, held[:-1], position, rotation, rest=held[:-1])
        most = 0.95 * self.station._limits[side][0][:-1] * self.control_period
        step = joints - held[:-1]
        slower = min(1.0, float((most / np.maximum(np.abs(step), 1e-12)).min()))
        joints = held[:-1] + slower * step
        if slower < 1.0 or off > _LOST_M:
            reached = self.kinematics.hand_pose(side, joints)
            position, rotation = reached[:3, 3], reached[:3, :3]
        self._target[side] = position, rotation
        share = np.arange(1, self._ticks + 1)[:, None] / self._ticks
        rows = held[None] + share * (np.append(joints, jaws) - held)[None]
        rows[:, -1] = jaws
        return rows


class StationRecorder(RecordEpisodeWrapper):
    """The published recorder, with this station in its metadata instead of the YAM one."""

    def _get_metadata(self) -> dict[str, Any]:
        metadata = super()._get_metadata()
        about = self.env.unwrapped.station.environment.about
        metadata["station_metadata"] = {"robot": about["robot"], "task": about["task"], "world_frame": "station"}
        return metadata


def _sides(control_mode: str) -> tuple[str, ...]:
    if control_mode not in ("left", "right", "both"):
        raise ValueError(f"control_mode must be left, right or both, not {control_mode!r}")
    return SIDES if control_mode == "both" else (control_mode,)


def _demo_action(demo: Callable[[dict], Any], obs: dict[str, np.ndarray], sides: tuple[str, ...]) -> dict[str, np.ndarray]:
    """A full action from what a demonstration gives: a dict, or 3 numbers for each arm that moves."""
    action = {}
    for side in SIDES:
        action[f"{side}_ee_pos"] = np.zeros(3, dtype=np.float32)
        action[f"{side}_ee_rot6d"] = _IDENTITY_ROT6D.copy()
        action[f"{side}_gripper_pos"] = obs[f"{side}_gripper_pos"].copy()
    given = demo(obs)
    if not isinstance(given, dict):
        given = {f"{side}_ee_pos": part for side, part in zip(sides, np.reshape(given, (len(sides), 3)))}
    return {**action, **{key: np.asarray(value, dtype=np.float32) for key, value in given.items()}}


def learn_skill(env: StationEnv, skill_name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    from enpire.env.forge.cap.config import LEARN_SKILL_DATA_PATH
    from enpire.env.forge.experimental.rl_interface import RLInterface

    params = dict(params or {})
    sides = _sides(params.pop("control_mode", "both"))
    host = params.pop("rl_host", None) or os.environ.get("PLD_ACTOR_HOST", "localhost")
    port = int(params.pop("rl_port", None) or 8965)
    max_steps = int(params.pop("max_steps", 200))
    limit = params.pop("delta_ee_translation_xyz_max", (0.0003, 0.0003, 0.0006))
    demo, reward_of = params.pop("demo", None), params.pop("reward", None)
    record = bool(params.pop("record", True))
    # `enpire rl collect` says where its learner looks
    folder = params.pop("output_dir", None) or os.environ.get("LEARN_SKILL_OUTPUT_DIR") or Path(LEARN_SKILL_DATA_PATH) / skill_name
    folder = Path(folder).expanduser().resolve()
    words = params.pop("task_description", skill_name)
    if params:
        raise ValueError(f"unknown params: {sorted(params)}")
    if not env.environment.has_cameras:
        raise RuntimeError("the learned policies need camera images, which this experiment does not show")

    learning = StationLearningEnv(env, sides, translation_max=limit)
    recorder = StationRecorder(learning, output_dir=str(folder), record=record)
    policy = None
    steps, reward, success = 0, 0.0, None
    try:
        obs, _ = recorder.reset(options={"start_new_episode": True, "task_name": skill_name, "force_reset": True})
        if demo is None:
            # The scene waits for the policy, also for the minute that its first answer takes
            waits = {"request_timeout": 180.0, "timeout_fallback_action": "raise"} if env.clock_waits else {}
            policy = RLInterface(server_address=f"{host}:{port}", fallback_control_mode="delta_ee_pose", **waits)
            policy.reset()
        while steps < max_steps and not env.environment.done:
            if policy is None:
                action = {**_demo_action(demo, obs, sides), "source": "human"}
            else:
                action, info = policy.get_action({**obs, "annotation.task": words})
                action["source"] = info.get("action_source", "rl")
            obs, _, _, over, _ = recorder.step(action)
            steps += 1
            if reward_of is not None and not over:
                reward = float(reward_of(obs))
                if reward >= 1.0:
                    success = True
                    break
    except BaseException:
        recorder.finalize_episode(discard_episode=True)
        recorder.close()
        raise

    def finish(outcome: dict[str, Any] | None) -> None:
        """Write the episode. Without a reward function the verdict of the station is the reward."""
        good = success if reward_of is not None else bool(outcome and outcome["success"])
        recorder.finalize_episode(
            discard_episode=steps < 2 or (reward_of is None and outcome is None),
            episode_terminal_event="success" if good else "fail",
            episode_terminal_reward=1.0 if good else max(0.0, reward),
            episode_terminal_done=True,
        )
        recorder.close()

    if not record:
        recorder.close()
    elif reward_of is not None:
        finish(None)
    else:
        env.at_end.append(finish)
    return {
        "success": True,  # As published: it ran to its end. Whether the task is done is in "reached"
        "steps_executed": steps,
        "info": {"reached": success, "reward": reward, "seconds": steps * learning.control_period, "output_dir": str(folder) if record else None},
    }
