# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Script namespace of the station: the published one, with what is true of YAM only replaced."""

from __future__ import annotations

import os
from typing import Any


def set_constants(env: Any) -> None:
    """Lengths that the published grasp tools hold as constants of the YAM gripper.

    A grasp pose is the point between the pads, so its height above the table must
    leave room for the part of the fingers below it.
    """
    from enpire.env.forge.cap import config
    from enpire.env.forge.cap.agent.tools import grasp_2d, grasp_3d_bb, grasp_anygrasp, segmentation

    grippers = env._grippers.values()
    lowest = config.TABLE_SURFACE_Z_M + max(float(jaws["fingertip"]) for jaws in grippers) + 0.002
    widest = min(float(jaws["max_opening"]) for jaws in grippers)
    grasp_2d._TWO_D_GRASP_PLANNER_Z_M = lowest + grasp_2d._TWO_D_GRASP_Z_OFFSET_M
    grasp_2d._TWO_D_GRASP_WIDTH_M = widest
    grasp_anygrasp.ANYGRASP_MIN_PLANNER_Z_M = float(os.environ.get("ANYGRASP_MIN_PLANNER_Z_M", lowest))
    grasp_anygrasp.GRIPPER_DEFAULT_WIDTH_M = widest
    # Points further from the camera are left out. The fixed camera of YAM is closer than 1.5 m
    grasp_anygrasp.ANYGRASP_MAX_DEPTH_M = 5.0
    grasp_2d._ANYGRASP_Z_RANGE = grasp_3d_bb._ANYGRASP_Z_RANGE = (1e-6, 5.0)
    segmentation._CAMERA_NAMES = tuple(env._cameras)


def make_namespace(env: Any, vlm_backend: str = "gemini", cfg: Any = None) -> dict[str, Any]:
    from enpire.env.forge.cap.env.real_bimanual_yam.skills import make_namespace as yam_namespace

    set_constants(env)
    namespace = yam_namespace(env, vlm_backend=vlm_backend, cfg=cfg)

    def go_home_fast(max_joint_vel: float = 3.0, keep_grippers: bool = True, **_: Any) -> dict[str, Any]:
        """Move both arms home quickly while keeping the grip of both hands."""
        return env.go_home(max_joint_vel, open_grippers=not keep_grippers)

    def get_task_info() -> dict[str, Any]:
        """The task in words, its length and the time now. After verify also the result."""
        return env.task_info()

    def learn_skill(skill_name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Let a policy steer the hands with camera images, and record it for the learner.

        params: control_mode (left, right or both), max_steps (200), rl_host and rl_port
        of the PLD actor (localhost, 8965), output_dir, record (True), task_description,
        delta_ee_translation_xyz_max (the largest step in m; None also lets the policy
        turn the hand and move the jaws), demo (a function of the observation that acts
        instead of the actor; recorded as a demonstration), reward (a function of the
        observation; 1 ends the skill as a success). Without a reward function the
        verdict at the end of the episode becomes the reward of the last step.
        """
        from enpire.env.forge.cap.env.station.learning import learn_skill as learn

        return learn(env, skill_name, params)

    namespace.update(
        learn_skill=learn_skill,
        go_home_fast=go_home_fast,
        get_task_info=get_task_info,
    )
    return namespace
