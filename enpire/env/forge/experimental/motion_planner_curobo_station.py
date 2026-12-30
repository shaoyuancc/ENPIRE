# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuRobo motion planner for the robot in ``STATION_ROBOT_DIR``."""

from __future__ import annotations

from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from enpire.env.forge.experimental.motion_planner_curobo import YamMotionPlannerCurobo
from enpire.env.forge.robot.station.model import StationCollision, StationKinematics

# Lists in the robot file with one number for each joint
_PER_JOINT = ("default_joint_position", "null_space_weight", "cspace_distance_weight", "max_acceleration", "max_jerk")


class StationMotionPlannerCurobo(YamMotionPlannerCurobo):
    """The published planner with the models of another two-arm robot.

    cuRobo's self-collision cost is on, because nothing is known about the size
    of the arms. The check of the result uses the same spheres.
    """

    ROBOT_TYPE = "station"
    _self_collision = True
    # Every plan costs as much as a full batch: 0.4 s for one goal, 6.3 s for 16 (one
    # RTX 4090, two arms with 7 joints). Most calls have one goal, so goals go one by one.
    _batch_capacity = 1

    def __init__(self, **kwargs: Any) -> None:
        self._model = StationKinematics()
        self._left_dof, self._right_dof = self._model.dof["left"], self._model.dof["right"]
        self._goal_frames = (self._model.hands["left"], self._model.hands["right"])
        folder = self._model.folder
        super().__init__(folder / "curobo.yml", folder / "robot.urdf", **kwargs)

    def _make_kinematics(self) -> Any:
        return self._model

    def _make_validator(self) -> Any:
        return StationCollision(self._model)

    def _stand(self, arm_bases: dict[str, Any] | None) -> None:
        """cuRobo works in the frame of the URDF, so the scene moves when the robot does."""
        if arm_bases is None:
            return
        self._model.stand(arm_bases)
        if self._static_world_cfg is not None and np.abs(self._model.root - self._scene_root).max() > 0.001:
            self._static_world_cfg = self._build_world_cfg().get_mesh_world()
            self._refresh_world()

    def plan_to_pose(self, *args: Any, arm_bases: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        self._stand(arm_bases)
        return super().plan_to_pose(*args, **kwargs)

    def plan_batch_to_pose(self, *args: Any, arm_bases: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        self._stand(arm_bases)
        return super().plan_batch_to_pose(*args, **kwargs)

    def _make_pose(self, pos: np.ndarray, quat_xyzw: np.ndarray) -> Any:
        root = np.linalg.inv(self._model.root)
        turned = Rotation.from_matrix(root[:3, :3]) * Rotation.from_quat(quat_xyzw)
        return super()._make_pose(np.asarray(pos) @ root[:3, :3].T + root[:3, 3], turned.as_quat())

    def _load_robot_cfg(self) -> dict[str, Any]:
        """The joints of the left arm come first here, whatever the file does."""
        robot_cfg = super()._load_robot_cfg()
        kin = robot_cfg["kinematics"]
        kin["tool_frames"] = list(self._goal_frames)
        cspace = kin["cspace"]
        names = self._model.joints["left"] + self._model.joints["right"]
        if set(names) != set(cspace["joint_names"]):
            raise ValueError("curobo.yml and robot.json name different joints")
        order = [cspace["joint_names"].index(name) for name in names]
        for key in _PER_JOINT:
            if isinstance(cspace.get(key), list):
                cspace[key] = [cspace[key][i] for i in order]
        cspace["joint_names"] = self._joint_names = names
        return robot_cfg

    def _build_world_cfg(self) -> Any:
        scene = yaml.safe_load((self._model.folder / "scene.yml").read_text())
        self._scene_root = self._model.root.copy()
        root = np.linalg.inv(self._scene_root)
        for box in (scene.get("cuboid") or {}).values():
            turned = Rotation.from_matrix(root[:3, :3]) * Rotation.from_quat(np.roll(box["pose"][3:7], -1))
            box["pose"] = [*(root[:3, :3] @ box["pose"][:3] + root[:3, 3]).tolist(), *np.roll(turned.as_quat(), 1).tolist()]
        return self._WorldConfig.create(scene)
