# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kinematics and collision check of the robot in ``STATION_ROBOT_DIR``. NumPy only.

``services/`` in that folder has ``robot.urdf`` with all arms at their bases,
``robot.json`` with the names of joints and links, and ``curobo.yml`` and
``scene.yml`` for cuRobo. The root of the URDF is the frame of the station while
the arms stand where the file has them; ``stand`` takes where they are now. A
hand link is the grasp frame: origin between the pads, +z towards the
fingertips, +x along the opening of the jaws, as in the published planners.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")


def services_dir(robot_dir: str | Path | None = None) -> Path:
    folder = robot_dir or os.environ.get("STATION_ROBOT_DIR")
    if not folder:
        raise RuntimeError("STATION_ROBOT_DIR is not set: the folder of the robot, with services/robot.json")
    path = Path(folder).expanduser() / "services"
    if not (path / "robot.json").is_file():
        raise FileNotFoundError(f"{path} has no robot.json with the models for the planners")
    return path


def _floats(text: str | None, default: str = "0 0 0") -> np.ndarray:
    return np.array([float(v) for v in (text or default).split()])


def _pose(xyz: Any, rotation: Rotation) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation.as_matrix(), xyz
    return out


class StationKinematics:
    """Forward and differential kinematics of the arms ``left`` and ``right``."""

    def __init__(self, robot_dir: str | Path | None = None) -> None:
        self.folder = services_dir(robot_dir)
        self.robot = json.loads((self.folder / "robot.json").read_text())
        if missing := set(SIDES) - set(self.robot["arms"]):
            raise ValueError(f"the published tools need arms called left and right; missing: {sorted(missing)}")
        self.joints = {side: list(self.robot["arms"][side]["joints"]) for side in SIDES}
        self.hands = {side: self.robot["arms"][side]["hand_link"] for side in SIDES}
        self.dof = {side: len(names) for side, names in self.joints.items()}
        self.root = np.eye(4)  # Pose of the root of the URDF in the frame of the station
        self._links = {}  # child link -> (joint, type, parent, origin, axis)
        limits = {}
        for joint in ET.parse(self.folder / "robot.urdf").getroot().findall("joint"):
            name, origin, axis = joint.attrib["name"], joint.find("origin"), joint.find("axis")
            xyz, rpy = (_floats(None if origin is None else origin.get(k)) for k in ("xyz", "rpy"))
            self._links[joint.find("child").get("link")] = (
                name, joint.get("type"), joint.find("parent").get("link"),
                _pose(xyz, Rotation.from_euler("xyz", rpy)),
                _floats(None if axis is None else axis.get("xyz"), "1 0 0"),
            )
            if joint.find("limit") is not None:
                limits[name] = [float(joint.find("limit").get(k, 0)) for k in ("lower", "upper")]
        self.range = {side: np.array([limits[name] for name in names]) for side, names in self.joints.items()}

    def link_poses(self, side: str, q: np.ndarray, links: tuple[str, ...], held: dict | None = None) -> dict[str, np.ndarray]:
        """4 x 4 poses of some links for the joint angles of one arm. held: other joints."""
        values = {**(held or {}), **dict(zip(self.joints[side], np.asarray(q, dtype=np.float64).reshape(self.dof[side])))}
        poses: dict[str, np.ndarray] = {}

        def place(link: str) -> np.ndarray:
            if link not in poses:
                if link not in self._links:
                    return self.root
                name, kind, parent, origin, axis = self._links[link]
                pose, value = place(parent) @ origin, float(values.get(name, 0.0))
                if kind == "prismatic":
                    pose = pose @ _pose(axis * value, Rotation.identity())
                elif kind != "fixed":
                    pose = pose @ _pose(np.zeros(3), Rotation.from_rotvec(axis * value))
                poses[link] = pose
            return poses[link]

        for link in links:
            place(link)
        return poses

    def stand(self, bases: dict[str, Any]) -> None:
        """Take the measured 4 x 4 poses of the arm bases. They may only move together."""
        roots = []
        for side in SIDES:
            link = self.robot["arms"][side]["base_link"]
            at = np.linalg.inv(self.root) @ self.link_poses(side, np.zeros(self.dof[side]), (link,)).get(link, self.root)
            roots.append(np.asarray(bases[side], dtype=np.float64) @ np.linalg.inv(at))
        if np.abs(roots[0] - roots[1]).max() > 0.002:
            raise ValueError("the arms have moved relative to each other; the models for planning have them on one body")
        self.root = roots[0]

    def hand_pose(self, side: str, q: np.ndarray) -> np.ndarray:
        return self.link_poses(side, q, (self.hands[side],))[self.hands[side]]

    def forward_kinematics(self, left_jp: np.ndarray, right_jp: np.ndarray):
        """left position, left quaternion (xyzw), right position, right quaternion."""
        out = []
        for side, q in zip(SIDES, (left_jp, right_jp)):
            pose = self.hand_pose(side, q)
            out += [pose[:3, 3].copy(), Rotation.from_matrix(pose[:3, :3]).as_quat()]
        return tuple(out)

    def jacobian(self, side: str, q: np.ndarray) -> np.ndarray:
        """6 x joints: linear and angular velocity of the hand, in the station frame."""
        moved = {name: link for link, (name, *_) in self._links.items()}
        links = tuple(moved[name] for name in self.joints[side])
        poses = self.link_poses(side, q, (*links, self.hands[side]))
        tip, out = poses[self.hands[side]][:3, 3], np.zeros((6, len(links)))
        for i, link in enumerate(links):
            axis = poses[link][:3, :3] @ self._links[link][4]
            out[:3, i], out[3:, i] = np.cross(axis, tip - poses[link][:3, 3]), axis
        return out

    def differential_ik(
        self,
        side: str,
        q: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        *,
        iterations: int = 20,
        damping: float = 0.03,
        rest: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Joint angles near q for a hand pose, with the errors left in m and rad.

        For small steps from where the arm is. Where an arm has a spare joint,
        ``rest`` pulls it towards a posture without moving the hand.
        """
        low, high = self.range[side].T
        q = np.clip(np.asarray(q, dtype=np.float64).reshape(self.dof[side]), low, high)
        for i in range(iterations + 1):
            pose = self.hand_pose(side, q)
            dp = np.asarray(position, dtype=np.float64) - pose[:3, 3]
            dr = Rotation.from_matrix(np.asarray(rotation) @ pose[:3, :3].T).as_rotvec()
            if i == iterations or (np.linalg.norm(dp) < 1e-5 and np.linalg.norm(dr) < 1e-4):
                break
            jac = self.jacobian(side, q)
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), np.concatenate([dp, dr]))
            if rest is not None and self.dof[side] > 6:
                step += (np.eye(self.dof[side]) - np.linalg.pinv(jac) @ jac) @ (0.05 * (np.asarray(rest) - q))
            q = np.clip(q + np.clip(step, -0.2, 0.2), low, high)
        return q, float(np.linalg.norm(dp)), float(np.linalg.norm(dr))


class StationCollision:
    """Checks joint angles against the scene and the other arm.

    It stands where the YAM planner uses its MuJoCo model, with the same calls,
    and uses the spheres of ``curobo.yml`` and the boxes of ``scene.yml``. As
    there, contacts within one arm are not reported; cuRobo's own
    self-collision cost covers those.
    """

    def __init__(self, kinematics: StationKinematics) -> None:
        self._kin = kinematics
        config = yaml.safe_load((kinematics.folder / "curobo.yml").read_text())
        config = config.get("robot_cfg", config)["kinematics"]
        self._held = config.get("lock_joints") or {}
        buffer = config.get("collision_sphere_buffer") or 0.0
        self._spheres = {side: ([], [], []) for side in SIDES}
        for link, spheres in config["collision_spheres"].items():
            side = self._side_of(link)
            for s in spheres if side else ():
                wide = buffer.get(link, 0.0) if isinstance(buffer, dict) else float(buffer)
                if s["radius"] + wide > 0:
                    for column, value in zip(self._spheres[side], (link, s["center"], s["radius"] + wide)):
                        column.append(value)
        scene = yaml.safe_load((kinematics.folder / "scene.yml").read_text()) or {}
        self._boxes = [
            (name, _pose(box["pose"][:3], Rotation.from_quat(np.roll(box["pose"][3:7], -1))), np.array(box["dims"]) / 2)
            for name, box in (scene.get("cuboid") or {}).items()
        ]

    def _side_of(self, link: str) -> str | None:
        """The arm whose first joint or base a link hangs on."""
        bases = {self._kin.robot["arms"][side].get("base_link"): side for side in SIDES}
        while link in self._kin._links:
            if link in bases:
                return bases[link]
            name, _, parent, *_ = self._kin._links[link]
            for side in SIDES:
                if name in self._kin.joints[side]:
                    return side
            link = parent
        return bases.get(link)

    def set_gripper_qpos(self, left_gripper: float | None = None, right_gripper: float | None = None) -> None:
        """The fingers stay as curobo.yml has them, so there is nothing to set."""

    def check_collision_verbose(self, left_jp: np.ndarray, right_jp: np.ndarray) -> tuple[bool, list[str]]:
        placed, found = {}, []
        for side, q in zip(SIDES, (left_jp, right_jp)):
            links, centres, radii = self._spheres[side]
            poses = self._kin.link_poses(side, q, tuple(dict.fromkeys(links)), self._held)
            frames = np.stack([poses[link] for link in links])
            centres = np.einsum("nij,nj->ni", frames[:, :3, :3], np.array(centres)) + frames[:, :3, 3]
            placed[side] = (links, centres, np.array(radii))
            for name, pose, half in self._boxes:
                local = (centres - pose[:3, 3]) @ pose[:3, :3]
                gap = np.linalg.norm(np.maximum(np.abs(local) - half, 0), axis=1) - placed[side][2]
                found += [f"{links[i]} <-> {name} (dist={gap[i]:.4f})" for i in np.flatnonzero(gap < 0)]
        (ln, lc, lr), (rn, rc, rr) = placed["left"], placed["right"]
        gap = np.linalg.norm(lc[:, None] - rc[None], axis=2) - lr[:, None] - rr[None]
        found += [f"{ln[i]} <-> {rn[j]} (dist={gap[i, j]:.4f})" for i, j in zip(*np.nonzero(gap < 0))]
        return bool(found), found

    def check_collision(self, left_jp: np.ndarray, right_jp: np.ndarray) -> bool:
        return self.check_collision_verbose(left_jp, right_jp)[0]
