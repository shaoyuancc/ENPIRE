# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct-mode CaP environment for a station behind ``station_link``.

It has the calls of ``RealYamEnv``, so the published tools run unchanged. They
move two arms, ``left`` and ``right``, and the jaws on them. All other parts of
the robot keep their last command, and ``describe`` names them. The
world frame of the tools is the frame of the station: origin on the belt
surface, z up, table top at z = 0.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from enpire.env.forge.cap.env.base.profile import ArmProfile, RobotProfile
from enpire.env.forge.robot.station.environment import StationEnvironment
from enpire.env.forge.robot.station.model import SIDES

# The tools give gripper limits for the motor of the YAM gripper, in rad/s and
# N m. Its jaws move 0.096 m in 6.57 rad, so these are the
# same limits at the jaws, for any gripper.
_JAW_M_PER_RAD = 0.096 / 6.57
_CHUNK_S = 1.0  # Longest motion in one call to the station
_JAW_STEPS = 2  # The same while jaws are on their way, because their command follows what they feel
_STILL_RAD_S = 0.01


def camera_names(environment: StationEnvironment) -> dict[str, str]:
    """The names that the tools use, and the station's own ones, for each camera.

    ``left`` and ``right`` are those on the arms, or on what the arms carry;
    ``top`` is the first of the others.
    """
    names: dict[str, str] = {}
    cameras = environment.about["cameras"]
    for name, camera in cameras.items():
        names.setdefault(environment.carrier(camera.get("on")) or "top", name)
    return {**{name: name for name in cameras}, **names}


def make_profile(environment: StationEnvironment) -> RobotProfile:
    """The arms that the station has, in the form that the tools read."""
    about = environment.about
    arms = {}
    for side in SIDES:
        joints = about["parts"][side]["joints"]
        limits = np.array([[joint["low"], joint["high"]] for joint in joints], dtype=np.float64)
        # The station has its own joint control, so there are no gains to choose.
        gains = np.zeros(len(joints) + 1)
        arms[side] = ArmProfile(
            name=side,
            dof=len(joints),
            joint_limits_low=limits[:, 0],
            joint_limits_high=limits[:, 1],
            home_joint_pos=np.array([joint["home"] for joint in joints], dtype=np.float64),
            home_gripper_pos=np.ones(1),
            gripper_min=0.0,
            gripper_max=1.0,
            interp_kp=gains,
            interp_kd=gains,
            ee_frame_name=f"{side}_grasp",
        )
    rate = 1.0 / float(about["control_dt"])
    aliases = camera_names(environment)
    return RobotProfile(
        name=str(about["robot"]),
        arms=arms,
        camera_names=tuple(name for name in ("top", *SIDES) if name in aliases),
        control_freq_hz=rate,
        policy_freq_hz=rate,
        camera_obs_key_map=aliases,
    )


def retime(times: np.ndarray, path: np.ndarray, speed: np.ndarray, acceleration: np.ndarray, dt: float) -> np.ndarray:
    """The path sampled every dt seconds, no faster than asked and within the limits of each column.

    The published timing gives all joints one speed and starts and stops at once.
    Here the progress along the path is slowed where a joint would be too fast,
    and it speeds up and brakes within the accelerations.
    """
    keep = np.concatenate([[True], np.diff(times) > 1e-9])
    times, path = times[keep] - times[0], path[keep]
    if len(times) < 2:
        return path[-1:]
    # Fine enough for the time that it may take, not only for the time that was asked
    fastest = (np.abs(np.diff(path, axis=0)) / np.diff(times)[:, None] / speed).max()
    longest = times[-1] * max(1.0, fastest) + 2 * np.sqrt((np.ptp(path, axis=0) / acceleration).max())
    fine = np.linspace(0.0, times[-1], int(np.ceil(longest / (dt / 4))) + 1)
    points = np.stack([np.interp(fine, times, column) for column in path.T], axis=1)
    step = fine[1] - fine[0]
    slope = np.abs(np.diff(points, axis=0)) / step  # Change per second of the asked timing
    top = np.minimum(1.0, 1.0 / np.maximum((slope / speed).max(1), 1e-9))
    push = 1.0 / np.maximum((slope / acceleration).max(1), 1e-9)
    rate = np.concatenate([[0.0], np.minimum(top[1:], top[:-1]), [0.0]])
    for i in range(1, len(rate)):
        rate[i] = min(rate[i], np.sqrt(rate[i - 1] ** 2 + 2 * push[i - 1] * step))
    for i in range(len(rate) - 2, -1, -1):
        rate[i] = min(rate[i], np.sqrt(rate[i + 1] ** 2 + 2 * push[i] * step))
    clock = np.concatenate([[0.0], np.cumsum(2 * step / np.maximum(rate[1:] + rate[:-1], 1e-6))])
    at = np.interp(np.arange(1, int(np.ceil(clock[-1] / dt)) + 1) * dt, clock, fine)
    return np.stack([np.interp(at, fine, column) for column in points.T], axis=1)


class StationEnv:
    """The arms, grippers and cameras of one episode."""

    def __init__(self, environment: StationEnvironment, *, seed: int | None = None) -> None:
        self.environment = environment
        self._lock = threading.RLock()  # One connection for all threads of the tools
        self._recorder: Any | None = None
        self._images: dict[str, Any] | None = None
        self.after_motion: Callable[[int], None] | None = None  # Called with the number of the motion
        self._motions = 0
        self.at_end: list[Callable[[dict[str, Any] | None], None]] = []  # Called with the result, or None
        environment.images = False  # Images are asked for when a tool wants them
        environment.reset(seed=seed)
        self.seed, self.outcome = int(seed or 0), None
        about = environment.about
        parts = about["parts"]
        if missing := set(SIDES) - {name for name, part in parts.items() if part["kind"] == "arm"}:
            raise ValueError(f"the published tools need arms called left and right; missing: {sorted(missing)}")
        self.jaws = {}  # The part that is the gripper of each arm
        for name, part in parts.items():
            if part["kind"] == "jaws" and part.get("on") in SIDES:
                self.jaws.setdefault(part["on"], name)
        if missing := set(SIDES) - set(self.jaws):
            raise ValueError(f"the published tools need parallel jaws on both arms; missing on: {sorted(missing)}")
        self.still = {name: part["kind"] for name, part in parts.items() if name not in (*SIDES, *self.jaws.values())}
        self.dt = float(about["control_dt"])
        self._profile = make_profile(environment)
        self._cameras = camera_names(environment)
        self._grippers = {
            side: {**parts[jaws], "speed": float(parts[jaws]["joints"][0]["speed"])} for side, jaws in self.jaws.items()
        }
        # Where the numbers of each arm, joints and then jaws, are in an action
        place = {(item["part"], item["name"]): i for i, item in enumerate(about["action"])}
        self._places = {
            side: [place[side, joint["name"]] for joint in parts[side]["joints"]]
            + [place[self.jaws[side], self._grippers[side]["joints"][0]["name"]]]
            for side in SIDES
        }
        self._idle = environment.home()  # What the parts that nothing here moves are told
        self._command = {side: self._idle[self._places[side]] for side in SIDES}
        self._closing: dict[str, dict[str, Any]] = {}  # Jaws on their way, see set_gripper
        self._since_frame = 0  # Control steps since the last frame of the videos
        self._squeeze = {side: max(0.0, -float(about["action"][self._places[side][-1]]["low"])) for side in SIDES}
        self._limits = {
            side: tuple(
                np.array([joint[key] for joint in parts[side]["joints"]] + [last], dtype=np.float64)
                for key, last in (("speed", self._grippers[side]["speed"]), ("acceleration", np.inf))
            )
            for side in SIDES
        }

    # ------------------------------------------------------------------
    # What the arms measure
    # ------------------------------------------------------------------

    def _part(self, name: str) -> dict[str, Any]:
        return self.environment.last["parts"][name]

    def _opening(self, side: str) -> float:
        return float(np.ravel(self._part(self.jaws[side])["joints"])[0])

    def arm_bases(self) -> dict[str, np.ndarray]:
        """4 x 4 poses of the bases of the arms as measured now. They may ride on another part."""
        with self._lock:
            self._refresh()
            bases = {side: np.eye(4) for side in SIDES}
            for side, base in bases.items():
                base[:3, :3], base[:3, 3] = self._part(side)["rotation"], self._part(side)["position"]
            return bases

    @property
    def time(self) -> float:
        """Seconds since the start of the episode."""
        return float(self.environment.last["time"])

    @property
    def clock_waits(self) -> bool:
        """Whether the scene stands still while a program computes."""
        return self.environment.about.get("clock", "paused") == "paused"

    def describe(self) -> dict[str, Any]:
        """What the task is, and how long it may take."""
        about = self.environment.about
        return {
            "robot": about["robot"],
            "task": about["task"],
            "words": about["words"],
            "seconds": about["seconds"],
            "seed": self.seed,
            **({"still_parts": {**self.still, "note": "No function moves these parts. They keep their last command."}} if self.still else {}),
        }

    def verify(self, success: bool | None = None, score: float | None = None, **details: Any) -> dict[str, Any]:
        """End the episode. The station says how it went.

        A practice task has a verdict of its own: ``verify.py`` gives success, and perhaps a
        score from 0 to 1 and details. It takes the place of that of the station, which is
        kept under ``station``. The verdict on the station's own task is always that of the station.
        """
        if success is not None and self.environment.task:
            print("[station] The verdict on this task is that of the station. For your own, make a practice task.")
            success = None
        result = self.environment.verify()
        self.outcome = {
            "success": result.success,
            "score": result.score,
            "reason": result.reason,
            **{key: value for key, value in result.metrics.items() if key not in ("success", "score")},
        }
        if success is not None:
            score = float(success) if score is None else float(score)
            self.outcome = {"success": bool(success), "score": score, "reason": result.reason, **details, "verdict": "verify.py", "station": self.outcome}
        self._tell_end()
        return self.outcome

    def _tell_end(self) -> None:
        listeners, self.at_end = self.at_end, []
        for listener in listeners:
            listener(self.outcome)

    def task_info(self) -> dict[str, Any]:
        """The task for a script. Whether it succeeded is only known after verify."""
        if self.outcome is None:
            return {**self.describe(), "time": self.time}
        return {**self.outcome, "reward": self.outcome["score"], "method": self.outcome.get("verdict", "station")}

    def _moved(self) -> None:
        self._motions += 1
        if self.after_motion and self.environment.has_cameras and not self.environment.done:
            self.after_motion(self._motions)

    def _refresh(self) -> None:
        if not self.clock_waits and not self.environment.done:
            self.environment.observe(images=False)

    def get_observations(self, side: str) -> dict[str, np.ndarray]:
        """Return {joint_pos, gripper_pos(1), ee_pos(3), ee_quat(4)} for one arm."""
        with self._lock:
            self._refresh()
            arm, hand = self._part(side), self._part(self.jaws[side])
            open_share = self._opening(side) / self._grippers[side]["max_opening"]
            return {
                "joint_pos": np.array(arm["joints"], dtype=np.float64),
                "gripper_pos": np.array([np.clip(open_share, 0.0, 1.0)]),
                "ee_pos": np.array(hand["position"], dtype=np.float64),
                "ee_quat": Rotation.from_matrix(np.asarray(hand["rotation"])).as_quat(),
            }

    # ------------------------------------------------------------------
    # Motion
    # ------------------------------------------------------------------

    def _actions(self, commands: dict[str, np.ndarray]) -> np.ndarray:
        """Rows for the station from (steps x joints + 1) for each arm."""
        rows = np.repeat(self._idle[None], len(commands["left"]), 0)
        for side, places in self._places.items():
            rows[:, places] = commands[side]
        return rows

    def _run(self, commands: dict[str, np.ndarray]) -> None:
        """Send commands step by step. Arms that are not named keep theirs, and so do jaws whose command stays the same.

        Jaws that set_gripper left on their way go on, whatever the arms do meanwhile.
        """
        steps = len(next(iter(commands.values())))
        full = {side: commands.get(side, np.repeat(self._command[side][None], steps, 0)) for side in SIDES}
        keep = [side for side in SIDES if np.allclose(full[side][:, -1], self._command[side][-1], rtol=0, atol=1e-9)]
        self._closing = {side: way for side, way in self._closing.items() if side in keep}
        every = self._frame_every() if self._recorder is not None and self.environment.has_cameras else None
        start = 0
        with self._lock:
            while start < steps:
                if self.environment.done:
                    raise RuntimeError("The episode is over")
                chunk = _JAW_STEPS if self._closing else max(1, round(_CHUNK_S / self.dt))
                part = {side: full[side][start : start + chunk].copy() for side in SIDES}
                for side in keep:
                    part[side][:, -1] = self._jaw_commands(side, len(part[side]))
                count = len(part["left"])
                self._since_frame += count
                frames = every and (every if count >= every else count if self._since_frame >= every else None)
                observation = self.environment.run(self._actions(part), every=frames).observation
                self._images = None
                if frames:
                    self._since_frame = 0
                    self._push_frames(observation.pop("frames", None))
                for side in SIDES:
                    self._command[side] = part[side][-1].copy()
                    if side in self._closing:
                        self._follow_jaws(side, count)
                start += count

    def _jaw_commands(self, side: str, count: int) -> np.ndarray:
        """The next commands of jaws that keep their target: towards it, no faster and no harder than asked."""
        command, way = self._command[side][-1], self._closing.get(side)
        if way is None:
            return np.full(count, command)
        rows = []
        for _ in range(count):
            command += np.clip(way["target"] - command, -way["step"], way["step"])
            if way["squeezes"]:
                command = max(command, way["jaws"] - max(way["ahead"], way["step"]))
            rows.append(command)
        return np.array(rows)

    def _follow_jaws(self, side: str, count: int) -> None:
        """After some steps: whether the jaws have arrived, or something has stopped them."""
        way, jaws = self._closing[side], self._opening(side)
        passed = count * self.dt
        way["still"] = way["still"] + passed if abs(jaws - way["jaws"]) < passed * min(0.005, 0.2 * way["step"] / self.dt) else 0.0
        way["jaws"] = jaws
        way["stalled"] = way["still"] >= 0.2
        if way["stalled"] and way["squeezes"]:  # Take up the full grip that was asked for
            self._command[side][-1] = max(way["target"], jaws - way["ahead"])
        if way["stalled"] or abs(jaws - max(way["target"], 0.0)) <= 0.02 * self._grippers[side]["max_opening"]:
            del self._closing[side]

    def hold(self, seconds: float) -> None:
        """Let time pass with the last command."""
        steps = round(float(seconds) / self.dt)
        if steps > 0:
            self._run({side: np.repeat(self._command[side][None], steps, 0) for side in SIDES})

    def command_joint_state(self, side: str, state: dict[str, Any]) -> None:
        """Set the target of one arm (joints, then the gripper from 0 to 1). It acts as time passes."""
        target = np.asarray(state["pos"], dtype=np.float64).reshape(self._profile.arms[side].dof + 1).copy()
        target[-1] = np.clip(target[-1], 0.0, 1.0) * self._grippers[side]["max_opening"]
        self._command[side] = target

    def command_joint_pos(self, side: str, joint_pos: np.ndarray) -> None:
        self.command_joint_state(side, {"pos": joint_pos})

    def move_bimanual_joint_keypoints(
        self,
        timestamps: Any,
        left_joint_positions: Any,
        right_joint_positions: Any,
        left_gripper_positions: Any = None,
        right_gripper_positions: Any = None,
        *,
        playback_speed: float = 1.0,
        command_hz: float = 60.0,
        start_interp_s: float = 0.0,
    ) -> dict[str, Any]:
        """Follow joint waypoints with both arms, in the time given or slower.

        Without gripper positions the jaws keep their last command, so a hand
        that holds something keeps its grip.
        """
        del command_hz, start_interp_s  # The station has its own rate, and starts softly
        times = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if not times.size or not np.all(np.isfinite(times)) or np.any(np.diff(times) < -1e-9):
            return {"success": False, "reason": "timestamps must be finite and increasing"}
        columns, speeds, accelerations = [], [], []
        given = {"left": (left_joint_positions, left_gripper_positions), "right": (right_joint_positions, right_gripper_positions)}
        for side, (joints, jaws) in given.items():
            dof, held = self._profile.arms[side].dof, self._command[side]
            joints = np.asarray(joints, dtype=np.float64)
            if joints.ndim != 2 or len(joints) != len(times) or joints.shape[1] not in (dof, dof + 1):
                return {"success": False, "reason": f"{side}_joint_positions must have shape ({len(times)}, {dof})"}
            if jaws is None and joints.shape[1] > dof:
                jaws = joints[:, dof]
            joints = joints[:, :dof]
            if np.ptp(joints, axis=0).max() < 1e-6:
                # The plan lets this arm wait. It keeps its command, also if a tool in the
                # background has moved it since the plan was made.
                joints = np.repeat(held[None, :dof], len(times), 0)
            if jaws is None:
                jaws = np.full(len(times), held[-1])
            else:
                jaws = np.clip(np.asarray(jaws, dtype=np.float64).reshape(len(times)), 0.0, 1.0) * self._grippers[side]["max_opening"]
            columns.append(np.column_stack([joints, jaws]))
            speed, acceleration = self._limits[side]
            speeds.append(0.95 * speed)
            accelerations.append(0.7 * acceleration)
        times = (times - times[0]) / max(0.05, float(playback_speed))
        path = retime(times, np.hstack(columns), np.concatenate(speeds), np.concatenate(accelerations), self.dt)
        split = columns[0].shape[1]
        self._run({"left": path[:, :split], "right": path[:, split:]})
        self._settle(float(os.environ.get("ENPIRE_TRAJECTORY_SETTLE_S", "0.2")))
        self._moved()
        error = max(np.abs(np.asarray(self._part(side)["joints"]) - self._command[side][:-1]).max() for side in SIDES)
        return {
            "success": True,
            "reason": "ok",
            "waypoints": int(times.size),
            "duration_s": round(len(path) * self.dt, 4),
            "final_joint_error_rad": round(float(error), 5),
        }

    def move_joint_keypoints(self, side: str, timestamps: Any, joint_positions: Any, gripper_positions: Any = None) -> dict[str, Any]:
        """The same for one arm; the other keeps its command."""
        given = {other: (np.repeat(self._command[other][None, :-1], np.size(timestamps), 0), None) for other in SIDES}
        given[side] = (joint_positions, gripper_positions)
        return self.move_bimanual_joint_keypoints(
            timestamps, given["left"][0], given["right"][0], given["left"][1], given["right"][1]
        )

    def _settle(self, at_least: float, at_most: float = 1.0) -> None:
        """Wait until the joints are still."""
        self.hold(at_least)
        waited = at_least
        while waited < at_most and any(np.abs(self._part(side)["speeds"]).max() > _STILL_RAD_S for side in SIDES):
            self.hold(0.1)
            waited += 0.1

    def go_home(self, max_joint_vel: float = 1.0, *, open_grippers: bool = True) -> dict[str, Any]:
        """Both arms to their start pose, on a straight line between joint angles."""
        joints, jaws = {}, {}
        for side in SIDES:
            home = self._profile.arms[side].home_joint_pos
            joints[side] = np.stack([self._command[side][:-1], home])
            now = self._command[side][-1] / self._grippers[side]["max_opening"]
            jaws[side] = np.array([now, 1.0]) if open_grippers else None
        far = max(np.abs(np.diff(joints[side], axis=0)).max() for side in SIDES)
        duration = max(0.5, far / max(1e-3, float(max_joint_vel)))
        result = self.move_bimanual_joint_keypoints([0.0, duration], joints["left"], joints["right"], jaws["left"], jaws["right"])
        return {**result, "status": "done" if result["success"] else "failed"}

    def set_gripper(
        self,
        side: str,
        pos: float,
        timeout: float = 1.5,
        vel_limit: float | None = None,
        torque_limit: float | None = None,
    ) -> dict[str, Any]:
        """Move the jaws of one hand and wait until they arrive or are stopped by something.

        pos goes from 0 (closed) to 1 (open). An action below 0 squeezes harder
        where the robot can, so a force limit becomes a limit on how far the
        command may be ahead of the jaws. If the timeout is over first, the jaws go on
        to pos while other commands run, as on the published robot.
        """
        if side not in SIDES:
            return {"success": False, "reason": f"invalid side: {side}"}
        gripper = self._grippers[side]
        pos = float(np.clip(float(pos), 0.0, 1.0))
        target = pos * gripper["max_opening"]
        force = float(gripper["max_force"])
        if torque_limit is not None:
            force = min(force, abs(float(torque_limit)) / _JAW_M_PER_RAD)
        ahead = self._squeeze[side] * force / float(gripper["max_force"])
        speed = float(gripper["speed"])
        if vel_limit is not None:
            speed = min(speed, abs(float(vel_limit)) * _JAW_M_PER_RAD)
        if pos <= 0.01:
            target = -self._squeeze[side]
        with self._lock:
            jaws = self._opening(side)
            # Start from where the jaws are, also if they already hold something
            self._command[side][-1] = min(self._command[side][-1], jaws) if target < jaws else max(self._command[side][-1], jaws)
            way = {"target": target, "step": speed * self.dt, "ahead": ahead, "jaws": jaws, "still": 0.0, "stalled": False}
            way["squeezes"] = bool(target < jaws and self._squeeze[side])
            self._closing.pop(side, None)
            if abs(jaws - max(target, 0.0)) > 0.02 * gripper["max_opening"]:
                self._closing[side] = way
            until = self.time + max(self.dt, float(timeout)) - 1e-6
            while self._closing.get(side) is way and self.time < until:
                self.hold(_JAW_STEPS * self.dt)
            stalled = way["stalled"]
            if stalled and way["squeezes"]:
                self.hold(0.1)
        self._moved()
        jaws = self._opening(side)
        return {
            "success": True,
            "side": side,
            "gripper": pos,
            "final_gripper_pos": float(np.clip(jaws / gripper["max_opening"], 0.0, 1.0)),
            "settled": abs(jaws - max(target, 0.0)) < 0.1 * gripper["max_opening"],
            "stall_held": stalled,
            "vel_limit": vel_limit,
            "torque_limit": torque_limit,
        }

    # ------------------------------------------------------------------
    # Cameras
    # ------------------------------------------------------------------

    def _camera(self, camera: str) -> dict[str, Any]:
        if camera not in self._cameras:
            raise ValueError(f"Unknown camera {camera!r}. There are: {', '.join(sorted(self._cameras))}")
        with self._lock:
            if self._images is None or not self.clock_waits:
                if self.environment.done and self._images is None:
                    raise RuntimeError("The episode is over")
                if not self.environment.done:
                    self._images = self.environment.observe(images=True).get("cameras") or {}
            return self._images.get(self._cameras[camera], {})

    def render_rgb(self, camera: str) -> np.ndarray | None:
        return self._camera(camera).get("color")

    def render_depth(self, camera: str) -> np.ndarray | None:
        return self._camera(camera).get("depth")

    def get_camera_intrinsics(self, camera: str) -> list[float]:
        """Return [fx, fy, cx, cy]. The station counts pixels from the edge of the first one, the tools from its middle."""
        matrix = np.asarray(self._camera(camera).get("matrix", np.zeros((3, 3))), dtype=np.float64)
        return [float(matrix[0, 0]), float(matrix[1, 1]), float(matrix[0, 2]) - 0.5, float(matrix[1, 2]) - 0.5]

    def get_camera_extrinsics(self, camera: str) -> dict[str, Any]:
        """Return {position, rotation, needs_optical_flip}; +z is the direction of view."""
        seen = self._camera(camera)
        return {
            "position": np.asarray(seen.get("position", np.zeros(3)), dtype=np.float64).tolist(),
            "rotation": np.asarray(seen.get("rotation", np.eye(3)), dtype=np.float64).tolist(),
            "needs_optical_flip": False,
        }

    def segment(self, camera: str, words: str) -> list[dict[str, Any]]:
        """Exact masks, if policies may see the exact state."""
        with self._lock:
            return self.environment.segment(self._cameras[camera], words)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def set_recorder(self, recorder: Any | None) -> None:
        self._recorder = recorder

    def _frame_every(self) -> int:
        from enpire.env.forge.cap.agent.recorder import _RECORD_FPS

        return max(1, round(1.0 / _RECORD_FPS / self.dt))

    def _push_frames(self, frames: list[dict[str, Any]] | None) -> None:
        for cameras in frames or ():
            for alias in self._profile.camera_names:
                self._recorder.push_frame(alias, cameras[self._cameras[alias]]["color"])

    def close(self) -> None:
        self._tell_end()
        self.environment.close()
