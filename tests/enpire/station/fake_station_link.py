# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A station without physics in the place of ``station_link``.

``TWO_ARMS`` has two arms with 6 joints and jaws, ``MOBILE`` a base, a lift, one
arm and a hand with coupled fingers. Joints follow their command within their
speed. The first three joints of an arm are the position of the hand from the
base of the arm and the next three its rotation, so no robot model is needed. A
box of 0.03 m between the jaws of the right hand stops them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

DT, SIZE = 0.02, (64, 48)
SPEED, ACCELERATION, HOME = 2.0, 10.0, (0.1, 0.2, 0.3, np.pi, 0.0, 0.0)
HELD = {"right_jaws": 0.03}


def joints(names: list[str], unit: str, low: float | None, high: float | None, speed: float, home: Any) -> list[dict[str, Any]]:
    return [
        {"name": name, "unit": unit, "low": low, "high": high, "speed": speed, "acceleration": ACCELERATION, "home": value}
        for name, value in zip(names, home, strict=True)
    ]


def arm(name: str, on: str | None = None) -> dict[str, Any]:
    return {"kind": "arm", "on": on, "joints": joints([f"{name}_joint{i}" for i in range(6)], "rad", -4.0, 4.0, SPEED, HOME)}


def jaws(on: str) -> dict[str, Any]:
    opening = joints([f"{on}_opening"], "m", 0.0, 0.08, 0.2, [0.05])
    return {"kind": "jaws", "on": on, "joints": opening, "max_opening": 0.08, "max_force": 40.0, "fingertip": 0.03}


TWO_ARMS = {"left": arm("left"), "left_jaws": jaws("left"), "right": arm("right"), "right_jaws": jaws("right")}
MOBILE = {
    "base": {"kind": "base", "on": None, "joints": joints(["base_x", "base_y", "base_turn"], "m", None, None, 1.0, [0, 0, 0])},
    "lift": {"kind": "lift", "on": "base", "joints": joints(["lift"], "m", 0.0, 1.0, 0.2, [0.4])},
    "arm": arm("arm", "lift"),
    "hand": {"kind": "hand", "on": "arm", "joints": joints([f"finger{i}" for i in range(5)], "rad", 0.0, 1.5, 3.0, [0.2] * 5)},
}


class StationError(RuntimeError):
    pass


class Station:
    observe_groups = ["color", "depth"]
    clock = "paused"
    parts: dict[str, Any] = TWO_ARMS
    episodes: list[Episode] = []

    def __init__(self, path: str | None = None) -> None:
        self.path = path

    def tasks(self) -> list[dict[str, Any]]:
        return [{"name": name, "words": f"The words of {name}."} for name in ("first_task", "second_task")]

    def start(self, task: Any = None, seed: int = 0, out: Any = None, seconds: Any = None, vary: bool = False, code: Any = None) -> Episode:
        for path in (code, out):
            if path and "outside" in str(path):
                raise StationError(f"{path} is not in the work folder")
        episode = Episode(task or "whole", seed, float(seconds or 20.0), out, code, list(self.observe_groups), self.clock, self.parts)
        self.episodes.append(episode)
        return episode


class Episode:
    def __init__(self, task: str, seed: int, seconds: float, out: Any, code: Any, groups: list[str], clock: str, parts: dict[str, Any]) -> None:
        self.seed, self.out, self.code, self.done, self.error = seed, out, code, False, None
        self.sent: list[np.ndarray] = []
        self.time = 0.0
        self.at = {name: np.array([joint["home"] for joint in part["joints"]], dtype=np.float64) for name, part in parts.items()}
        self.moving = {name: np.zeros_like(at) for name, at in self.at.items()}
        self.bases = {name: np.eye(4) for name in parts}  # A test may move them
        action = []
        for name, part in parts.items():
            for joint in part["joints"]:
                item = {"part": name, "name": joint["name"], "unit": joint["unit"], "mode": "position", "low": joint["low"], "high": joint["high"], "start": joint["home"]}
                if part["kind"] == "base":
                    item.update(unit="m/s", mode="velocity", low=-1.0, high=1.0, start=0.0)
                if part["kind"] == "jaws":
                    item["low"] = -0.02
                action.append(item)
        if "hand" in parts:  # One command moves all fingers
            action = [item for item in action if item["part"] != "hand"]
            action.append({"part": "hand", "name": "close", "unit": "rad", "mode": "position", "low": 0.0, "high": 1.5, "start": 0.2})
        arms = [name for name, part in parts.items() if part["kind"] == "arm"]
        self.about = {
            "robot": "fake",
            "task": task,
            "words": "Do nothing.",
            "seconds": seconds,
            "control_dt": DT,
            "clock": clock,
            "observe": groups,
            "access": "robot",
            "action": action,
            "parts": parts,
            "cameras": {
                name: {"size": list(SIZE), "matrix": [[50, 0, 32], [0, 50, 24], [0, 0, 1]], "on": on}
                for name, on in (("head", None), *((f"{name}_hand_camera", name) for name in arms))
            },
        }

    def frame(self, name: str) -> np.ndarray:
        """Pose of a part: that of its base, and for what an arm carries that of the hand."""
        part, pose = self.about["parts"][name], self.bases[name]
        if part["kind"] in ("jaws", "hand"):
            pose, reach = self.bases[part["on"]], np.eye(4)
            q = self.at[part["on"]]
            reach[:3, :3], reach[:3, 3] = Rotation.from_euler("xyz", q[3:6]).as_matrix(), q[:3]
            pose = pose @ reach
        return pose

    def _look(self, images: bool) -> dict[str, Any]:
        obs: dict[str, Any] = {"time": np.array(self.time), "parts": {}}
        for name, at in self.at.items():
            pose = self.frame(name)
            obs["parts"][name] = {
                "joints": at.copy(),
                "speeds": self.moving[name].copy(),
                "position": pose[:3, 3].copy(),
                "rotation": pose[:3, :3].copy(),
            }
        if images and "color" in self.about["observe"]:
            obs["cameras"] = {name: self._picture(i) for i, name in enumerate(self.about["cameras"])}
        if "state" in self.about["observe"]:
            obs["state"] = {"cup_position": np.zeros((2, 3))}
        return obs

    def _picture(self, number: int) -> dict[str, Any]:
        color = np.random.default_rng([number, round(self.time / DT)]).integers(0, 255, (*SIZE[::-1], 3), dtype=np.uint8)
        return {
            "time": np.array(self.time),
            "color": color,
            "depth": np.full(SIZE[::-1], 0.5, dtype=np.float32),
            "matrix": np.array(self.about["cameras"]["head"]["matrix"], dtype=np.float64),
            "position": np.array([0.0, 0.0, 1.0]),
            "rotation": np.diag([1.0, -1.0, -1.0]),
        }

    def _step(self, action: np.ndarray) -> None:
        assert not self.done, "a step after the end"
        assert action.shape == (len(self.about["action"]),) and np.all(np.isfinite(action))
        self.sent.append(action.copy())
        before = {name: at.copy() for name, at in self.at.items()}
        for item, command in zip(self.about["action"], action, strict=True):
            at = self.at[item["part"]]
            for i, joint in enumerate(self.about["parts"][item["part"]]["joints"]):
                if item["name"] in (joint["name"], "close"):
                    change = command * DT if item["mode"] == "velocity" else command - at[i]
                    at[i] += np.clip(change, -joint["speed"] * DT, joint["speed"] * DT)
                    if self.about["parts"][item["part"]]["kind"] == "jaws":
                        at[i] = max(HELD.get(item["part"], 0.0), at[i])
        self.moving = {name: (at - before[name]) / DT for name, at in self.at.items()}
        self.time = round(self.time + DT, 9)
        self.done = self.time >= self.about["seconds"] - 1e-9

    def observe(self, images: bool = True) -> dict[str, Any]:
        return self._look(images)

    def step(self, action: Any, images: bool = True) -> tuple[dict[str, Any], bool]:
        self._step(np.asarray(action))
        return self._look(images), self.done

    def run(self, actions: Any, every: int | None = None, images: bool = False) -> tuple[dict[str, Any], bool]:
        frames = []
        for i, action in enumerate(np.asarray(actions), 1):
            if self.done:
                break
            self._step(action)
            if every and i % every == 0:
                frames.append(self._look(True)["cameras"])
        return {**self._look(images), **({"frames": frames} if every else {})}, self.done

    def segment(self, camera: str, words: Any) -> list[dict[str, Any]]:
        if "state" not in self.about["observe"]:
            raise StationError("exact masks are part of the exact state")
        if words not in ("cup", ["cup"]):
            return []
        mask = np.zeros(SIZE[::-1], dtype=bool)
        mask[10:20, 30:36] = True
        return [{"name": "cup0", "words": ["cup"], "mask": mask, "box": [30, 10, 36, 20]}]

    def finish(self, error: str | None = None, play_out: bool = False) -> dict[str, Any]:
        self.done, self.error = True, error
        return {"task": self.about["task"], "seed": self.seed, "success": 0.5, "counts": {"cups": 1}, "seconds": self.time, "error": error}
