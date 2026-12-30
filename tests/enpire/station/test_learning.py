# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""learn_skill against the fake station: motion, records for the learner, and the actor's protocol."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from enpire.env.forge.robot.station.environment import StationEnvironment

from . import fake_station_link as fake

pytest.importorskip("cv2")
pytest.importorskip("gymnasium")


class FakeKinematics:
    """The first three joints of the fake arm are the position of its hand, the next its rotation."""

    def stand(self, bases) -> None:
        self.bases = bases

    def hand_pose(self, side, q) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = Rotation.from_euler("xyz", q[3:6]).as_matrix(), q[:3]
        return self.bases[side] @ pose

    def differential_ik(self, side, q, position, rotation, **_):
        local = np.linalg.inv(self.bases[side]) @ np.append(position, 1.0)
        return np.concatenate([local[:3], q[3:]]), 0.0, 0.0


@pytest.fixture
def env(monkeypatch):
    from enpire.env.forge.cap.env.station import learning
    from enpire.env.forge.cap.env.station.env import StationEnv

    monkeypatch.setitem(sys.modules, "station_link", fake)
    monkeypatch.setattr(fake.Station, "episodes", [])
    monkeypatch.setattr(fake.Station, "parts", fake.TWO_ARMS)
    monkeypatch.setattr(learning, "StationKinematics", FakeKinematics)
    return StationEnv(StationEnvironment(), seed=3)


def _episodes(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_dir())


def test_a_demonstration_is_recorded_with_the_verdict_of_the_station(env, tmp_path) -> None:
    from enpire.env.forge.cap.env.station.learning import learn_skill

    before = {side: env.get_observations(side) for side in ("left", "right")}
    result = learn_skill(env, "down", {
        "control_mode": "right", "max_steps": 20, "output_dir": str(tmp_path), "demo": lambda obs: [0.01, 0.0, -0.0005],
    })
    assert result["steps_executed"] == 20 and _episodes(tmp_path) == []  # Its reward is not known yet
    moved = env.get_observations("right")["ee_pos"] - before["right"]["ee_pos"]
    np.testing.assert_allclose(moved, [20 * 0.0003, 0, -20 * 0.0005], atol=1e-6)  # x was too fast
    np.testing.assert_allclose(env.get_observations("left")["ee_pos"], before["left"]["ee_pos"])
    env.verify()
    (episode,) = _episodes(tmp_path)
    assert np.load(episode / "state-eef-rot6d.npy").shape == np.load(episode / "action-delta-eef-rot6d.npy").shape == (20, 20)
    assert set(np.load(episode / "action-source.npy")) == {"human"}
    labels = np.load(episode / "reward.npz")
    assert labels["rewards"].sum() == 0 and labels["dones"].tolist() == [False] * 19 + [True]
    assert (episode / "right_camera-images-rgb.mp4").is_file()


def test_a_reward_function_ends_the_skill(env, tmp_path) -> None:
    from enpire.env.forge.cap.env.station.learning import learn_skill

    start = env.get_observations("left")["ee_pos"][2]
    result = learn_skill(env, "down", {
        "control_mode": "left", "output_dir": str(tmp_path), "demo": lambda obs: [0, 0, -0.0005],
        "reward": lambda obs: float(obs["left_ee_pos"][2] < start - 0.0049),
    })
    assert result["info"]["reached"] and result["steps_executed"] == 10
    assert np.load(_episodes(tmp_path)[0] / "reward.npz")["rewards"].tolist() == [0.0] * 9 + [1.0]


def test_an_episode_without_a_verdict_is_not_kept(env, tmp_path) -> None:
    from enpire.env.forge.cap.env.station.learning import learn_skill

    learn_skill(env, "down", {"max_steps": 5, "output_dir": str(tmp_path), "demo": lambda obs: np.zeros(6)})
    env.close()
    assert _episodes(tmp_path) == []


def test_the_actor_steers_with_its_published_protocol(env, tmp_path) -> None:
    zmq, msgpack = pytest.importorskip("zmq"), pytest.importorskip("msgpack")
    from enpire.env.forge.cap.env.station.learning import learn_skill
    from enpire.env.forge.experimental.rl_interface import _msgpack_default, _msgpack_object_hook

    socket, seen = zmq.Context.instance().socket(zmq.REP), []
    port = socket.bind_to_random_port("tcp://127.0.0.1")

    def actor() -> None:
        for _ in range(4):
            request = msgpack.unpackb(socket.recv(), object_hook=_msgpack_object_hook, raw=False)
            seen.append(request)
            action = {}
            for side in ("left", "right"):
                action[f"{side}_ee_pos"] = np.tile([0.0, 0.0002 * (side == "right"), 0.0], (20, 1))
                action[f"{side}_ee_rot6d"] = np.tile([1.0, 0, 0, 0, 1, 0], (20, 1))
                action[f"{side}_gripper_pos"] = np.zeros((20, 1))
            answer = {} if request.get("__reset__") else {"action": action}
            socket.send(msgpack.packb(answer, default=_msgpack_default))

    thread = threading.Thread(target=actor, daemon=True)
    thread.start()
    before = env.get_observations("right")["ee_pos"][1]
    learn_skill(env, "side", {"control_mode": "right", "max_steps": 3, "rl_port": port, "rl_host": "127.0.0.1", "output_dir": str(tmp_path)})
    thread.join(5)
    socket.close(0)
    assert seen[0] == {"__reset__": True} and seen[1]["states"]["state_eef_rot6d"].shape == (20,)
    assert env.get_observations("right")["ee_pos"][1] - before == pytest.approx(0.0006, abs=1e-6)
    env.verify()
    assert set(np.load(_episodes(tmp_path)[0] / "action-source.npy")) == {"rl"}
