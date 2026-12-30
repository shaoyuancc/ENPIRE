# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The station adapter against fake stations: two arms with 6 joints, and a mobile robot."""

from __future__ import annotations

import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from enpire.env.forge.robot.station.environment import StationEnvironment

from . import fake_station_link as fake

pytest.importorskip("cv2")


@pytest.fixture
def link(monkeypatch):
    from enpire.env.forge.cap.agent.tools import grasp_2d, grasp_3d_bb, grasp_anygrasp, segmentation

    monkeypatch.setitem(sys.modules, "station_link", fake)
    monkeypatch.setattr(fake.Station, "episodes", [])
    monkeypatch.setattr(fake.Station, "observe_groups", ["color", "depth"])
    monkeypatch.setattr(fake.Station, "parts", fake.TWO_ARMS)
    # The station sets these to its robot. Other tests expect the published values
    for module, name in (
        (grasp_2d, "_TWO_D_GRASP_PLANNER_Z_M"),
        (grasp_2d, "_TWO_D_GRASP_WIDTH_M"),
        (grasp_anygrasp, "ANYGRASP_MIN_PLANNER_Z_M"),
        (grasp_anygrasp, "GRIPPER_DEFAULT_WIDTH_M"),
        (grasp_anygrasp, "ANYGRASP_MAX_DEPTH_M"),
        (grasp_2d, "_ANYGRASP_Z_RANGE"),
        (grasp_3d_bb, "_ANYGRASP_Z_RANGE"),
        (segmentation, "_CAMERA_NAMES"),
    ):
        monkeypatch.setattr(module, name, getattr(module, name))
    return fake.Station


@pytest.fixture
def env(link):
    from enpire.env.forge.cap.env.station.env import StationEnv

    return StationEnv(StationEnvironment(), seed=3)


def test_environment_contract(link) -> None:
    from enpire.env.forge.interface import Environment

    environment = StationEnvironment("grasp", seconds=0.1)
    observation = environment.reset(seed=7)
    assert isinstance(environment, Environment)
    assert observation["cameras"]["head"]["color"].shape == (48, 64, 3)
    step = environment.step(environment.home())
    assert not step.truncated
    step = environment.run(np.repeat(environment.home()[None], 4, 0))
    assert step.truncated and environment.done
    result = environment.verify()
    assert (result.success, result.score, result.metrics["counts.cups"]) == (False, 0.5, 1)
    assert link.episodes[0].seed == 7
    environment.close()


def test_environment_carries_any_list_of_parts(link, monkeypatch) -> None:
    monkeypatch.setattr(link, "parts", fake.MOBILE)
    environment = StationEnvironment()
    observation = environment.reset(seed=1)
    assert list(observation["parts"]) == ["base", "lift", "arm", "hand"]
    assert len(observation["parts"]["hand"]["joints"]) == 5
    row = environment.home()
    np.testing.assert_allclose(row, [0, 0, 0, 0.4, *fake.HOME, 0.2])
    row[0], row[3], row[-1] = 0.5, 0.42, 1.0  # Drive, lift and close the hand
    after = environment.run(np.repeat(row[None], 25, 0)).observation["parts"]
    assert after["base"]["joints"][0] == pytest.approx(0.25)
    assert after["lift"]["joints"][0] == pytest.approx(0.42)
    np.testing.assert_allclose(after["hand"]["joints"], 1.0)
    np.testing.assert_allclose(after["arm"]["joints"], fake.HOME)
    assert environment.carrier("hand") == "arm" and environment.carrier("lift") is None
    assert environment.verify().score == 0.5


def test_grasp_tools_see_what_a_far_camera_sees(env) -> None:
    from enpire.env.forge.cap.agent.tools import grasp_2d, grasp_3d_bb, grasp_anygrasp
    from enpire.env.forge.cap.env.station.skills import set_constants

    set_constants(env)
    ranges = grasp_2d._ANYGRASP_Z_RANGE, grasp_3d_bb._ANYGRASP_Z_RANGE
    assert min(far for _, far in ranges) >= 3 and grasp_anygrasp.ANYGRASP_MAX_DEPTH_M >= 3


def test_script_functions_say_what_they_need(link, monkeypatch) -> None:
    from enpire.env.forge.cap.env.station.env import StationEnv

    monkeypatch.setattr(link, "parts", fake.MOBILE)
    with pytest.raises(ValueError, match="arms called left and right"):
        StationEnv(StationEnvironment())


def test_other_parts_keep_still_and_are_named(link, monkeypatch) -> None:
    from enpire.env.forge.cap.env.station.env import StationEnv

    parts = {"base": fake.MOBILE["base"], "lift": fake.MOBILE["lift"], **fake.TWO_ARMS}
    monkeypatch.setattr(link, "parts", parts)
    env = StationEnv(StationEnvironment())
    assert {"base": "base", "lift": "lift"}.items() <= env.describe()["still_parts"].items()
    env.move_joint_keypoints("left", [0.0, 0.5], np.stack([fake.HOME, np.array(fake.HOME) + 0.2]))
    env.set_gripper("right", 1.0)
    sent = np.array(link.episodes[0].sent)
    np.testing.assert_allclose(sent[:, :4], np.tile([0, 0, 0, 0.4], (len(sent), 1)))
    np.testing.assert_allclose(env.get_observations("left")["joint_pos"], np.array(fake.HOME) + 0.2, atol=1e-3)
    # The base of an arm is what is measured now
    link.episodes[0].bases["left"][:3, 3] = [1.0, 2.0, 0.0]
    env.hold(0.02)
    np.testing.assert_allclose(env.arm_bases()["left"][:3, 3], [1.0, 2.0, 0.0])


def test_motion_respects_limits_and_keeps_the_other_arm(env, link) -> None:
    goal = np.array(fake.HOME) + [0.5, -0.4, 0.2, 0.0, 0.3, 0.0]
    before = env.get_observations("right")["joint_pos"]
    result = env.move_joint_keypoints("left", [0.0, 0.05], np.stack([fake.HOME, goal]))
    assert result["success"] and result["final_joint_error_rad"] < 1e-3
    np.testing.assert_allclose(env.get_observations("left")["ee_pos"], goal[:3], atol=1e-3)
    np.testing.assert_allclose(env.get_observations("right")["joint_pos"], before)
    sent = np.array(link.episodes[0].sent)[:, :6]
    speed = np.diff(np.vstack([fake.HOME, sent]), axis=0) / fake.DT
    assert np.abs(speed).max() <= fake.SPEED
    assert np.abs(np.diff(speed, axis=0)).max() / fake.DT <= fake.ACCELERATION * 1.05
    assert env.go_home()["status"] == "done"


def test_an_old_plan_does_not_move_the_waiting_arm_back(env, link) -> None:
    before = {side: env.get_observations(side)["joint_pos"] for side in ("left", "right")}
    there = before["right"] + 0.3
    env.move_joint_keypoints("right", [0.0, 1.0], np.stack([before["right"], there]))
    path = np.stack([before["left"], before["left"] + 0.2])
    env.move_bimanual_joint_keypoints([0.0, 1.0], path, np.repeat(before["right"][None], 2, 0))
    np.testing.assert_allclose(env.get_observations("right")["joint_pos"], there, atol=1e-6)


def test_gripper_closes_on_an_object_and_keeps_its_grip(env, link) -> None:
    free, held = env.set_gripper("left", 0.0), env.set_gripper("right", 0.0)
    assert free["settled"] and not free["stall_held"] and free["final_gripper_pos"] < 0.05
    assert held["stall_held"] and held["final_gripper_pos"] == pytest.approx(0.03 / 0.08, abs=0.01)
    env.hold(0.1)
    assert link.episodes[0].sent[-1][-1] < 0.03
    assert env.set_gripper("right", 1.0)["settled"]


def test_slow_jaws_go_on_after_the_timeout(env) -> None:
    result = env.set_gripper("left", 0.0, timeout=0.2, vel_limit=2.0)
    assert not result["settled"] and result["final_gripper_pos"] > 0.4
    goal = np.array(fake.HOME) + 0.2
    env.move_joint_keypoints("right", [0.0, 1.0], np.stack([fake.HOME, goal]))  # Also while an arm moves
    env.hold(2.0)
    assert env.get_observations("left")["gripper_pos"][0] < 0.03
    env.set_gripper("left", 1.0, timeout=0.1, vel_limit=2.0)
    env.go_home(open_grippers=False)
    env.set_gripper("left", 0.5)  # A new command takes the place of the old one
    env.hold(1.0)
    assert env.get_observations("left")["gripper_pos"][0] == pytest.approx(0.5, abs=0.03)


def test_heights_of_grasps_can_still_be_set(env, monkeypatch) -> None:
    from enpire.env.forge.cap.agent.tools import grasp_2d, grasp_anygrasp
    from enpire.env.forge.cap.env.station.skills import set_constants

    set_constants(env)
    lowest = grasp_2d._TWO_D_GRASP_PLANNER_Z_M
    monkeypatch.setattr(grasp_2d, "_TWO_D_GRASP_Z_OFFSET_M", 0.05)
    monkeypatch.setenv("ANYGRASP_MIN_PLANNER_Z_M", "0.2")
    set_constants(env)
    assert grasp_2d._TWO_D_GRASP_PLANNER_Z_M == pytest.approx(lowest + 0.05) and grasp_anygrasp.ANYGRASP_MIN_PLANNER_Z_M == 0.2


def _play(env, folder, tmp_path, **scripts: str) -> str | None:
    """Run reset.py, main.py and verify.py as run_script.py does. Returns the error."""
    from enpire.env.forge.cap.agent.script_backends import StationBackend

    for name in ("reset", "main", "verify"):
        (folder / f"{name}.py").write_text(scripts.get(name, ""))
    backend, error = StationBackend(env, None), None
    backend._log_dir = tmp_path
    try:
        with backend.exec_context({}, folder / "main.py"):
            exec(compile((folder / "main.py").read_text(), str(folder / "main.py"), "exec"), {"env": env})
    except Exception as exc:
        error = str(exc)
    backend.post_exec(error, {})
    return error


VERDICT = "import json, sys, time\ntime.sleep(1)\nprint(json.dumps(verify_episode(success=True)))\nsys.exit(1)"


def test_reset_and_verify_use_the_clock_of_the_station_and_may_exit(env, tmp_path) -> None:
    assert _play(env, tmp_path, tmp_path, reset="import sys, time\ntime.sleep(2)\nsys.exit(0)", verify=VERDICT) is None
    assert env.outcome["success"] and env.time == pytest.approx(3.0)


@pytest.mark.parametrize("reset", ["raise ValueError('no')", "import sys\nsys.exit(3)"])
def test_a_failed_reset_is_never_a_success(env, tmp_path, reset) -> None:
    assert _play(env, tmp_path, tmp_path, reset=reset, verify=VERDICT)
    assert env.outcome["success"] is False and env.outcome["score"] == 0.0


def test_a_script_may_go_on_until_the_time_is_over(env, tmp_path) -> None:
    assert _play(env, tmp_path, tmp_path, main="import time\nwhile True:\n    time.sleep(0.5)", verify="") is None
    assert env.outcome is not None  # Also without a call of verify_episode


def test_the_verdict_on_the_task_of_the_station_is_its_own(link) -> None:
    from enpire.env.forge.cap.env.station.env import StationEnv

    env = StationEnv(StationEnvironment("first_task"), seed=3)
    assert env.verify(success=True)["success"] is False


def test_cameras_have_the_names_of_the_tools(env) -> None:
    assert env._profile.camera_names == ("top", "left", "right")
    np.testing.assert_array_equal(env.render_rgb("top"), env.render_rgb("head"))
    assert env.get_camera_intrinsics("left") == [50.0, 50.0, 31.5, 23.5]
    with pytest.raises(ValueError, match="Unknown camera"):
        env.render_rgb("wrist")


def test_clock_is_that_of_the_station_only_for_the_script(env, tmp_path) -> None:
    from enpire.env.forge.cap.env.station.clock import station_clock

    script = tmp_path / "main.py"
    script.write_text("import time\nstart = time.time()\ntime.sleep(3.0)\ntook = time.time() - start\n")
    namespace: dict = {}
    begin = time.monotonic()
    with station_clock(env, tmp_path):
        exec(compile(script.read_text(), str(script), "exec"), namespace)
        time.sleep(0.001)
    assert namespace["took"] == pytest.approx(3.0, abs=0.03)
    assert env.time == pytest.approx(3.0, abs=0.03)
    assert time.monotonic() - begin < 2.0


def _ask(port: int, path: str, body: dict) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode())
    with urllib.request.urlopen(request, timeout=10) as answer:
        return json.loads(answer.read())


def test_exact_masks_speak_the_protocol_of_sam3(link, monkeypatch) -> None:
    from enpire.env.forge.cap.env.station.env import StationEnv
    from enpire.env.forge.cap.env.station.exact_masks import ExactMasks

    monkeypatch.setattr(link, "observe_groups", ["color", "depth", "state"])
    env = StationEnv(StationEnvironment(), seed=3)
    masks = ExactMasks(env)
    buffer = io.BytesIO()
    np.save(buffer, env.render_rgb("top")[5:40, 20:60])
    image = base64.b64encode(buffer.getvalue()).decode()
    try:
        found = _ask(masks.port, "/segment", {"image_b64": image, "text": "cup"})
        assert found["bbox_xywh"] == [10, 5, 6, 10]
        with pytest.raises(urllib.error.HTTPError) as nothing:
            _ask(masks.port, "/segment", {"image_b64": image, "text": "horse"})
        assert nothing.value.code == 404
        env.hold(0.1)  # The picture is old now
        with pytest.raises(urllib.error.HTTPError) as old:
            _ask(masks.port, "/segment", {"image_b64": image, "text": "cup"})
        assert old.value.code == 422
    finally:
        masks.close()


def test_exact_masks_are_refused_without_state(env) -> None:
    with pytest.raises(RuntimeError, match="exact state"):
        env.segment("top", "cup")


@pytest.mark.parametrize("out, code, kept", [
    ("work/a", "work/p", ("work/a", "work/p")),
    ("work/a", "outside/p", ("work/a", None)),
    ("outside/a", "work/p", (None, None)),
])
def test_paths_outside_the_work_folder_do_not_stop_an_episode(link, monkeypatch, out, code, kept) -> None:
    from omegaconf import OmegaConf

    from enpire.env.forge.cap.agent.robot_adapters.station import StationAdapter

    monkeypatch.setenv("STATION_OUT", out)
    monkeypatch.setenv("ENPIRE_POLICY_DIR", code)
    monkeypatch.setenv("TABLE_SURFACE_Z_M", "0.0")
    monkeypatch.setenv("CAP_ROBOT_TYPE", "station")
    StationAdapter().create_runtime(cfg=OmegaConf.create({}), runtime_role="script", seed=1)
    assert (link.episodes[-1].out, link.episodes[-1].code) == kept


def test_tasks_come_from_the_station_and_run_their_own_script_if_there_is_one(link, monkeypatch, tmp_path) -> None:
    from enpire.policy.cap import launcher

    monkeypatch.delenv("STATION_SOCKET", raising=False)
    assert launcher.station_tasks() == ()  # Without a station, only the published tasks
    monkeypatch.setenv("STATION_SOCKET", str(tmp_path / "socket"))
    monkeypatch.setattr(launcher, "FORGE_ROOT", tmp_path)
    own = tmp_path / "cap/saved_scripts/second_task/main.py"
    for file in (own, tmp_path / "cap/saved_scripts/station_task/main.py", tmp_path / "run_script.py"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    first, second = launcher.station_tasks()
    assert (first.name, first.script) == ("first_task", "cap/saved_scripts/station_task/main.py")
    assert (second.name, second.script) == ("second_task", "cap/saved_scripts/second_task/main.py")
    assert second.description == "The words of second_task."
    monkeypatch.setattr(link, "tasks", lambda self: (_ for _ in ()).throw(fake.StationError("busy")))
    assert launcher.station_tasks() == ()  # The other commands work without an answer too


def test_a_station_task_runs_with_its_seed_and_length(link, monkeypatch, tmp_path) -> None:
    from enpire.policy.cap import launcher

    monkeypatch.setenv("STATION_SOCKET", str(tmp_path / "socket"))
    launch = launcher.build_cap_launch("first_task", seed=4, seconds=20)
    assert (launch.env["STATION_TASK"], launch.env["STATION_SECONDS"]) == ("first_task", "20")


def test_a_practice_task_has_its_own_verdict_in_the_scene_of_the_station(link, monkeypatch, tmp_path) -> None:
    from enpire.env.forge.cap.env.station.env import StationEnv
    from enpire.policy.cap import launcher

    script = tmp_path / "cap/saved_scripts/insert/main.py"
    script.parent.mkdir(parents=True)
    script.touch()
    (tmp_path / "run_script.py").touch()
    monkeypatch.setattr(launcher, "FORGE_ROOT", tmp_path)
    task = launcher.TaskDefinition("insert", "cap/saved_scripts/insert/main.py", "Insert one bolt.", station_link=True)
    monkeypatch.setitem(launcher._TASKS, "insert", task)
    monkeypatch.setenv("STATION_TASK", "from_outside")
    launch = launcher.build_cap_launch("insert", seed=2, play_out=True)
    assert "STATION_TASK" not in launch.env and launch.env["STATION_PLAY_OUT"] == "1"

    monkeypatch.delenv("STATION_TASK")
    env, heard = StationEnv(StationEnvironment(), seed=3), []
    env.at_end.append(heard.append)
    outcome = env.verify(success=True, height=0.2)
    assert outcome["success"] and outcome["score"] == 1.0 and outcome["height"] == 0.2
    assert outcome["station"]["success"] is False and heard == [outcome]  # Also the reward of learn_skill
    assert env.task_info()["method"] == "verify.py"


def test_the_summary_counts_over_all_episodes_together(tmp_path, capsys) -> None:
    from enpire.policy.cap.commands import _summary

    for seed, successes, tries, throughput in ((1, 9, 10, 4.0), (2, 0, 30, 0.0)):
        folder = tmp_path / f"run_{seed:04d}"
        folder.mkdir()
        details = {"successes": successes, "tries": tries, "throughput": throughput, "damaged": 1}
        (folder / "result.json").write_text(json.dumps({"score": successes / tries, "details": details}))
    _summary(tmp_path, [1, 2, 3])
    *_, everything, missing = capsys.readouterr().out.splitlines()
    assert everything.startswith("all 2 of 3 episodes: success 22.5%, 2.00 per minute, 1.00 damaged")
    assert missing.startswith("no result for seed 3")
    _summary(tmp_path, [1, 2], since=time.time() + 1)  # Results of an earlier command
    assert capsys.readouterr().out.startswith("no result for seed 1, 2")
