# A station behind station_link

The station, simulated or real, is a process of its own. `station_link` is its
client, one file that the operator puts on `PYTHONPATH`; `STATION_SOCKET` says
where it answers. Which robot it has, its joints, limits and cameras come from the
station at run time (`about`). For planning, `STATION_ROBOT_DIR/services` has the
model of the robot (`robot.urdf`, `robot.json`, `curobo.yml`, `scene.yml`).

## Run a task

```bash
uv run enpire cap list
uv run enpire services start --services curobo          # port 8611, once, if nothing answers there
uv run enpire cap run <task> --seeds 1-3 --output runs/try1 --confirm-motion
```

If the operator installed the environment, set `UV_NO_SYNC=1` or call
`.venv/bin/enpire`: `uv run` would otherwise try to complete the installation.

| Where | What |
|---|---|
| `run_0001/` | `debug_events.jsonl`, `result.json`, `exec.log`, `images/`, `vis/`, one video for each camera, `profiling.json` |
| `seed_0001/` | the record of the station itself, if it gives one |

The tasks come from the station: `enpire cap list` shows their names and words, and
nothing about them is stored here. A task runs the script in
`cap/saved_scripts/<name>/`. While there is none, it runs the template in
`cap/saved_scripts/station_task/`, which does nothing (see [`NEW_TASK.md`](NEW_TASK.md)):
copy that folder to the name of the task and write the policy in its `main.py`.
There is no need to register it. `reset.py` starts the episode of a seed and
`verify.py` ends it; the station decides about success, and there is no verdict
before the end. The three run in one process, because an episode lives as long as
its connection.

When a script ends before the time is over, the episode ends at once. In the final
scoring the scene goes on to the end of its time while the robot stands still, so
what is left undone counts. `--play-out` does the same here: use it to compare
policies that may end early. `--seconds 20` gives a shorter episode from the start.
After the last seed, `cap run` prints success, throughput and damage over all
episodes, and how many ended early.

From Python, `enpire.env.forge.robot.station.environment.StationEnvironment` is an
`Environment`: `reset(seed=)`, `observe()`, `step(action)`, `verify()`, `close()`.
Its actions and observations hold every part that the robot has.

## Practice tasks: your own reset, verdict and reward

The reset and the verdict of the station's own task are fixed. To work on one part of
it, or to train a policy for that part, make a practice task with your own:

1. Write `cap/saved_scripts/<name>/` with `main.py`, `reset.py` and `verify.py`.
2. Register it in `_TASKS` in `enpire/policy/cap/launcher.py`, as
   [`NEW_TASK.md`](NEW_TASK.md) says, with `station_link=True`.

It plays in the same scenes as the station's task, and `cap run` and `rl collect`
take its name.

```python
# reset.py: the scene of the seed, and then the robot brings it to where the practice begins
import json
print(json.dumps(reset_episode()))
go_home()

# verify.py: your verdict, from cameras and robot state. The episode ends here
import json
hand = get_robot_state().arms["right"]
lifted = bool(hand.ee_pos[2] > 0.35 and 0.05 < hand.gripper_pos < 0.95)  # High, with something between the jaws
print(json.dumps(verify_episode(success=lifted, score=float(lifted))))
```

- A start that the robot cannot reach by itself is not possible: as on a real robot,
  nothing but the robot changes the scene.
- `result.json` has your verdict, and that of the station under `details.station`.
- Check that your verdict is a failure when `main.py` does nothing.
- If `reset.py` raises an error or ends with another exit code than 0, `main.py` and
  `verify.py` do not run, and the episode is a failure.
- Your verdict is also the reward of `learn_skill`. For a reward within an episode,
  give `learn_skill` a `reward` function (see below). Then one episode can hold many
  tries: let the script bring things back between them.
- Only the station's own task counts for the score.

## Script functions

All of [`SKILL_LIBRARY.md`](SKILL_LIBRARY.md), and the published skills, examples and task scripts in
`cap/saved_scripts/`, with these differences:

- The world frame is that of the station: z up, table top at 0. Images, poses and
  `get_camera_extrinsics` are in it.
- Joint numbers, arm lengths, positions and heights in the skills, their constants and
  the examples are those of the published robot, whose table top is at 0.75 m.
  Ask `get_robot_state` and `get_task_info`, and pass your own values: for example
  `go_birdeye` and `lift_grasped_object` take `left_home_xyz` and `right_home_xyz`.
- `top` is the first fixed camera, `left` and `right` those on the arms. The
  station's own camera names work too.
- The functions need two arms called `left` and `right` with parallel jaws, as
  the published ones. If the robot has other parts, no function moves them; they
  keep their last command, and `get_task_info` names them as `still_parts`.
- If the scene waits while a program computes (`clock: paused`), `time.sleep`
  lets it go on, and `time.time` in a script is the time of the station.
- Moves in the background run one after the other. For two arms at the same time
  use `freespace_move(side="both", ...)`.
- `set_gripper` reports `stall_held` if something between the jaws stopped them.
- `segment_object` and `segment_all_objects` ask SAM3 on port 6767. If the station
  shows the exact state to policies, they get exact masks instead.
- `sample_grasp_pose_anygrasp` asks the AnyGrasp server on port 8122. It proposes only
  grasps along the view of the camera, up to 37 degrees off, because the server runs with
  its published default `--top-down-grasp`. From a tilted camera these are not vertical.

| Not available | Why |
|---|---|
| `detect_object`, `detect_objects_oneshot`, `list_detections`, `end_detection` | need BundleSDF and its weights, which are not in the public code |
| `vlm_query` | needs a key for the model |
| `cap/run_agent.py` | not connected to a station |

## Learned policies

`learn_skill(name, params)` hands one stretch of an episode to the PLD actor. The
script brings the arm there and goes on afterwards.

```python
learn_skill("insert", {"control_mode": "right", "max_steps": 200})                  # the actor steers
learn_skill("insert", {"control_mode": "right", "demo": lambda obs: [0, 0, -0.0005]})   # a demonstration
```

`obs` has `{side}_ee_pos`, `{side}_ee_rot6d`, `{side}_gripper_pos` and
`{top,left,right}_camera_image` (256 x 256). All parameters are in the docstring of
`learn_skill`.

The actor gives 3 numbers, 25 to 30 times a second: how far the hand moves along x, y
and z of the station until the next action, by default at most 0.3, 0.3 and 0.6 mm. The hand
keeps its orientation and the jaws keep their opening. These are the action and the
limits of the published insertion tasks. So let the script do the rest, such as
reaching, turning and gripping.

The reward is given at the last step: 1 if the verdict at the end of the episode is a
success, else 0. For the station's own task that needs every part of it to succeed,
so train on a practice task, or give a `reward` function of the observation; the
skill ends when that returns 1.

```bash
export RL_DATA_PATH=/path/outside/the/repo        # with pretrained/resnet10_params.pkl, or RESNET10_CKPT_PATH
uv run enpire rl collect <task> --data-dir $RL_DATA_PATH/demos --seeds 1-20    # main.py with a demo
uv run enpire rl learner --task station_right     # each in its own terminal; also station_left
uv run enpire rl actor --task station_right
uv run enpire rl collect <task> --data-dir $RL_DATA_PATH/online --seeds 101-200   # main.py without the demo
uv run enpire rl score --data-dir $RL_DATA_PATH/online --window 50
```

- The learner waits for `rl collect` to say where the episodes are (port 1986),
  and the actor waits for the first weights. `rl collect` ends the exchange when
  its episodes are played; the learner goes on with what it has.
- To train in two places at once, give each its own ports. The defaults are 1986, 1987,
  1988 and 8965. With the default, `learn_skill` asks whichever actor holds 8965:

  | Program | Own ports, for example |
  |---|---|
  | `rl collect` | `--handshake tcp://127.0.0.1:2986` |
  | `rl learner`, `rl actor` | `PLD_FORGE_HANDSHAKE_PORT=2986` in the environment, and `--override agentlace_port_number=2987 --override agentlace_broadcast_port=2988` |
  | `rl actor` | also `--override env.remote_port=9965` |
  | `learn_skill` | `"rl_port": 9965` in its params |
- `rl actor` and `rl learner` use the learner's code of the checkout that you call them in.
- Actor, learner and planner share one graphics card. The shares are in
  `enpire/policy/pld/runtime/configs/experiment/station_delta_eef.yaml`; change
  anything there with `--override`.
- `rl collect` does the work of the robot-side program (`rl control`), which
  drives the published hardware. To pause, stop `rl collect`.

## Hand in a policy

```bash
STATION_TASK=<task> STATION_SEED=7 uv run enpire cap play <folder>
```

plays one episode with a folder that has `policy.py`, a program that uses
`station_link` or this package itself, or `main.py` with the functions above and
perhaps its own `skill_library/`. Nothing outside the folder but this checkout is
there then.

A learned policy needs its actor there too. Put the checkpoint and the ResNet
weights in the folder, the script in `script/main.py`, and let `policy.py` start
both. The folder may be read-only, so data goes elsewhere:

```python
import os, subprocess, sys, tempfile
from pathlib import Path

here, enpire = Path(__file__).parent, str(Path(sys.executable).with_name("enpire"))
data = tempfile.mkdtemp()
os.mkdir(f"{data}/demos")
env = {**os.environ, "RL_DATA_PATH": data, "LEARN_SKILL_OUTPUT_DIR": data,
       "RESNET10_CKPT_PATH": str(here / "resnet10_params.pkl")}
actor = subprocess.Popen(
    [enpire, "rl", "actor", "--task", "station_right",
     "--override", "train.actor_eval_only=true",
     "--override", "train.connect_to_learner=false",
     "--override", f"train.resume_checkpoint_path={here}/checkpoint_5000"],
    env=env, start_new_session=True)
try:
    sys.exit(subprocess.run([enpire, "cap", "play", str(here / "script")], env=env).returncode)
finally:
    os.killpg(actor.pid, 15)
```
