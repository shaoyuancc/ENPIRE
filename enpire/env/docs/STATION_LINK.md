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

When a script ends, the scene goes on to the end of its time with a robot that
stands still, so what is left undone counts. For a short test, add `--seconds 20`.
After the last seed, `cap run` prints success, throughput and damage over all episodes.

From Python, `enpire.env.forge.robot.station.environment.StationEnvironment` is an
`Environment`: `reset(seed=)`, `observe()`, `step(action)`, `verify()`, `close()`.
Its actions and observations hold every part that the robot has.

## Script functions

All of [`SKILL_LIBRARY.md`](SKILL_LIBRARY.md), and the published skills, examples and task scripts in
`cap/saved_scripts/`, with these differences:

- The world frame is that of the station: z up, table top at 0. Images, poses and
  `get_camera_extrinsics` are in it. Joint numbers and arm lengths in the examples
  are those of the published robot; ask `get_robot_state` and `get_task_info`.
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

| Not available | Why |
|---|---|
| `sample_grasp_pose_anygrasp` | needs a licensed server; use `sample_grasp_pose_2d` or `sample_grasp_pose_3d_bb` |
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
`{top,left,right}_camera_image` (256 x 256). An action moves the hand by a step in
the frame of the station. All parameters are in the docstring of `learn_skill`.
The reward is 1 at the last step if the station says at the end that the episode
was a success, or what a `reward` function of the observation says.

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
