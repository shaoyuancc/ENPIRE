# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one-line launches around Forge's original ``run_script.py``."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from enpire.env.forge.paths import FORGE_ROOT


@dataclass(frozen=True)
class TaskDefinition:
    name: str
    script: str
    description: str
    station_link: bool = False  # Runs on a station behind station_link, not on YAM hardware


_TASKS = {
    item.name: item
    for item in (
        TaskDefinition(
            "pickup",
            "cap/saved_scripts/skill_library/pick_object.py",
            "Pick the visible object described by a text prompt.",
        ),
    )
}


def repository_root() -> Path:
    """Return the canonical, self-contained Forge runtime root."""

    return FORGE_ROOT


def station_tasks() -> tuple[TaskDefinition, ...]:
    """The tasks of the station at ``STATION_SOCKET``, in its own words. None are listed here.

    A task runs the script in ``cap/saved_scripts/<its name>/``, or the template while
    there is none.
    """
    if not os.environ.get("STATION_SOCKET"):
        return ()
    try:
        from station_link import Station

        offered = Station().tasks()
    except (ImportError, OSError, RuntimeError) as exc:  # RuntimeError: StationError
        print(f"The station does not answer, so its tasks are not listed: {exc}", file=sys.stderr)
        return ()

    def script(name: str) -> str:
        own = f"cap/saved_scripts/{name}/main.py"
        return own if (FORGE_ROOT / own).is_file() else "cap/saved_scripts/station_task/main.py"

    return tuple(
        TaskDefinition(task["name"], script(task["name"]), task["words"], station_link=True) for task in offered
    )


def list_tasks() -> tuple[TaskDefinition, ...]:
    return (*(_TASKS[name] for name in sorted(_TASKS)), *station_tasks())


@dataclass(frozen=True)
class CapLaunch:
    task: TaskDefinition
    command: tuple[str, ...]
    env: dict[str, str]
    cwd: Path

    @property
    def display_command(self) -> str:
        station = self.env.get("ENPIRE_YAM_STATION")
        prompt = self.env.get("ENPIRE_PICK_PROMPT")
        prefix = []
        for name in ("STATION_TASK", "STATION_OUT", "STATION_SECONDS", "STATION_PLAY_OUT"):
            if "robot=station" in self.command and self.env.get(name):
                prefix.append(f"{name}={shlex.quote(self.env[name])}")
        if station:
            prefix.append(f"ENPIRE_YAM_STATION={shlex.quote(station)}")
        if prompt:
            prefix.append(f"ENPIRE_PICK_PROMPT={shlex.quote(prompt)}")
        return " ".join([*prefix, *(shlex.quote(part) for part in self.command)])

    def run(self) -> int:
        return subprocess.run(self.command, cwd=self.cwd, env=self.env, check=False).returncode


def build_cap_launch(
    task: str,
    *,
    station: str = "",
    prompt: str = "",
    output: Path | None = None,
    record: bool = True,
    debug_ui: bool = False,
    overrides: Sequence[str] = (),
    seed: int = 0,
    seconds: float | None = None,
    play_out: bool = False,
) -> CapLaunch:
    definition = _TASKS.get(task)
    if definition is None:
        known = {item.name: item for item in list_tasks()}
        if task not in known:
            raise ValueError(f"Unknown CaP task {task!r}; choose one of {', '.join(known)}")
        definition = known[task]
    root = repository_root()
    runner = root / "run_script.py"
    script = root / definition.script
    if not runner.is_file() or not script.is_file():
        raise FileNotFoundError(f"Incomplete source checkout: expected {runner} and {script}")
    if definition.station_link:
        return _station_launch(definition, runner, output, record, debug_ui, overrides, seed, seconds, play_out)
    if not station:
        raise ValueError("A YAM task needs --station")
    command = [
        sys.executable,
        str(runner),
        "robot=real_yam",
        f"script_file={definition.script}",
        "env.name=yam-real",
        "skill_library_path=cap/saved_scripts/skill_library",
        f"execution.record={'true' if record else 'false'}",
        f"debug_ui.enabled={'true' if debug_ui else 'false'}",
        "runtime.exit_on_error=true",
    ]
    if output is not None:
        command.append(f"script_output_dir={output.expanduser().resolve()}")
    command.extend(overrides)
    env = os.environ.copy()
    env["ENPIRE_YAM_STATION"] = station
    env["ENPIRE_STATION"] = station
    object_prompt = prompt.strip()
    if not object_prompt:
        raise ValueError("Pickup prompt must not be empty")
    if len(object_prompt) > 256 or any(ord(char) < 32 for char in object_prompt):
        raise ValueError("Pickup prompt must be a single printable line of at most 256 characters")
    env["ENPIRE_PICK_PROMPT"] = object_prompt
    return CapLaunch(definition, tuple(command), env, root)


def _station_launch(
    definition: TaskDefinition,
    runner: Path,
    output: Path | None,
    record: bool,
    debug_ui: bool,
    overrides: Sequence[str],
    seed: int,
    seconds: float | None,
    play_out: bool,
) -> CapLaunch:
    """One episode: our log goes to run_<seed>, the record of the station to seed_<seed> beside it."""
    if output is None:
        output = FORGE_ROOT / "logs" / f"{definition.name}_{datetime.now():%Y%m%dT%H%M%S}"
    output = output.expanduser().resolve()
    command = [
        sys.executable,
        str(runner),
        "robot=station",
        f"script_file={definition.script}",
        "env.name=station",
        f"env.seed={seed}",
        "skill_library_path=cap/saved_scripts/skill_library",
        f"execution.record={'true' if record else 'false'}",
        f"debug_ui.launch={'true' if debug_ui else 'false'}",
        "runtime.exit_on_error=true",
        f"script_output_dir={output / f'run_{seed:04d}'}",
        *overrides,
    ]
    env = os.environ.copy()
    if definition.name in _TASKS:  # A practice task plays in the scene of the station's own task
        env.pop("STATION_TASK", None)
    else:
        env["STATION_TASK"] = definition.name
    env["STATION_OUT"] = str(output / f"seed_{seed:04d}")
    if play_out:
        env["STATION_PLAY_OUT"] = "1"
    if seconds is not None:
        env["STATION_SECONDS"] = str(seconds)
    return CapLaunch(definition, tuple(command), env, FORGE_ROOT)


def build_play_launch(folder: Path, *, output: Path) -> CapLaunch:
    """One episode of a handed-in folder: its policy.py, a program, or else its main.py.

    STATION_TASK, STATION_SEED and STATION_OUT say which episode. A skill_library in
    the folder takes the place of the one in this checkout.
    """
    folder = folder.expanduser().resolve()
    env = os.environ.copy()
    if (folder / "policy.py").is_file():
        definition = TaskDefinition("play", str(folder / "policy.py"), "A handed-in program.", station_link=True)
        return CapLaunch(definition, (sys.executable, str(folder / "policy.py")), env, folder)
    if not (folder / "main.py").is_file():
        raise ValueError(f"{folder} has neither policy.py nor main.py")
    skills = folder / "skill_library"
    definition = TaskDefinition("play", str(folder / "main.py"), "A handed-in script.", station_link=True)
    env["ENPIRE_POLICY_DIR"] = str(folder)
    command = (
        sys.executable,
        str(FORGE_ROOT / "run_script.py"),
        "robot=station",
        f"script_file={definition.script}",
        "env.name=station",
        f"env.seed={int(env.get('STATION_SEED') or 0)}",
        f"skill_library_path={skills if skills.is_dir() else 'cap/saved_scripts/skill_library'}",
        "execution.record=false",
        "runtime.exit_on_error=true",
        f"script_output_dir={output.expanduser().resolve()}",
    )
    return CapLaunch(definition, command, env, FORGE_ROOT)
