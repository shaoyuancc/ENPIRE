# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

from enpire.env.forge.paths import FORGE_ROOT

from .launcher import build_cap_launch, build_play_launch, list_tasks


def _list(_: argparse.Namespace) -> int:
    for task in list_tasks():
        print(f"{task.name:<22} {task.description}")
        print(f"  {task.script}")
    return 0


def read_seeds(text: str) -> list[int]:
    """Read 51, 51-60 or 51,53,60-62."""
    parts = [part.split("-") for part in text.split(",")]
    return [seed for part in parts for seed in range(int(part[0]), int(part[-1]) + 1)]


def _run(args: argparse.Namespace) -> int:
    on_link = next(task.station_link for task in list_tasks() if task.name == args.task)
    if not on_link and not (args.station and args.prompt):
        raise SystemExit("A YAM task needs --station and --prompt")
    output, failed, since = args.output, 0, time.time()
    if on_link and output is None:
        output = FORGE_ROOT / "logs" / f"{args.task}_{datetime.now():%Y%m%dT%H%M%S}"
    for seed in args.seeds if on_link else [0]:
        launch = build_cap_launch(
            args.task,
            station=args.station or "",
            prompt=args.prompt or "",
            output=output,
            record=not args.no_record,
            debug_ui=args.debug_ui,
            overrides=args.override,
            seed=seed,
            seconds=args.seconds,
            play_out=args.play_out,
        )
        print(launch.display_command, flush=True)
        if args.dry_run:
            continue
        if not args.confirm_motion:
            raise SystemExit("Refusing to move hardware without --confirm-motion")
        failed += launch.run() != 0
    if on_link and not args.dry_run:
        _summary(output, args.seeds, since)
    return int(failed > 0)


def _summary(output: Path, seeds: list[int], since: float = 0.0) -> None:
    """What the station counts: success, over what all episodes handled together, throughput and damage.

    A result from before ``since`` is that of an earlier command with the same output folder.
    """
    rows, early = {}, 0
    for seed in seeds:
        file = output / f"run_{seed:04d}" / "result.json"
        if file.is_file() and file.stat().st_mtime >= since:
            result = json.loads(file.read_text())
            counted = result.get("details") or {}
            tries = counted.get("tries", 1)
            early += str(counted.get("station", counted).get("ended", "")).startswith("ended by the program")
            rows[seed] = (
                counted.get("successes", float(result["score"]) * tries),
                tries,
                counted.get("throughput"),
                counted.get("damaged"),
            )

    def line(name: str, group: list[tuple]) -> str:
        words = f"{name}: success {sum(row[0] for row in group) / max(1, sum(row[1] for row in group)):.1%}"
        for unit, index in (("per minute", 2), ("damaged", 3)):
            values = [row[index] for row in group if row[index] is not None]
            words += f", {sum(values) / len(values):.2f} {unit}" if values else ""
        return words

    if rows:
        print("\n".join(line(f"seed {seed}", [row]) for seed, row in rows.items()))
        print(line(f"all {len(rows)} of {len(seeds)} episodes", list(rows.values())) + f" ({output})")
    if missing := [str(seed) for seed in seeds if seed not in rows]:
        print(f"no result for seed {', '.join(missing)}: see the errors above")
    if early:
        print(f"{early} ended before the time was over, so what they left undone is not counted. --play-out counts it.")


def _play(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as folder:
        launch = build_play_launch(args.folder, output=args.output or Path(folder))
        print(launch.display_command, flush=True)
        return 0 if args.dry_run else launch.run()


def add_cap_parser(commands: argparse._SubParsersAction) -> None:
    cap = commands.add_parser("cap", help="Run source-faithful code-as-policy tasks")
    sub = cap.add_subparsers(dest="cap_command", required=True)
    listing = sub.add_parser("list", help="List migrated task scripts")
    listing.set_defaults(handler=_list)
    run = sub.add_parser("run", help="Run a task on a real YAM station or behind station_link")
    run.add_argument("task", choices=tuple(task.name for task in list_tasks()))
    run.add_argument("--station", help="YAM tasks: the station profile")
    run.add_argument("--prompt", help='YAM tasks: visible object description, for example "blue cube".')
    run.add_argument("--seed", "--seeds", dest="seeds", type=read_seeds, default=[0], help="Station tasks: 51 or 51-60")
    run.add_argument("--seconds", type=float, help="Station tasks: a shorter episode than the task has, for a test")
    run.add_argument(
        "--play-out",
        action="store_true",
        help="Station tasks: if the script ends early, let the scene go on to the end of its time, as the final scoring does",
    )
    run.add_argument("--output", type=Path)
    run.add_argument("--no-record", action="store_true")
    run.add_argument("--debug-ui", action="store_true")
    run.add_argument("--override", action="append", default=[])
    run.add_argument("--confirm-motion", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(handler=_run)
    play = sub.add_parser("play", help="Play the episode of STATION_TASK and STATION_SEED with a handed-in folder")
    play.add_argument("folder", type=Path, help="Has policy.py, a program, or main.py and perhaps skill_library/")
    play.add_argument("--output", type=Path, help="Where to keep the log")
    play.add_argument("--dry-run", action="store_true")
    play.set_defaults(handler=_play)
