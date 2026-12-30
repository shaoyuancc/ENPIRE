# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from enpire.policy.autoresearch import build_control_request, send_control_request
from enpire.policy.cap.commands import read_seeds
from enpire.policy.cap.launcher import list_tasks

from .launcher import build_pld_launch, build_score_launch, pld_tasks


def _launch(args: argparse.Namespace) -> int:
    launch = build_pld_launch(
        args.rl_command,
        args.task,
        device=args.device,
        overrides=args.override,
    )
    print(launch.display_command)
    return 0 if args.dry_run else launch.run()


def _score(args: argparse.Namespace) -> int:
    launch = build_score_launch(
        args.data_dir,
        window=args.window,
        output_dir=args.output_dir,
        plot=args.plot,
    )
    print(launch.display_command)
    return 0 if args.dry_run else launch.run()


def _collect(args: argparse.Namespace) -> int:
    """Play episodes of a station task whose script calls learn_skill, and tell the learner where they go."""
    from enpire.policy.cap.launcher import build_cap_launch

    data = args.data_dir.expanduser().resolve()
    launches = [
        build_cap_launch(args.task, output=args.output or data.parent / "logs", seed=seed, part=args.part, overrides=args.override)
        for seed in args.seeds
    ]
    if args.dry_run:
        print("\n".join(launch.display_command for launch in launches))
        return 0
    from enpire.policy.rl.learner import OnlineBufferHandshakeServer

    data.mkdir(parents=True, exist_ok=True)
    server = OnlineBufferHandshakeServer(args.handshake, data)
    failed = 0
    try:
        for launch in launches:
            launch.env["LEARN_SKILL_OUTPUT_DIR"] = str(data)
            print(launch.display_command, flush=True)
            failed += launch.run() != 0
    finally:
        server.stop()
    return int(failed > 0)


def _control(args: argparse.Namespace) -> int:
    base_url = args.url or os.environ.get("FORGE_CONTROL_URL", "http://127.0.0.1:8203")
    request = build_control_request(args.action, base_url)
    print(f"{request.method} {request.url}")
    if args.dry_run:
        return 0
    if request.method == "POST" and not args.confirm_control:
        raise SystemExit("Refusing to mutate the robot/RL loop without --confirm-control")
    print(json.dumps(send_control_request(request, timeout_s=args.timeout), indent=2))
    return 0


def add_rl_parser(commands: argparse._SubParsersAction) -> None:
    rl = commands.add_parser("rl", help="Launch the isolated real-world PLD runtime")
    roles = rl.add_subparsers(dest="rl_command", required=True)
    for role in ("actor", "learner"):
        parser = roles.add_parser(role, help=f"Launch the PLD {role}")
        parser.add_argument("--task", choices=pld_tasks(), required=True)
        parser.add_argument("--device", type=int, default=None)
        parser.add_argument("--override", action="append", default=[])
        parser.add_argument("--dry-run", action="store_true")
        parser.set_defaults(handler=_launch)

    collect = roles.add_parser("collect", help="Play episodes on a station for the learner")
    collect.add_argument("task", choices=tuple(task.name for task in list_tasks() if task.station_link))
    collect.add_argument("--data-dir", type=Path, required=True, help="Where learn_skill writes its episodes")
    collect.add_argument("--seeds", type=read_seeds, default=[0], help="51 or 51-60")
    collect.add_argument("--part", help="Another task that the station offers")
    collect.add_argument("--output", type=Path, help="Logs of the episodes. Default: logs beside the data")
    collect.add_argument("--handshake", default="tcp://127.0.0.1:1986")
    collect.add_argument("--override", action="append", default=[])
    collect.add_argument("--dry-run", action="store_true")
    collect.set_defaults(handler=_collect)

    score = roles.add_parser("score", help="Compute source-faithful rolling success metrics")
    score.add_argument("--data-dir", type=Path, required=True)
    score.add_argument("--window", type=int, default=50)
    score.add_argument("--output-dir", type=Path)
    score.add_argument("--plot", action="store_true")
    score.add_argument("--dry-run", action="store_true")
    score.set_defaults(handler=_score)

    control = roles.add_parser("control", help="Inspect or control the robot-side RL loop")
    control.add_argument(
        "action", choices=("health", "help", "home", "pause", "restart", "resume")
    )
    control.add_argument("--url", default=None)
    control.add_argument("--timeout", type=float, default=3.0)
    control.add_argument("--confirm-control", action="store_true")
    control.add_argument("--dry-run", action="store_true")
    control.set_defaults(handler=_control)
