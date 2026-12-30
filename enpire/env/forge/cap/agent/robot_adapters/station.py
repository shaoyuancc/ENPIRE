# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapter for a two-arm station that is reached over station_link."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from enpire.env.forge.cap.agent.robot_adapters.base import cfg_runtime_kwargs, cfg_select


class StationAdapter:
    """Start an episode and build the published namespace on it."""

    def __init__(self, config_group: str = "station") -> None:
        self.config_group = config_group

    def create_runtime(self, *, cfg: Any | None = None, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        kwargs = cfg_runtime_kwargs(cfg, **kwargs)
        if kwargs["runtime_role"] != "script":
            raise NotImplementedError(
                "run_agent.py is not connected to a station: every namespace is an episode. "
                "Edit a script and use `enpire cap run`."
            )
        # The table top is the origin of the frame. cap.config reads this when it is imported.
        os.environ["TABLE_SURFACE_Z_M"] = "0.0"
        os.environ["CAP_ROBOT_TYPE"] = "station"

        from enpire.env.forge.cap.agent.tool_handle import make_tool_runner_namespace
        from enpire.env.forge.cap.env.station.env import StationEnv
        from enpire.env.forge.robot.station.environment import StationEnvironment

        seed = int(kwargs["seed"] or 0)
        output = cfg_select(cfg, "script_output_dir", None)
        out = os.environ.get("STATION_OUT") or (output and str(Path(output).resolve() / f"seed_{seed:04d}"))
        script = cfg_select(cfg, "script_file", None)
        seconds = float(os.environ.get("STATION_SECONDS") or 0) or None  # None: as long as the task
        code = os.environ.get("ENPIRE_POLICY_DIR") or (script and _folder(script))
        # The station takes only paths in its work folder. A program or a record elsewhere is no reason not to play.
        for given in ({"out": out, "code": code}, {"out": out}, {}):
            try:
                env = StationEnv(StationEnvironment(seconds=seconds, **given), seed=seed)
                break
            except RuntimeError as exc:
                if not given or "not in the work folder" not in str(exc):
                    raise
                print(f"[station] {exc}. The episode runs without {'a copy of its program' if 'code' in given else 'its record here'}.")
        if env.environment.shows_state and env.environment.has_cameras:
            _use_exact_masks(env)

        from enpire.env.forge.cap.env.station.skills import make_namespace

        namespace = make_namespace(env, vlm_backend=kwargs["vlm_backend"], cfg=cfg)
        namespace.update(make_tool_runner_namespace())
        return env, namespace

    def run_script_overrides(self, cfg: Any | None = None) -> list[str]:
        return [f"robot={self.config_group}"]

    def child_env(self, cfg: Any | None = None, **_: Any) -> dict[str, str]:
        return {"CAP_ROBOT_TYPE": "station", "TABLE_SURFACE_Z_M": "0.0"}


def _folder(script: str) -> str | None:
    """The folder of a script, of which the station keeps a copy with its record."""
    from enpire.env.forge.paths import FORGE_ROOT

    path = Path(script) if Path(script).is_absolute() else FORGE_ROOT / script
    return str(path.resolve().parent) if path.is_file() else None


def _use_exact_masks(env: Any) -> None:
    """Point every tool that asks SAM3 to the exact masks of the station."""
    import importlib

    from enpire.env.forge.cap.env.station.exact_masks import ExactMasks

    port = ExactMasks(env).port
    os.environ["SAM3_SERVER_HOST"], os.environ["SAM3_SERVER_PORT"] = "127.0.0.1", str(port)
    config = importlib.import_module("enpire.env.forge.cap.config")
    config.SAM3_SERVER_HOST, config.SAM3_SERVER_PORT = "127.0.0.1", port
    detection = importlib.import_module("enpire.env.forge.cap.agent.tools.detection")
    detection.SAM3_URL = f"http://127.0.0.1:{port}"
