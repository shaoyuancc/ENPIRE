# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``time`` for scripts on a station whose scene waits while they compute.

A script that sleeps wants the world to go on, and one that measures time means
the time of the robot. So for code of a script and its skills ``time.sleep``
holds the last command, and the clocks show the time of the episode. The tools,
the recorder and all libraries keep the real clock.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_CLOCKS = ("time", "monotonic", "perf_counter")


@contextmanager
def station_clock(env: Any, *folders: Path) -> Iterator[None]:
    """Use the time of the station for callers whose code lies in one of the folders."""
    if not env.clock_waits:
        yield
        return
    inside = tuple(f"{Path(folder).resolve()}/" for folder in folders)
    real = {name: getattr(time, name) for name in (*_CLOCKS, "sleep")}
    begin = {name: real[name]() for name in _CLOCKS}
    started = env.time

    def asks_station() -> bool:
        return sys._getframe(2).f_code.co_filename.startswith(inside)

    def clock(name: str):
        def read() -> float:
            return begin[name] + env.time - started if asks_station() else real[name]()

        return read

    def sleep(seconds: float) -> None:
        if asks_station():
            env.hold(max(float(seconds), env.dt))
        else:
            real["sleep"](seconds)

    try:
        for name in _CLOCKS:
            setattr(time, name, clock(name))
        time.sleep = sleep
        yield
    finally:
        for name, function in real.items():
            setattr(time, name, function)
