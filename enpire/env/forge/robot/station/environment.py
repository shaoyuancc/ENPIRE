# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``Environment`` of a station behind ``station_link``.

The station, simulated or real, is another process. ``station_link`` is its
client: one file that the operator puts on ``PYTHONPATH``. It is imported when
the first episode starts, so importing this module needs no station.

``about`` says which robot the station has. A robot is a list of parts, such as
arms, jaws, a base or a lift: ``about["parts"]``. ``about["action"]`` names every
number of an action in order, for all parts, and one step lasts
``about["control_dt"]`` seconds. This class passes all of them through; which
kinds of parts the script functions can move is a matter of ``cap/env/station``.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from enpire.env.forge.interface import StepResult, VerificationResult


def _scalars(value: Any, prefix: str = "") -> dict[str, Any]:
    """The plain values of a nested result, with dotted names."""
    out: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, dict):
            out.update(_scalars(item, f"{prefix}{key}."))
        elif item is None or isinstance(item, (bool, int, float, str)):
            out[f"{prefix}{key}"] = item
    return out


class StationEnvironment:
    """One connection for each episode: reset starts it and verify ends it.

    Nothing of the true state passes through here unless the experiment shows it
    to policies as part of the observation. The station decides about success.
    """

    def __init__(
        self,
        task: str | None = None,
        *,
        out: str | None = None,
        seconds: float | None = None,
        images: bool = True,
        code: str | None = None,
        socket: str | None = None,
    ) -> None:
        self.task = task or os.environ.get("STATION_TASK") or None
        self.out, self.seconds, self.images, self.code = out, seconds, images, code
        self._socket = socket
        self.episode: Any | None = None
        self.last: dict[str, Any] = {}
        self.error: str | None = None  # Why the policy gave up, for the record of the station
        self._result: dict[str, Any] | None = None

    @property
    def about(self) -> dict[str, Any]:
        return self._running().about

    @property
    def done(self) -> bool:
        return self.episode is None or bool(self.episode.done)

    @property
    def has_cameras(self) -> bool:
        return "color" in (self.about.get("observe") or ())

    @property
    def shows_state(self) -> bool:
        return "state" in (self.about.get("observe") or ())

    def _running(self) -> Any:
        if self.episode is None:
            raise RuntimeError("No episode is running; call reset() first")
        return self.episode

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        """Start an episode. The same seed gives the same start."""
        try:
            from station_link import Station
        except ImportError as exc:
            raise RuntimeError(
                "station_link is not on PYTHONPATH. The operator of the station provides it."
            ) from exc
        self.close()
        self._result = self.error = None
        self.episode = Station(self._socket).start(
            self.task, seed=int(seed or 0), out=self.out, seconds=self.seconds, code=self.code
        )
        return self.observe()

    def observe(self, images: bool | None = None) -> dict[str, Any]:
        images = self.has_cameras and (self.images if images is None else images)
        self.last = self._running().observe(images=images)
        return self.last

    def step(self, action: Any) -> StepResult:
        """One control step. Success is only known after verify()."""
        action = np.asarray(action, dtype=np.float64).reshape(len(self.about["action"]))
        self.last, done = self._running().step(action, images=self.images and self.has_cameras)
        return StepResult(self.last, truncated=bool(done))

    def home(self) -> np.ndarray:
        """The action that keeps every part as it is at the start of an episode."""
        return np.array([item["start"] for item in self.about["action"]], dtype=np.float64)

    def carrier(self, part: str | None) -> str | None:
        """The arm that carries a part or is that part, or None."""
        parts = self.about["parts"]
        while part is not None and parts[part]["kind"] != "arm":
            part = parts[part].get("on")
        return part

    def run(self, actions: Any, every: int | None = None) -> StepResult:
        """One control step per row. With every=k the observation has camera frames."""
        actions = np.asarray(actions, dtype=np.float64).reshape(-1, len(self.about["action"]))
        self.last, done = self._running().run(actions, every=every if self.has_cameras else None)
        return StepResult(self.last, truncated=bool(done))

    def segment(self, camera: str, words: Any) -> list[dict[str, Any]]:
        """Exact masks. The station refuses unless policies may see the exact state."""
        return self._running().segment(camera, words)

    def verify(self) -> VerificationResult:
        """End the episode. The station says whether the task succeeded.

        With time left, the episode ends at once. With STATION_PLAY_OUT=1 the scene goes
        on to the end of its time, as in the final scoring, while the robot stands still.
        """
        if self._result is None:
            play_out = os.environ.get("STATION_PLAY_OUT", "0") != "0"
            self._result = dict(self._running().finish(error=self.error, play_out=play_out) or {})
        result = self._result
        score = float(result.get("success") or 0.0)  # For a task with many objects, the share that went well
        return VerificationResult(
            success=score >= 1.0,
            score=score,
            reason=result.get("error") or None,
            metrics=_scalars(result),
        )

    def close(self) -> None:
        episode, self.episode = self.episode, None
        if episode is not None and self._result is None:
            try:
                episode.finish()
            except Exception:  # noqa: BLE001 - the station records a lost connection itself
                pass
