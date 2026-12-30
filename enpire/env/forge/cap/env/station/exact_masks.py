# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact masks in the place of the SAM3 service.

Used only if the experiment shows policies the exact state of the scene. It
answers the calls of ``serve_sam3.py`` on a local port, so all tools that ask
SAM3 work as they are. The image that a tool sends says which camera is meant;
the mask is that of the scene now, so an image from before the last motion, or a
picture of something else, is refused.
"""

from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np


def _encode(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return base64.b64encode(buffer.getvalue()).decode()


def _decode(text: str) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(text)), allow_pickle=False)


class ExactMasks:
    """The service. ``env`` is the StationEnv whose cameras and masks it uses."""

    def __init__(self, env: Any) -> None:
        self._env = env
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def _reply(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._reply(200, {"status": "ok", "model": "exact masks of the station"})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    self._reply(200, service.answer(self.path, body))
                except LookupError as exc:
                    self._reply(404, {"detail": str(exc)})
                except Exception as exc:  # noqa: BLE001 - the tool shows the reason
                    self._reply(422, {"detail": str(exc)})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        threading.Thread(target=self._server.serve_forever, daemon=True, name="exact-masks").start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _camera_of(self, image: np.ndarray) -> tuple[str, tuple[int, int]]:
        """The camera that sees this image now, and where it lies in the whole one if it is a crop."""
        rows, columns = image.shape[:2]
        for camera in self._env._profile.camera_names:
            seen = self._env.render_rgb(camera)
            if seen is None or rows > seen.shape[0] or columns > seen.shape[1]:
                continue
            fits = np.all(seen[: seen.shape[0] - rows + 1, : seen.shape[1] - columns + 1] == image[0, 0], axis=-1)
            for y, x in np.argwhere(fits):
                if np.array_equal(seen[y : y + rows, x : x + columns], image[..., :3]):
                    return camera, (int(y), int(x))
        raise ValueError("exact masks exist only for what a camera of the station sees now, in its full resolution")

    def _find(self, image: np.ndarray, text: str) -> list[dict[str, Any]]:
        camera, (y, x) = self._camera_of(image)
        found = []
        for thing in self._env.segment(camera, text):
            mask = np.asarray(thing["mask"])[y : y + image.shape[0], x : x + image.shape[1]]
            if mask.any():
                rows, columns = np.nonzero(mask)
                box = [int(columns.min()), int(rows.min()), int(np.ptp(columns)) + 1, int(np.ptp(rows)) + 1]
                found.append({"mask_b64": _encode(mask.astype(np.uint8)), "bbox_xywh": box, "score": 1.0, "mask_area": int(mask.sum())})
        return found

    def answer(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        many = lambda image, texts: [  # noqa: E731
            {"text": text, "detections": found, "count": len(found)} for text in texts for found in [self._find(image, text)]
        ]
        if path in ("/segment", "/segment_all"):
            image = _decode(body["image_b64"])
            found, size = self._find(image, body["text"]), {"height": image.shape[0], "width": image.shape[1]}
        if path == "/segment":
            if not found:
                raise LookupError(f"No object found for {body['text']!r}")
            return {**found[0], **size, "masks": found if body.get("return_all") else None}
        if path == "/segment_all":
            return {"detections": found, "count": len(found), **size}
        if path == "/segment_multi":
            return {"results": many(_decode(body["image_b64"]), body["texts"])}
        if path == "/segment_multi_image":
            return {"items": [{"text_results": many(_decode(item["image_b64"]), item["texts"])} for item in body["items"]]}
        raise ValueError(f"no such call: {path}")
