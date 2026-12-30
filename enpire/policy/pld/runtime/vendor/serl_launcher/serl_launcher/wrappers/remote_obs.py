# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observations of ``RemoteDeploymentEnv`` in the form of the replay buffer.

The published launcher imports this wrapper from ``yam_env``, a package that is not
public. This one is written from what the public code says about it: all proprio
values in one ``state``, and every image resized as ``convert_gearraw`` does.
"""

import cv2
import gymnasium as gym
import numpy as np


class SERLObsWrapper(gym.ObservationWrapper):
    def __init__(self, env, proprio_keys, image_keys, image_size=(256, 256)):
        super().__init__(env)
        self.proprio_keys, self.image_keys = list(proprio_keys), list(image_keys)
        self.image_size = tuple(image_size)  # height, width
        size = sum(int(np.prod(env.observation_space[key].shape)) for key in self.proprio_keys)
        image = gym.spaces.Box(0, 255, (*self.image_size, 3), np.uint8)
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(-np.inf, np.inf, (size,), np.float32),
                **{key: image for key in self.image_keys},
            }
        )

    def _resize(self, image):
        image = np.asarray(image, dtype=np.uint8)
        height, width = self.image_size
        return image if image.shape[:2] == self.image_size else cv2.resize(image, (width, height))

    def observation(self, obs):
        state = [np.asarray(obs[key], dtype=np.float32).reshape(-1) for key in self.proprio_keys]
        return {
            "state": np.concatenate(state),
            **{key: self._resize(obs[key]) for key in self.image_keys},
        }
