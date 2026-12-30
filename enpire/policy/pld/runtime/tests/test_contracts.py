# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import pytest
from omegaconf import OmegaConf

from enpire_pld import disk_buffer_ingestor as ingestor
from enpire_pld import sr_rolling_window, train


def test_policy_action_dimension_and_wire_expansion() -> None:
    cfg = OmegaConf.create(
        {
            "env": {"control_mode": "left", "action_repr": "delta_eef_rot6d"},
            "task": {"action_repr": "delta_eef_pos", "policy_action_dim": 3},
        }
    )

    assert train._configured_policy_action_dim(cfg) == 3
    expanded = train._expand_policy_action_to_env_action([0.1, -0.2, 0.3], cfg)

    np.testing.assert_allclose(expanded[:3], [0.1, -0.2, 0.3])
    np.testing.assert_allclose(expanded[3:9], [1, 0, 0, 0, 1, 0])
    np.testing.assert_allclose(expanded[9], 0.0)


def test_actor_action_transform_keeps_policy_and_wire_units_separate() -> None:
    cfg = OmegaConf.create({"action_transform": {"gamma": 0.5}})
    scale = lambda action: np.asarray(action) * np.array([1.0, 2.0, 3.0])

    policy, executed, sent = train._actor_action_transform([2.0, -0.5, 0.25], cfg, 3, scale)

    np.testing.assert_allclose(policy, [1.0, -0.5, 0.25])
    np.testing.assert_allclose(executed, [0.5, -0.25, 0.125])
    np.testing.assert_allclose(sent, [0.5, -0.5, 0.375])


def test_disk_ingestor_routes_source_labels_without_filesystem_mutation() -> None:
    assert ingestor._normalise_source("rl") == "rl"
    assert ingestor._normalise_source(b"manual") == "human"
    assert ingestor._normalise_source(np.asarray("policy")) == "policy"
    assert ingestor._normalise_source("unexpected") == "unknown"


def test_actor_and_learner_hydra_configs_compose() -> None:
    config_dir = Path(train.__file__).resolve().parents[2] / "configs"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        actor = hydra.compose(
            config_name="config",
            overrides=[
                "system=gear-yam-24",
                "task=remote_yam_left_gpu_pos3",
                "+experiment=gpu_insertion_delta_eef",
                "train.actor=true",
            ],
        )
    assert actor.train.actor is True
    assert actor.env.control_mode == "left"
    assert actor.task.action_repr == "delta_eef_pos"

    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        learner = hydra.compose(
            config_name="config",
            overrides=[
                "system=gear-yam-24",
                "task=remote_yam_right_pos3",
                "+experiment=pin_insertion_delta_eef",
                "train.learner=true",
            ],
        )
    assert learner.train.learner is True
    assert learner.env.control_mode == "right"


def test_rolling_score_preserves_pure_rl_filter(tmp_path) -> None:
    for index, (terminal, source) in enumerate(
        (("success", "rl"), ("fail", "rl"), ("success", "human")), start=1
    ):
        episode = tmp_path / f"20260101T00000{index}000000"
        episode.mkdir()
        (episode / "metadata.json").write_text(
            f'{{"terminal_event": "{terminal}"}}', encoding="utf-8"
        )
        (episode / "action-source.json").write_text(f'["{source}"]', encoding="utf-8")

    rows = sr_rolling_window.compute_rows(tmp_path, window=2, success_event="success")

    assert len(rows) == 3
    assert rows[-1]["cumulative_success_rate"] == pytest.approx(2 / 3)
    pure_rl = [row for row in rows if row["is_pure_rl"]]
    assert pure_rl[-1]["pure_rl_rolling_success_rate"] == pytest.approx(0.5)


def test_station_config_and_observation_wrapper(monkeypatch) -> None:
    import gymnasium as gym
    from serl_launcher.wrappers.remote_obs import SERLObsWrapper

    monkeypatch.setenv("RL_DATA_PATH", "/data")
    config_dir = Path(train.__file__).resolve().parents[2] / "configs"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(
            config_name="config",
            overrides=["system=gear-yam-24", "task=remote_yam_right_pos3", "+experiment=station_delta_eef"],
        )
    assert cfg.system.learner_gpu_mem_fraction + cfg.system.actor_gpu_mem_fraction < 0.5
    assert cfg.train.save_checkpoint_path.startswith("/data/checkpoints/")
    assert cfg.train.resnet10_ckpt_path.endswith("resnet10_params.pkl")
    assert cfg.env.action_repr == "delta_eef_rot6d" and cfg.task.action_repr == "delta_eef_pos"

    class Remote(gym.Env):
        observation_space = gym.spaces.Dict(
            {
                "right_camera_image": gym.spaces.Box(0, 255, (48, 64, 3), np.uint8),
                "state_eef_rot6d": gym.spaces.Box(-1, 1, (8,), np.float32),
            }
        )
        action_space = gym.spaces.Box(-1, 1, (10,))

    env = SERLObsWrapper(Remote(), ["state_eef_rot6d"], ["right_camera_image"], image_size=(32, 40))
    obs = env.observation(env.unwrapped.observation_space.sample())
    assert env.observation_space.contains(obs)
    assert obs["state"].shape == (8,) and obs["right_camera_image"].shape == (32, 40, 3)
