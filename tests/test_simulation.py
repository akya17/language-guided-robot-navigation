"""Simulator: reproducible scenarios, instructions, sensors and what a policy is allowed to see."""
import dataclasses

import numpy as np
import pytest

from magni_il.config import EnvConfig
from magni_il.data.instructions import InstructionSampler
from magni_il.policies.base import PolicyObservation
from magni_il.sim import MagniNavEnv
from magni_il.sim.scenario import ScenarioGenerator


@pytest.fixture(scope="module")
def cfg():
    return EnvConfig.from_yaml()


def test_scenarios_are_reproducible(cfg):
    a = ScenarioGenerator(cfg).generate("train_multi", 7, 2)
    b = ScenarioGenerator(cfg).generate("train_multi", 7, 2)
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("index", range(5))
def test_the_instruction_names_the_target(cfg, index):
    scenario = ScenarioGenerator(cfg).generate("train_multi", index)
    assert scenario.num_goals >= 2
    assert f"{scenario.target_color} flag" in InstructionSampler().sample(scenario)


def test_policies_cannot_see_the_pose_or_the_goal():
    names = {f.name for f in dataclasses.fields(PolicyObservation)}
    assert names == {"lidar", "velocity", "instruction", "image_fn", "t", "step"}


def test_driving_forward(cfg):
    env = MagniNavEnv(cfg, camera=False)
    raw, _ = env.reset(split="train", index=0)
    assert raw.lidar.shape == (cfg.lidar.num_beams,)
    start = env.pose()[:2].copy()
    for _ in range(20):
        result = env.step(np.array([0.3, 0.0]))
        if result.done:
            break
    assert np.linalg.norm(env.pose()[:2] - start) > 0.1
    assert result.raw.velocity[0] == pytest.approx(0.3, abs=0.05)
    env.close()


def test_camera_image(cfg):
    env = MagniNavEnv(cfg)
    raw, _ = env.reset(split="train", index=0)
    assert raw.image.shape == (cfg.camera.height, cfg.camera.width, 3) and raw.image.std() > 5
    env.close()
