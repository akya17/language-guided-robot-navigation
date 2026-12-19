"""Dataset preparation: splits without leakage, normalisation, goal leaks and LiDAR inputs."""
import numpy as np
import pytest
import torch

from magni_il.config import DatasetConfig, EnvConfig
from magni_il.data.schema import FEATURE_KEYS
from magni_il.dataset.episodes import EpisodeRecord
from magni_il.dataset.normalization import BoundsNormalizer, Preprocessor, build_preprocessor
from magni_il.dataset.splits import LeakageError, check_no_leakage, split_by_layout
from magni_il.dataset.validate import GoalLeakError, assert_no_goal_information
from magni_il.policies.vla.features import lidar_image, lidar_state


def test_large_arrays_are_not_overwritten():
    """Old NumPy builds on Python 3.14 corrupt `a` in `a - b`, which silently breaks images and scans."""
    a, b = np.full((240, 320), 5, np.float32), np.full((240, 320), 2, np.float32)
    c = a - b
    assert a[0, 0] == 5 and c[0, 0] == 3


@pytest.fixture
def episodes():
    """Two recording splits with 20 layouts each and 3 start poses per layout."""
    return [EpisodeRecord(episode_index=60 * s + 3 * layout + v, length=100, task="go to the red flag",
                          outcome="success", split=split, scenario_index=layout, variant=v,
                          layout_id=f"{split}/{layout:05d}", operator="test", synthetic=True)
            for s, split in enumerate(("train", "train_multi")) for layout in range(20) for v in range(3)]


def test_layouts_never_appear_in_both_splits(episodes):
    splits = split_by_layout(episodes, 0.15, seed=0)
    layouts = {name: {episodes[i].layout_id for i in idx} for name, idx in splits.items()}
    assert not layouts["train"] & layouts["val"]
    assert sorted(splits["train"] + splits["val"]) == list(range(120))
    assert sum(x.startswith("train/") for x in layouts["val"]) == 3
    assert sum(x.startswith("train_multi/") for x in layouts["val"]) == 3
    check_no_leakage(splits, episodes, ("train", "train_multi"))


def test_a_leaking_split_is_rejected(episodes):
    splits = split_by_layout(episodes, 0.15, seed=0)
    splits["train"].append(splits["val"].pop())
    with pytest.raises(LeakageError):
        check_no_leakage(splits, episodes, ("train", "train_multi"))


def test_goal_information_is_rejected_as_an_observation():
    assert_no_goal_information(list(FEATURE_KEYS))
    with pytest.raises(GoalLeakError):
        assert_no_goal_information(["observation.goal_position"])


def test_action_normalisation_round_trip():
    n = BoundsNormalizer([-0.2, -1.5], [0.6, 1.5])
    x = torch.tensor([[-0.2, -1.5], [0.6, 1.5], [0.2, 0.0]])
    torch.testing.assert_close(n.normalize(x), torch.tensor([[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(n.denormalize(n.normalize(x)), x)


def test_a_stored_preprocessor_gives_identical_inputs():
    env = EnvConfig.from_yaml()
    a = build_preprocessor(DatasetConfig(), env, None)
    b = Preprocessor.from_dict(a.to_dict())
    scan, image = torch.rand(env.lidar.num_beams) * 4, torch.rand(3, 192, 256)
    assert torch.equal(a.lidar(scan), b.lidar(scan)) and torch.equal(a.image(image), b.image(image))


def test_lidar_inputs_of_smolvla():
    cfg = EnvConfig.from_yaml().lidar
    scan = np.full(cfg.num_beams, np.inf)
    scan[cfg.num_beams // 2] = 1.0                      # one thin obstacle 1 m straight ahead
    state = lidar_state(scan, cfg, 27)
    assert state.min() == pytest.approx(1.0 / cfg.max_range) and (state < 1).sum() == 1
    rows, cols = np.nonzero(lidar_image(scan, cfg, 101)[..., 0])
    assert rows.max() < 50 and abs(cols.mean() - 50) < 1     # above the centre = ahead of the robot
