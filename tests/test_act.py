"""ACT: chunk execution, model behaviour and loss."""
import numpy as np
import pytest
import torch

from magni_il.config import ACTModelConfig
from magni_il.policies.act.executor import ChunkExecutor
from magni_il.policies.act.model import ACTModel, act_loss, kl_divergence

K, BEAMS, IMAGE = 5, 72, (48, 64)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = ACTModelConfig(d_model=32, nhead=4, enc_layers=1, dec_layers=1, cvae_layers=1, ff_dim=64, latent_dim=8)
    return ACTModel(cfg, chunk_size=K, image_size=IMAGE, lidar_beams=BEAMS).eval()


def batch(n=3):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(n, 3, *IMAGE, generator=g), torch.rand(n, BEAMS, generator=g), torch.rand(n, 2, generator=g),
            torch.rand(n, K, 2, generator=g))


@pytest.mark.parametrize("mode, queries", [("open_loop", 2), ("receding", 5), ("temporal_ensemble", 10)])
def test_number_of_predictions(mode, queries):
    ex = ChunkExecutor(K, mode=mode, n_exec=2)
    for _ in range(10):
        ex.step(lambda: np.zeros((K, 2)))
    assert ex.queries == queries


def test_temporal_ensemble_is_the_weighted_average_of_overlapping_chunks():
    chunks = np.random.default_rng(0).normal(size=(8, K, 2))
    ex, m = ChunkExecutor(K, mode="temporal_ensemble", m=0.1), 0.1
    for t in range(8):
        action = ex.step(lambda: chunks[t])
        starts = range(max(0, t - K + 1), t + 1)
        w = np.exp(-m * np.arange(len(starts)))
        expected = sum(wi * chunks[s][t - s] for wi, s in zip(w, starts)) / w.sum()
        np.testing.assert_allclose(action, expected)


def test_inference_is_deterministic_and_independent_of_the_batch(model):
    image, lidar, state, _ = batch()
    with torch.no_grad():
        full = model(image, lidar, state)
        single = model(image[1:2], lidar[1:2], state[1:2])
    assert full.actions.shape == (3, K, 2) and full.mu is None
    torch.testing.assert_close(full.actions[1:2], single.actions, atol=1e-5, rtol=1e-4)


def test_padded_actions_have_no_influence(model):
    image, lidar, state, actions = batch()
    pad = torch.zeros(3, K, dtype=torch.bool)
    pad[:, 3:] = True
    changed = actions.clone()
    changed[:, 3:] = 99.0
    with torch.no_grad():
        a, b = model(image, lidar, state, actions, pad), model(image, lidar, state, changed, pad)
    torch.testing.assert_close(a.mu, b.mu)
    assert act_loss(a, actions, pad, 10.0)["loss"] == pytest.approx(act_loss(b, changed, pad, 10.0)["loss"].item())


def test_kl_is_zero_only_for_the_prior():
    zero = torch.zeros(2, 4)
    assert kl_divergence(zero, zero) == 0
    assert kl_divergence(zero + 1, zero) == pytest.approx(2.0)      # 4 dimensions x mu^2 / 2
