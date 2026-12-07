import numpy as np

from gsd.core.stochastic_state import ou_sequence
from gsd.evaluation.metrics import (
    autocorrelation_time,
    cer,
    dtw_distance,
    frechet_distance,
    mmd_rbf,
    variability_ratio,
    wer,
)


def test_wer_cer():
    assert wer("Привет, как дела?", "привет как дела") == 0.0
    assert abs(wer("один два три", "один три") - 1 / 3) < 1e-9
    assert cer("ёжик", "ежик") == 0.0


def test_dtw_and_variability():
    a = np.sin(np.linspace(0, 3, 50))
    assert dtw_distance(a, a) == 0.0
    assert dtw_distance(a, np.sin(np.linspace(0, 3, 70))) < 0.05  # same contour, different tempo
    rng = np.random.default_rng(0)
    real = [a + 0.1 * rng.standard_normal(50) for _ in range(4)]
    robotic = [a.copy() for _ in range(4)]
    assert variability_ratio(robotic, real) < 0.1


def test_distribution_distances():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 4))
    y = rng.standard_normal((200, 4))
    z = rng.standard_normal((200, 4)) + 2.0
    assert mmd_rbf(x, y) < mmd_rbf(x, z)
    assert frechet_distance(x, y) < frechet_distance(x, z)


def test_autocorrelation_time_of_ou():
    slow = ou_sequence(1, 4000, 1, 0.95)[0, :, 0].numpy()
    fast = ou_sequence(1, 4000, 1, 0.0)[0, :, 0].numpy()
    assert autocorrelation_time(slow) > 10 * autocorrelation_time(fast)
