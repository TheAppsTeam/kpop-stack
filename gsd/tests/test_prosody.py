import numpy as np

from gsd.voice.breath_dynamics import BREATH, PAUSE, SPEECH, LungReservoir, detect_pauses_and_breaths
from gsd.voice.prosody_engine import acoustic_prominence, extract_prosody, upcoming_stats, yin_f0

SR = 24000


def harmonic(f0, seconds=0.6, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return sum(0.3 / k * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 6)).astype(np.float32)


def test_yin_tracks_pitch():
    for f0 in (90.0, 150.0, 240.0, 400.0):
        f, voiced, _ = yin_f0(harmonic(f0), SR, hop_length=480)
        f, voiced = np.asarray(f).reshape(-1), np.asarray(voiced).reshape(-1)
        mid = slice(3, -3)
        assert voiced[mid].mean() > 0.9
        est = np.median(f[mid][voiced[mid] > 0])
        assert abs(est - f0) / f0 < 0.02, (f0, est)


def test_noise_and_silence_unvoiced():
    rng = np.random.default_rng(0)
    noise = (0.1 * rng.standard_normal(SR // 2)).astype(np.float32)
    _, voiced, _ = yin_f0(noise, SR, hop_length=480)
    assert np.asarray(voiced).mean() < 0.2
    _, voiced, _ = yin_f0(np.zeros(SR // 2, np.float32), SR, hop_length=480)
    assert np.asarray(voiced).sum() == 0


def test_extract_prosody_frame_rate():
    p = extract_prosody(harmonic(200.0, 1.0), SR)
    assert set(p) >= {"logf0", "vuv", "energy"}
    assert abs(len(p["logf0"]) - 50) <= 2


def test_upcoming_stats_and_prominence():
    T, k = 20, 4
    logf0 = np.zeros((T, k), np.float32)
    vuv = np.ones((T, k), np.float32)
    energy = np.zeros((T, k), np.float32)
    logf0[10:14] = 0.8  # the 3rd word is emphasised: higher pitch, louder, longer
    energy[10:14] = 1.0
    stats = upcoming_stats(logf0, vuv, energy, window=4)
    assert set(stats) == {"f0_level", "f0_range", "energy", "activity", "rate"}
    assert stats["f0_level"][10] > stats["f0_level"][0]
    spans = np.array([[0, 4], [4, 8], [8, 15], [15, 20]])
    prom = acoustic_prominence(spans, logf0, vuv, energy, np.array([3, 3, 3, 3]))
    assert prom.argmax() == 2


def test_breath_detection_and_lungs():
    T, k = 30, 4
    energy = np.full((T, k), -20.0, np.float32)
    vuv = np.ones((T, k), np.float32)
    energy[10:14] = -40.0  # audible inhalation between phrases
    vuv[10:14] = 0
    energy[20:24] = -80.0  # true silence
    vuv[20:24] = 0
    labels = detect_pauses_and_breaths(energy, vuv)
    assert (labels[10:14] == BREATH).all() and (labels[20:24] == PAUSE).all() and labels[0] == SPEECH
    import torch

    lung = LungReservoir()
    phon = torch.ones(1, 100)
    levels = lung.simulate(phon, torch.ones(1, 100), torch.zeros(1, 100))
    assert levels[0, -1] < levels[0, 0]  # speaking drains
    refill = lung.simulate(torch.zeros(1, 10), torch.zeros(1, 10), torch.ones(1, 10))
    assert refill.max() <= 1.0
