import numpy as np

from gsd.training.alignment import ctc_viterbi, label_spans, proportional_alignment, split_words


def test_ctc_viterbi_recovers_segments():
    V, blank = 5, 0
    truth = [1, 1, 0, 2, 2, 2, 0, 0, 3, 3, 4]  # frames of labels 1, 2, 3, 4
    lp = np.full((len(truth), V), np.log(0.02))
    for t, s in enumerate(truth):
        lp[t, s] = np.log(0.9)
    path = ctc_viterbi(lp, [1, 2, 3, 4], blank)
    spans = label_spans(path, 4)
    assert spans == [(0, 2), (3, 6), (8, 10), (10, 11)]


def test_repeated_labels_need_blank():
    lp = np.log(np.full((3, 3), 1 / 3))
    assert ctc_viterbi(lp, [1, 1], 0) is not None  # 1 blank 1 fits in 3 frames
    assert ctc_viterbi(np.log(np.full((1, 3), 1 / 3)), [1, 1], 0) is None


def test_fallbacks():
    assert split_words("При+вет, *мир*! Кто-то здесь.") == ["привет", "мир", "кто-то", "здесь"]
    words = proportional_alignment(["а", "бб"], np.array([0, 0, 1, 1, 1, 1, 1, 0]), 50.0)
    assert words[0]["start"] == 0.04 and words[-1]["end"] == 0.14
