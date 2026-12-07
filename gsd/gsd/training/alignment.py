"""Word-level forced alignment (needed for word latents, prominence, cropping long utterances).

Produces the same ``words`` field as Pocket TTS ``align_data.py``:
``[{"word": "привет", "start": 0.12, "end": 0.55}, ...]`` (seconds relative to the utterance;
``null`` start/end when a word could not be aligned).

Backends:
- ``Wav2Vec2Aligner``: any character-level CTC model from Hugging Face (wav2vec2, XLS-R, w2v-BERT 2.0 —
  loaded with ``AutoModelForCTC``). Russian: ``jonatasgrosman/wav2vec2-large-xlsr-53-russian``;
  Ukrainian: ``Yehor/w2v-bert-uk-v2.1`` (defaults per language in ``gsd/text/languages.py``); an
  English model plus ``translit=True`` also works roughly. The Viterbi search is our own (no torchaudio).
- ``proportional_alignment``: fallback without any model — words spread over the voiced region in
  proportion to their length. Good enough to start, replace later.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from gsd.text.tokenizer import normalize_text, strip_stress

RU_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}  # fmt: skip


UK_TO_LAT = {
    **RU_TO_LAT, "г": "h", "ґ": "g", "е": "e", "є": "ye", "и": "y", "і": "i", "ї": "yi", "й": "y",
    "щ": "shch", "'": "",
}  # fmt: skip
TRANSLIT = {"ru": RU_TO_LAT, "uk": UK_TO_LAT}
APOSTROPHES = ("'", "\u2019", "\u02bc")


def translit(word: str, language: str = "ru") -> str:
    table = TRANSLIT.get(language, RU_TO_LAT)
    return "".join(table.get(ch, ch) for ch in word)


def split_words(transcript: str) -> list[str]:
    """Words as the aligner sees them (lowercase, no stress marks, inner hyphens kept)."""
    norm = strip_stress(normalize_text(transcript.replace("*", "")))
    words = []
    for raw in norm.split(" "):
        w = "".join(ch for ch in raw if ch.isalnum() or ch in "-'").strip("-'")
        if w:
            words.append(w)
    return words


def ctc_viterbi(log_probs: np.ndarray, targets: Sequence[int], blank: int = 0) -> Optional[np.ndarray]:
    """Best CTC path for ``targets``. Returns, per frame, the index into the extended label sequence
    [blank, y1, blank, y2, ..., blank] (odd indices are labels), or None if alignment is impossible."""
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    N = len(targets)
    if N == 0 or T < N:
        return None
    S = 2 * N + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = np.asarray(targets, dtype=np.int64)
    neg = -1e30
    allow2 = np.zeros(S, dtype=bool)
    allow2[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    dp = np.full(S, neg)
    dp[0] = lp[0, ext[0]]
    dp[1] = lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)
    idx = np.arange(S)
    for t in range(1, T):
        prev1 = np.concatenate([[neg], dp[:-1]])
        prev2 = np.where(allow2, np.concatenate([[neg, neg], dp[:-2]]), neg)
        cand = np.stack([dp, prev1, prev2])
        arg = cand.argmax(0)
        dp = cand[arg, idx] + lp[t, ext]
        back[t] = arg
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if dp[s] <= neg / 2:
        return None
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return path


def label_spans(path: np.ndarray, n_labels: int) -> list[Optional[tuple[int, int]]]:
    """Frame spans [first, last+1) of every label of the target sequence."""
    spans: list[Optional[tuple[int, int]]] = [None] * n_labels
    for t, s in enumerate(path):
        if s % 2 == 1:
            n = s // 2
            if spans[n] is None:
                spans[n] = (t, t + 1)
            else:
                spans[n] = (spans[n][0], t + 1)
    return spans


def words_from_char_alignment(
    words: Sequence[str],
    char_word: Sequence[int],
    char_spans: Sequence[Optional[tuple[int, int]]],
    frame_rate: float,
) -> list[dict]:
    out = []
    for w, word in enumerate(words):
        sp = [char_spans[i] for i, cw in enumerate(char_word) if cw == w and char_spans[i] is not None]
        if sp:
            out.append({"word": word, "start": round(min(s for s, _ in sp) / frame_rate, 3),
                        "end": round(max(e for _, e in sp) / frame_rate, 3)})
        else:
            out.append({"word": word, "start": None, "end": None})
    return out


class Wav2Vec2Aligner:
    def __init__(
        self,
        model_name: str = "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
        device: str = "cpu",
        translit_words: bool = False,
        language: str = "ru",
    ):
        import torch
        from transformers import AutoModelForCTC

        self.torch = torch
        self.feature_extractor, self.tokenizer = self._load_processor(model_name)
        self.model = AutoModelForCTC.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.vocab = self.tokenizer.get_vocab()
        self.lower_vocab = {k.lower(): v for k, v in self.vocab.items()}
        self.blank = self.tokenizer.pad_token_id or 0
        self.sep = self.vocab.get("|")
        self.apostrophe = next((a for a in APOSTROPHES if a in self.vocab), None)
        self.translit = translit_words
        self.language = language
        self.sample_rate = int(getattr(self.feature_extractor, "sampling_rate", 16000) or 16000)

    @staticmethod
    def _load_processor(model_name: str):
        """(feature extractor, tokenizer): wav2vec2 ships a Wav2Vec2Processor, w2v-BERT a
        Wav2Vec2BertProcessor (input_features instead of input_values); some repos only the parts."""
        try:
            from transformers import AutoProcessor

            proc = AutoProcessor.from_pretrained(model_name)
            if hasattr(proc, "feature_extractor") and hasattr(proc, "tokenizer"):
                return proc.feature_extractor, proc.tokenizer
        except Exception:  # fall back to loading the two parts separately
            pass
        from transformers import AutoFeatureExtractor, AutoTokenizer

        return AutoFeatureExtractor.from_pretrained(model_name), AutoTokenizer.from_pretrained(model_name)

    def emissions(self, wav: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
        from gsd.audio import resample

        if sample_rate != self.sample_rate:
            wav = resample(wav, sample_rate, self.sample_rate)
        inputs = self.feature_extractor(wav, sampling_rate=self.sample_rate, return_tensors="pt")
        feed = {k: v.to(self.device) for k, v in inputs.items() if k in ("input_values", "input_features", "attention_mask")}
        with self.torch.no_grad():
            logits = self.model(**feed).logits[0]
        lp = self.torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        frame_rate = lp.shape[0] / (len(wav) / self.sample_rate)
        return lp, frame_rate

    def char_id(self, ch: str) -> Optional[int]:
        if ch in APOSTROPHES:
            ch = self.apostrophe or ch
        return self.vocab.get(ch, self.lower_vocab.get(ch))

    def align(self, wav: np.ndarray, sample_rate: int, transcript: str) -> list[dict]:
        words = split_words(transcript)
        if not words:
            return []
        targets: list[int] = []
        char_word: list[int] = []
        for w, word in enumerate(words):
            if w > 0 and self.sep is not None:
                targets.append(self.sep)
                char_word.append(-1)
            for ch in (translit(word, self.language) if self.translit else word):
                tid = self.char_id(ch)
                if tid is not None:
                    targets.append(tid)
                    char_word.append(w)
        lp, frame_rate = self.emissions(wav, sample_rate)
        path = ctc_viterbi(lp, targets, self.blank)
        if path is None:
            return [{"word": w, "start": None, "end": None} for w in words]
        spans = label_spans(path, len(targets))
        return words_from_char_alignment(words, char_word, spans, frame_rate)


def proportional_alignment(words: Sequence[str], vuv: np.ndarray, frame_rate: float) -> list[dict]:
    """Model-free fallback: spread words over the voiced region proportionally to their length."""
    if not len(words):
        return []
    v = np.nonzero(np.asarray(vuv) > 0.5)[0]
    start, end = (int(v[0]), int(v[-1]) + 1) if len(v) else (0, len(vuv))
    weights = np.asarray([max(len(w), 1) + 1.0 for w in words])
    bounds = start + np.concatenate([[0.0], np.cumsum(weights)]) / weights.sum() * (end - start)
    return [
        {"word": w, "start": round(bounds[i] / frame_rate, 3), "end": round(bounds[i + 1] / frame_rate, 3)}
        for i, w in enumerate(words)
    ]
