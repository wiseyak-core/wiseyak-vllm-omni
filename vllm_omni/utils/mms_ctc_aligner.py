# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-process MMS CTC forced aligner for TTS word timestamps.

Used by TTS pipelines that have no Code2Wav stage for the pooling aligner
(``utils.forced_aligner.inject_forced_aligner_stage``) to attach to, such as the
single-stage diffusion OmniVoice pipeline. It runs in the API server process,
after a sentence's waveform is complete, and returns per-word
``{word, start_ms, end_ms}``, the same wire contract as the Qwen3 aligner.

Model: an MMS wav2vec2 CTC checkpoint over romanized characters, by default
``MahmoudAshraf/mms-300m-1130-forced-aligner`` (about 1130 languages, Nepali
included). Text is romanized per word with ``uroman`` so each CTC span maps
back to exactly one original word. The alignment approach (a ``<star>``
wildcard token between words, a frame stride of 20 ms, and splitting the
blank padding between neighbours) follows ``ctc-forced-aligner``
(https://github.com/MahmoudAshraf97/ctc-forced-aligner, BSD-2). The Viterbi
search is a small numpy implementation, so the image needs no torchaudio
``forced_align``, which upstream torchaudio is deprecating.

Words with no alignable characters (digit-only tokens such as phone numbers or
years, which MMS cannot spell) get no CTC tokens. The ``<star>`` wildcard
absorbs their audio, and they are given the gap between their neighbours, so
the following words keep correct timings.
"""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MMS_ALIGNER_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"
_SAMPLE_RATE = 16000
_WINDOW_S = 30
_STAR = "<star>"
# Max padding into a pause (or a digit run) on each side of a word: 12 frames = 240 ms.
_MAX_PAD_FRAMES = 12
# Punctuation removed before alignment (output words keep their original spelling minus edge punctuation).
_PUNCT_RE = re.compile(r"[।॥,\.\?\!;:\"'“”‘’()\[\]{}\-–—…/\\|]")
_ROMAN_KEEP_RE = re.compile(r"[^a-z' ]")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class MMSAlignerConfig:
    model: str = DEFAULT_MMS_ALIGNER_MODEL
    device: str = "cuda:0"
    dtype: str = "float16"
    language: str = "npi"  # ISO 639-3, passed to uroman
    warmup: bool = True


def segment_words(text: str) -> list[str]:
    """Whitespace words with punctuation removed; empty tokens dropped. This is the output word list."""
    return [w for w in _PUNCT_RE.sub(" ", text or "").split() if w]


def _ctc_viterbi(log_probs: np.ndarray, targets: list[int], blank: int) -> list[int]:
    """CTC forced alignment: best path through the blank-extended target sequence.

    ``log_probs`` is ``[T, C]``. Returns a length-``T`` list of **target indices**:
    ``k`` when frame ``t`` emits ``targets[k]``, ``-1`` for a blank frame. Plain
    O(T * (2L+1)) dynamic programming; sentences are short (a 5 s clip is 250
    frames), so this costs about a millisecond.
    """
    T = log_probs.shape[0]
    L = len(targets)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = targets
    neg = -1e30
    # skip allowed from s-2 when ext[s] is a label different from ext[s-2]
    skip = np.zeros(S, dtype=bool)
    if S > 2:
        skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    alpha = np.full(S, neg)
    alpha[0] = log_probs[0, ext[0]]
    if S > 1:
        alpha[1] = log_probs[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)  # 0: stay, 1: from s-1, 2: from s-2
    for t in range(1, T):
        a_stay = alpha
        a_prev = np.concatenate(([neg], alpha[:-1]))
        a_skip = np.where(skip, np.concatenate(([neg, neg], alpha[:-2])), neg)
        stacked = np.stack([a_stay, a_prev, a_skip])
        choice = stacked.argmax(axis=0)
        alpha = stacked[choice, np.arange(S)] + log_probs[t, ext]
        back[t] = choice

    if S > 1 and alpha[S - 2] > alpha[S - 1]:
        s = S - 2
    else:
        s = S - 1
    if alpha[s] <= neg / 2:
        raise ValueError("No valid CTC alignment (audio too short for the transcript)")
    path = [-1] * T
    for t in range(T - 1, -1, -1):
        path[t] = (s - 1) // 2 if s % 2 == 1 else -1
        s -= int(back[t, s])
    return path


class MMSCTCAligner:
    """Loads the MMS CTC model once; ``align`` is thread-safe (one alignment at a time)."""

    def __init__(self, config: MMSAlignerConfig) -> None:
        import torch
        from transformers import AutoModelForCTC, AutoTokenizer
        from uroman import Uroman

        self.config = config
        self._torch = torch
        dtype = getattr(torch, config.dtype) if config.device != "cpu" else torch.float32
        self._model = AutoModelForCTC.from_pretrained(config.model, dtype=dtype).to(config.device).eval()
        tokenizer = AutoTokenizer.from_pretrained(config.model, word_delimiter_token=None)
        vocab = {k.lower(): v for k, v in tokenizer.get_vocab().items()}
        self._star_id = len(vocab)  # extra emission column appended in _emissions
        vocab[_STAR] = self._star_id
        self._vocab = vocab
        self._blank = vocab.get("<blank>", tokenizer.pad_token_id)
        self._ratio = int(self._model.config.inputs_to_logits_ratio)  # 320 samples = 20 ms
        self._stride_ms = self._ratio * 1000.0 / _SAMPLE_RATE
        self._uroman = Uroman()
        self._lock = threading.Lock()
        logger.info("MMS CTC aligner loaded: model=%s device=%s dtype=%s", config.model, config.device, dtype)
        if config.warmup:
            try:
                self.align(np.zeros(_SAMPLE_RATE, dtype=np.float32), _SAMPLE_RATE, "नमस्ते")
            except Exception:
                logger.debug("MMS aligner warmup failed", exc_info=True)

    # ------------------------------------------------------------------ text
    def _romanize(self, word: str, language: str | None) -> list[int]:
        """Original word -> list of CTC token ids (empty if nothing alignable, e.g. digits)."""
        w = unicodedata.normalize("NFKC", word).lower()
        w = re.sub(r"\d+", " ", w)  # MMS cannot spell digits; see module docstring
        if not w.strip():
            return []
        roman = self._uroman.romanize_string(w, lcode=language or self.config.language)
        roman = " ".join(roman.strip().lower())
        roman = _WS_RE.sub(" ", _ROMAN_KEEP_RE.sub(" ", roman)).strip()
        return [self._vocab[c] for c in roman.split(" ") if c in self._vocab]

    # ----------------------------------------------------------------- audio
    def _emissions(self, wav16k: np.ndarray) -> np.ndarray:
        torch = self._torch
        x = torch.from_numpy(wav16k).to(self.config.device, dtype=self._model.dtype)
        window = _WINDOW_S * _SAMPLE_RATE
        outs = []
        with torch.inference_mode():
            for start in range(0, max(len(wav16k), 1), window):
                seg = x[start : start + window]
                if seg.numel() < self._ratio:
                    break
                outs.append(self._model(seg.unsqueeze(0)).logits[0].float())
            if not outs:
                return np.zeros((0, len(self._vocab)), dtype=np.float32)
            em = torch.log_softmax(torch.cat(outs, dim=0), dim=-1)
            em = torch.cat([em, torch.zeros(em.shape[0], 1, device=em.device)], dim=1)  # <star> column
        return em.cpu().numpy()

    # ----------------------------------------------------------------- align
    def align(self, wav: np.ndarray, sample_rate: int, text: str, language: str | None = None) -> list[dict]:
        """Return ``[{word, start_ms, end_ms}]`` for ``text`` spoken in ``wav``.

        ``[]`` for empty text or silent/too-short audio. Raises on internal errors;
        callers map an exception to ``timestamps: null``.
        """
        words = segment_words(text)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if not words or wav.size == 0:
            return []
        duration_ms = int(round(wav.size / float(sample_rate) * 1000.0))
        with self._lock:
            wav16k = _resample(wav, sample_rate, _SAMPLE_RATE)
            em = self._emissions(wav16k)
            word_tokens = [self._romanize(w, language) for w in words]
            if em.shape[0] == 0:
                return []
            if not any(word_tokens):
                # Nothing alignable (e.g. digits only): spread the words evenly over the clip.
                return _spans_to_timestamps(words, [None] * len(words), self._stride_ms, duration_ms)
            # <star> before every alignable word absorbs pauses, numbers and mispronunciations.
            targets: list[int] = []
            owner: list[int] = []  # word index per target token, -1 for <star>
            for wi, toks in enumerate(word_tokens):
                if not toks:
                    continue
                targets.append(self._star_id)
                owner.append(-1)
                targets.extend(toks)
                owner.extend([wi] * len(toks))
            if len(targets) > em.shape[0]:
                logger.warning("MMS aligner: %d tokens > %d frames; skipping", len(targets), em.shape[0])
                return []
            path = _ctc_viterbi(em, targets, self._blank)
        spans = _word_frame_spans(path, owner, len(words))
        return _spans_to_timestamps(words, spans, self._stride_ms, duration_ms)


def _resample(wav: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return wav
    import torch
    import torch.nn.functional as F

    n_out = max(int(round(wav.size * target / sr)), 1)
    try:
        import torchaudio.functional as AF

        return AF.resample(torch.from_numpy(wav), sr, target).numpy()
    except Exception:  # torchaudio missing: linear interpolation is enough for alignment
        x = torch.from_numpy(wav).view(1, 1, -1)
        return F.interpolate(x, size=n_out, mode="linear", align_corners=False).view(-1).numpy()


def _word_frame_spans(path: list[int], owner: list[int], n_words: int) -> list[tuple[int, int] | None]:
    """Map the target-index path to [first_frame, last_frame+1) per word (None for unaligned words).

    Core spans cover the frames that emit the word's characters. CTC fires on
    a few frames per character, so a word's onset and tail sit in the
    neighbouring non-word frames (blanks, and ``<star>`` frames that absorb
    pauses and digits). Each word is padded into that run on either side:
    - to the clip edge when the run reaches it;
    - to the run's midpoint when the run is only blanks (the next word follows
      directly), as ctc-forced-aligner's ``get_spans`` does;
    - by half the run, capped at ``_MAX_PAD_FRAMES``, when the run holds
      ``<star>`` frames (a pause or digits). Without this the word's tail is
      given to the pause, and its end is reported before it is fully spoken,
      which is the unsafe direction for barge-in.
    """
    T = len(path)
    spans: list[list[int] | None] = [None] * n_words
    for t, k in enumerate(path):
        if k < 0:
            continue
        wi = owner[k]
        if wi < 0:
            continue
        if spans[wi] is None:
            spans[wi] = [t, t + 1]
        else:
            spans[wi][1] = t + 1
    def non_word(t: int) -> bool:
        return path[t] < 0 or owner[path[t]] < 0

    def is_star(t: int) -> bool:
        return path[t] >= 0 and owner[path[t]] < 0

    out: list[tuple[int, int] | None] = []
    for s in spans:
        if s is None:
            out.append(None)
            continue
        a, b = s
        p = a  # non-word run [p, a) before the word
        while p > 0 and non_word(p - 1):
            p -= 1
        if p == 0:
            a = 0
        elif any(is_star(t) for t in range(p, a)):
            a -= min((a - p) // 2, _MAX_PAD_FRAMES)
        else:
            a = (p + a) // 2
        q = b  # non-word run [b, q) after the word
        while q < T and non_word(q):
            q += 1
        if q == T:
            b = T
        elif any(is_star(t) for t in range(b, q)):
            b += min((q - b) // 2, _MAX_PAD_FRAMES)
        else:
            b = (b + q + 1) // 2
        out.append((a, b))
    return out


def _spans_to_timestamps(
    words: list[str], spans: list[tuple[int, int] | None], stride_ms: float, duration_ms: int
) -> list[dict]:
    starts = [None if s is None else s[0] * stride_ms for s in spans]
    ends = [None if s is None else s[1] * stride_ms for s in spans]
    n = len(words)
    # Unaligned words (digits): fill the gap between the previous aligned end and the next aligned start.
    # Neighbours are looked up in the original spans, so filled words never feed later fills.
    for i in range(n):
        if spans[i] is not None:
            continue
        prev_end = next((spans[j][1] * stride_ms for j in range(i - 1, -1, -1) if spans[j] is not None), 0.0)
        nxt_start = next((spans[j][0] * stride_ms for j in range(i + 1, n) if spans[j] is not None), float(duration_ms))
        # Several consecutive unaligned words share the gap evenly.
        k0 = i
        while k0 > 0 and spans[k0 - 1] is None:
            k0 -= 1
        k1 = i
        while k1 + 1 < n and spans[k1 + 1] is None:
            k1 += 1
        cnt = k1 - k0 + 1
        step = max(nxt_start - prev_end, 0.0) / cnt
        starts[i] = prev_end + (i - k0) * step
        ends[i] = prev_end + (i - k0 + 1) * step
    out: list[dict] = []
    prev_end_ms = 0
    for i, w in enumerate(words):
        start_ms = min(max(int(round(starts[i])), prev_end_ms), duration_ms)
        end_ms = min(max(int(round(ends[i])), start_ms), duration_ms)
        out.append({"word": w, "start_ms": start_ms, "end_ms": end_ms})
        prev_end_ms = end_ms
    return out


def build_mms_aligner(fa_config: Any, device_override: str | None = None) -> MMSCTCAligner:
    """Construct from a ``ForcedAlignerConfig`` (backend ``mms_ctc``)."""
    kw: dict[str, Any] = {"model": fa_config.model}
    if getattr(fa_config, "dtype", None):
        kw["dtype"] = fa_config.dtype
    if getattr(fa_config, "language", None):
        kw["language"] = fa_config.language
    device = device_override or getattr(fa_config, "device", None)
    if device:
        kw["device"] = device if (device == "cpu" or ":" in device or device.startswith("cuda")) else f"cuda:{device}"
    return MMSCTCAligner(MMSAlignerConfig(**kw))
