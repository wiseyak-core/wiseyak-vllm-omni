# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the in-process MMS CTC word aligner (no model download)."""

import numpy as np
import pytest

from vllm_omni.utils import mms_ctc_aligner as m
from vllm_omni.utils.forced_aligner import (
    BACKEND_MMS_CTC,
    BACKEND_QWEN3_POOLING,
    build_forced_aligner_config,
    inject_forced_aligner_stage,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _one_hot_log_probs(labels: list[int], n_classes: int, p: float = 0.9) -> np.ndarray:
    lp = np.full((len(labels), n_classes), np.log((1 - p) / (n_classes - 1)))
    for t, c in enumerate(labels):
        lp[t, c] = np.log(p)
    return lp


class TestSegmentWords:
    def test_devanagari_punctuation_removed(self):
        assert m.segment_words("नमस्ते, तपाईंलाई कस्तो छ?") == ["नमस्ते", "तपाईंलाई", "कस्तो", "छ"]

    def test_danda_and_digits_kept_as_words(self):
        assert m.segment_words("मेरो नम्बर ९८४१ हो।") == ["मेरो", "नम्बर", "९८४१", "हो"]

    def test_empty(self):
        assert m.segment_words("  ।, ") == []
        assert m.segment_words("") == []


class TestViterbi:
    def test_recovers_frame_path(self):
        blank = 0
        # frames: blank a a blank b b blank  (targets a=1, b=2)
        labels = [0, 1, 1, 0, 2, 2, 0]
        path = m._ctc_viterbi(_one_hot_log_probs(labels, 3), [1, 2], blank)
        assert path == [-1, 0, 0, -1, 1, 1, -1]

    def test_repeated_label_needs_blank(self):
        blank = 0
        labels = [1, 0, 1]  # "a a" must be separated by a blank
        path = m._ctc_viterbi(_one_hot_log_probs(labels, 2), [1, 1], blank)
        assert path == [0, -1, 1]

    def test_too_short_raises(self):
        with pytest.raises(ValueError):
            m._ctc_viterbi(_one_hot_log_probs([1], 2), [1, 1], 0)


class TestSpans:
    def test_padding_splits_blank_runs(self):
        # target owners: star(-1), w0 tok, star(-1), w1 tok
        owner = [-1, 0, -1, 1]
        # frames:      0   1  2  3   4   5  6  7
        path = [-1, 1, 1, -1, -1, 3, -1, -1]
        spans = m._word_frame_spans(path, owner, 2)
        # w0 core [1,3); left run to frame 0 (clip edge) -> 0; right run [3,5) -> midpoint 4
        # w1 core [5,6); left run [3,5) -> midpoint 4; right run to clip end -> 8
        assert spans == [(0, 4), (4, 8)]

    def test_pad_into_pause_is_capped(self):
        # owners: star(-1), w0 tok, star(-1), w1 tok
        owner = [-1, 0, -1, 1]
        cap = m._MAX_PAD_FRAMES
        # w0 at frame 1, then a long pause of star frames (target 2), then w1
        pause = 4 * cap
        path = [-1, 1] + [2] * pause + [3, -1]
        (a0, b0), (a1, b1) = m._word_frame_spans(path, owner, 2)
        assert b0 == 2 + cap  # tail padded into the pause, capped
        assert a1 == 2 + pause - cap  # onset padded back into the pause, capped
        assert b0 <= a1

    def test_short_pause_split_in_half(self):
        owner = [-1, 0, -1, 1]
        path = [1, 2, 2, 2, 2, 3]  # 4-frame pause (< 2 * cap)
        (a0, b0), (a1, b1) = m._word_frame_spans(path, owner, 2)
        assert b0 == 1 + 2 and a1 == 5 - 2

    def test_leading_run_at_clip_edge_fully_claimed(self):
        owner = [-1, 0]
        path = [0, 0, 0, 0, 1]  # 4 star frames from the clip start, then the word
        assert m._word_frame_spans(path, owner, 1) == [(0, 5)]


class TestTimestamps:
    def test_unaligned_digit_word_fills_gap(self):
        words = ["नम्बर", "९८४१२३", "हो"]
        spans = [(10, 20), None, (60, 70)]  # 20 ms frames
        ts = m._spans_to_timestamps(words, spans, 20.0, 1500)
        assert ts[1] == {"word": "९८४१२३", "start_ms": 400, "end_ms": 1200}
        assert ts[2]["start_ms"] == 1200

    def test_consecutive_unaligned_share_gap(self):
        ts = m._spans_to_timestamps(["a", "1", "2", "b"], [(0, 5), None, None, (25, 30)], 20.0, 600)
        assert [(t["start_ms"], t["end_ms"]) for t in ts[1:3]] == [(100, 300), (300, 500)]

    def test_monotonic_and_clamped(self):
        ts = m._spans_to_timestamps(["a", "b"], [(0, 10), (5, 200)], 20.0, 1000)
        assert ts[0]["end_ms"] <= ts[1]["start_ms"]
        assert ts[1]["end_ms"] == 1000
        assert all(t["start_ms"] <= t["end_ms"] for t in ts)


class TestConfig:
    def test_mms_yaml_selects_backend(self, tmp_path):
        p = tmp_path / "a.yaml"
        p.write_text("forced_aligner:\n  backend: mms_ctc\n  model: /models/aligner\n  language: npi\n")
        fa = build_forced_aligner_config(None, str(p))
        assert fa.backend == BACKEND_MMS_CTC
        assert fa.model == "/models/aligner"
        assert fa.language == "npi"
        # Qwen pooling defaults must not leak into the MMS config.
        assert fa.architecture is None and fa.runner is None

    def test_cli_model_overrides_yaml(self, tmp_path):
        p = tmp_path / "a.yaml"
        p.write_text("forced_aligner:\n  backend: mms_ctc\n  model: x\n")
        assert build_forced_aligner_config("/m", str(p)).model == "/m"

    def test_default_backend_is_qwen(self):
        fa = build_forced_aligner_config("Qwen/Qwen3-ForcedAligner-0.6B")
        assert fa.backend == BACKEND_QWEN3_POOLING

    def test_packaged_profile(self):
        from pathlib import Path

        p = Path(m.__file__).resolve().parents[1] / "deploy" / "omnivoice_mms_aligner.yaml"
        fa = build_forced_aligner_config(None, str(p))
        assert fa.backend == BACKEND_MMS_CTC and fa.model == m.DEFAULT_MMS_ALIGNER_MODEL

    def test_mms_backend_injects_no_stage(self, tmp_path):
        import vllm_omni.config.pipeline_registry  # noqa: F401
        from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
        from vllm_omni.config.stage_config import DeployConfig

        p = tmp_path / "a.yaml"
        p.write_text("forced_aligner:\n  backend: mms_ctc\n  model: /m\n")
        pipeline = OMNI_PIPELINES["omnivoice"]
        deploy = DeployConfig()
        out_p, out_d = inject_forced_aligner_stage(pipeline, deploy, {"forced_aligner_config": str(p)})
        assert out_p is pipeline and out_d is deploy


class TestAlignEdgeCases:
    """``align`` short-circuits before touching the model for empty inputs."""

    def _bare(self):
        return m.MMSCTCAligner.__new__(m.MMSCTCAligner)

    def test_empty_text(self):
        assert self._bare().align(np.ones(1600, np.float32), 16000, " ।") == []

    def test_digits_only_spread_over_clip(self, mocker):
        al = self._bare()
        al._lock = __import__("threading").Lock()
        al._stride_ms = 20.0
        al._romanize = lambda w, lang: []
        al._emissions = lambda wav: np.zeros((50, 4), np.float32)
        ts = al.align(np.ones(16000, np.float32), 16000, "१ २ ३ ४")
        assert [(t["start_ms"], t["end_ms"]) for t in ts] == [(0, 250), (250, 500), (500, 750), (750, 1000)]

    def test_empty_audio(self):
        assert self._bare().align(np.zeros(0, np.float32), 16000, "नमस्ते") == []
