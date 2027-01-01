# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""wiseyak VoxCPM2 adapter: the "(voice, style)" prefix the finetune was trained with, and the length cap."""

import pytest

from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 import control_text, length_cap

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("voice", "instructions", "cloning", "expected"),
    [
        ("navaraj", None, False, "(Navaraj)"),
        ("navaraj", "angry", False, "(Navaraj, angry)"),
        ("navaraj", "angry", True, "(angry)"),
        ("default", "laughing", False, "(laughing)"),
        ("default", None, False, ""),
        ("default", "Neutral", False, ""),
        (None, "(sad)\n and  slow", False, "(sad and slow)"),
    ],
)
def test_control_text(voice, instructions, cloning, expected) -> None:
    assert control_text(voice, instructions, cloning) == expected


def test_length_cap_grows_with_text_up_to_a_ceiling() -> None:
    assert length_cap("") == 60
    assert length_cap("a" * 100) == 160
    assert length_cap("a" * 10_000) == 1500
