# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VoxCPM2 serving adapter, wiseyak version of the 0.34 file. Differences from upstream:
- our trained voices by name: voice="navaraj" becomes the "(Navaraj)" control text the model was trained with;
- `instructions` (emotion or free style) joins it: "(Navaraj, angry)"; without a preset voice "(angry)";
- no Chinese/English text normalizer and no digit shaping: callers send text already normalized (wiseai-tts);
- length cap from the text, so a take that never stops cannot run for minutes;
- start-up warm-up covers every batch size and all kinds of request, so no caller pays for graph building."""

import asyncio
import base64
import re
import time
from typing import Any

import numpy as np
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, apply_max_new_tokens
from vllm_omni.entrypoints.openai.tts_adapters.capabilities import load_precomputed_speakers
from vllm_omni.utils.speaker_cache import validate_voxcpm2_profile

logger = init_logger(__name__)


PRESETS = {n.lower(): n for n in ("Navaraj", "Aayush", "Bikram", "Deepika", "Sujata", "Pooja")}


def control_text(voice: str | None, instructions: str | None, cloning: bool) -> str:
    """The "(...)" prefix from training: voice name first, then the emotion or style."""
    parts = [PRESETS[voice]] if voice in PRESETS and not cloning else []
    style = re.sub(r"\s+", " ", re.sub(r"[()（）]", " ", instructions or "")).strip()
    if style and style.lower() != "neutral":
        parts.append(style)
    return f"({', '.join(parts)})" if parts else ""


def length_cap(text: str) -> int:
    """Audio steps (0.16 s each) allowed for a text: about 3x the usual length, same rule as our test page."""
    return min(1500, 60 + len(text))


@register_tts_adapter
class VoxCPM2Adapter(ARTTSAdapter):
    """VoxCPM2 shares ``latent_generator`` with VoxCPM; selected when no ``vae``
    stage is present (and/or via ``model_arch``)."""

    stage_keys = frozenset({"latent_generator"})
    model_archs = frozenset({"VoxCPM2TalkerForConditionalGeneration"})
    name = "voxcpm2"
    # The talker architecture is authoritative and is tested ahead of every
    # stage key, so a VoxCPM2 talker deployed under a stage key another model
    # claims still resolves to VoxCPM2.
    detect_priority = 10

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._tokenizer = None
        self._split_map: dict[int, list[int]] = {}

    def _encode(self, text: str) -> list[int]:
        from transformers import AutoTokenizer

        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
            build_cjk_split_map,
            split_multichar_chinese,
        )

        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.ctx.engine_client.model_config.model, trust_remote_code=True
            )
            self._split_map = build_cjk_split_map(self._tokenizer)
            logger.info("VoxCPM2 serving: built multichar split map (%d entries)", len(self._split_map))
        ids = self._tokenizer.encode(text, add_special_tokens=True)
        return split_multichar_chinese(ids, self._split_map)

    async def _build_prompt(
        self,
        request: "OpenAICreateSpeechRequest",
        uploaded_ref: tuple[np.ndarray, int] | None = None,
    ) -> dict[str, Any]:
        """Build the full-length VoxCPM2 prefill prompt.

        ``uploaded_ref`` supplies an uploaded voice waveform when the request
        has no explicit ``ref_audio`` so prefill-length accounting includes it.
        """
        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import build_voxcpm2_prompt

        server = self.ctx.server
        self._encode("")
        ref_audio = None
        ref_sr = None
        voice_profile = None
        if request.ref_audio is not None:
            wav_np, ref_sr, _ = await server._resolve_ref_audio_array(request.ref_audio)
            ref_audio = np.ascontiguousarray(wav_np, dtype=np.float32).tobytes()
        elif uploaded_ref is not None:
            wav_np, ref_sr = uploaded_ref
            ref_audio = np.ascontiguousarray(wav_np, dtype=np.float32).tobytes()
        elif request.voice is not None:
            voice_profile = self.capabilities.precomputed_speakers.get(request.voice.lower())
        cloning = ref_audio is not None or voice_profile is not None
        text = control_text((request.voice or "").lower(), request.instructions, cloning) + request.input.strip()
        return build_voxcpm2_prompt(
            hf_config=self.ctx.engine_client.model_config.hf_config,
            tokenizer=self._tokenizer,
            split_map=self._split_map,
            text=text,
            ref_audio=ref_audio,
            ref_sr=ref_sr,
            ref_text=request.ref_text,
            voice_profile=voice_profile,
        )

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        """Validate VoxCPM2 request parameters. Returns error message or None."""
        server = self.ctx.server
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

        if request.ref_audio is not None:
            fmt_err = server._validate_ref_audio_format(request.ref_audio)
            if fmt_err:
                return fmt_err

        if request.voice is not None:
            request.voice = request.voice.lower()
            available_voices = server._get_available_speakers()
            if request.voice not in available_voices:
                supported = ", ".join(sorted(available_voices)) or "none"
                return f"Invalid voice '{request.voice}'. Supported: {supported}"

        return self._validate_max_new_tokens(request)

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        server = self.ctx.server
        # VoxCPM2 needs the raw waveform tuple for prefill-length accounting, so
        # it loads uploaded audio directly rather than via _apply_uploaded_speaker.
        uploaded_ref = None
        if request.voice:
            voice_lower = request.voice.lower()
            if voice_lower in server.uploaded_speakers and not has_inline_ref_audio:
                if server.uploaded_speakers[voice_lower].get("embedding_source") == "direct":
                    raise ValueError(
                        f"Uploaded voice '{request.voice}' uses a speaker embedding (Qwen3-only). "
                        f"Re-upload with an audio file for VoxCPM2."
                    )
                if request.ref_audio is None:
                    uploaded_ref = server._load_uploaded_audio(voice_lower)
        prompt = await self._build_prompt(request, uploaded_ref=uploaded_ref)
        tts_params = {}
        if request.voice and not has_inline_ref_audio:
            voice_lower = request.voice.lower()
            if voice_lower in server.uploaded_speakers or voice_lower in self.capabilities.precomputed_speakers:
                created_at = server._voice_created_at(voice_lower)
                additional = prompt.setdefault("additional_information", {})
                additional["voice_name"] = voice_lower
                additional["voice_created_at"] = created_at
                # conditioning_cache_salt() reads voice_created_at from
                # tts_params, so a re-upload mints a fresh derived salt.
                tts_params["voice_created_at"] = created_at
        return PreparedRequest(prompt=prompt, tts_params=tts_params, model_type="voxcpm2")

    async def warmup(self) -> None:
        """Warm up VoxCPM2 through a synthetic serving request.

        VoxCPM2 needs to warm up its PagedAttention scaffold/residual LLMs. CUDA
        Graph capture requires a vLLM ``ForwardContext`` containing attention
        metadata and slot mappings, which is only available during inference. The
        request also pays the one-time torch.compile cost for LocDiT, feat_encoder,
        AudioVAE, and projection helpers.
        """
        server = self.ctx.server
        t0 = time.time()
        short = "नमस्ते, स्वागत छ।"
        long = "हजुरको खाता नम्बर र जन्म मिति बताइदिनुहोस्, म तुरुन्तै विवरण हेरेर हजुरलाई जानकारी दिन्छु। "

        def req(text: str, voice: str, cap: int) -> OpenAICreateSpeechRequest:
            return OpenAICreateSpeechRequest(
                input=text,
                voice=voice,
                response_format="wav",
                speed=1.0,
                stream=False,
                model=server.model_name,
                max_new_tokens=cap,
            )

        async def one(i: int, r: OpenAICreateSpeechRequest) -> bool:
            try:
                await server._generate_audio_bytes(r, request_id=f"speech-warmup-{i}")
                return True
            except Exception as exc:
                logger.warning("Speech warmup request failed (non-fatal): %s", exc)
                return False

        n = i = 0
        voices = list(PRESETS)
        size = getattr(self, "warmup_batch", 8)
        for rnd in range(2):
            for k in (1, 2, 3, 4, 5, 6, 7, 8):
                if k > size:
                    break
                batch = [
                    req(short if (j + rnd) % 2 else long * (1 + j % 2), voices[j % 6], 12 + 5 * j) for j in range(k)
                ]
                n += sum(await asyncio.gather(*[one(i + j, r) for j, r in enumerate(batch)]))
                i += k

        # Clients that clone a voice send the same reference clip with every request, and
        # preprocess_batch_mrv2 encodes a burst of same-shaped references as one batch.
        # Preset voices never take that path, so the first real burst of N callers paid a
        # torch.compile recompile of the reference encoder (~7 s at N=4). Synthesize one clip
        # and send it back as the reference in bursts of every size up to warmup_batch.
        try:
            clip, _ = await server._generate_audio_bytes(req(long, voices[0], 120), request_id="speech-warmup-ref")
            reference = "data:audio/wav;base64," + base64.b64encode(clip).decode()
        except Exception as exc:
            logger.warning("Speech warmup reference clip failed (non-fatal): %s", exc)
            reference = None
        if reference is not None:
            for k in range(1, size + 1):
                batch = [
                    OpenAICreateSpeechRequest(
                        input=short,
                        ref_audio=reference,
                        ref_text=long,
                        response_format="wav",
                        speed=1.0,
                        stream=False,
                        model=server.model_name,
                        max_new_tokens=12,
                    )
                    for _ in range(k)
                ]
                n += sum(await asyncio.gather(*[one(i + j, r) for j, r in enumerate(batch)]))
                i += k
        logger.info("Speech warmup complete: %d of %d requests in %.1fs", n, i, time.time() - t0)

    def _load_precomputed_speakers(self) -> dict[str, dict]:
        return load_precomputed_speakers(
            self.ctx.engine_client,
            expected_model_type=self.name,
            validate_profile=validate_voxcpm2_profile,
        )

    def _load_supported_speakers(self) -> list[str]:
        return ["default", *PRESETS]

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        if request.max_new_tokens is None:
            request = request.model_copy(update={"max_new_tokens": length_cap(request.input)})
        return apply_max_new_tokens(sampling_params_list, request)
