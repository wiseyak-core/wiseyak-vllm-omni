"""wiseyak: lower GPU memory for VoxCPM2.
- share(): "fused" projection weights and the original layers use the same memory (upstream keeps two copies);
- FP8 (VOXCPM2_FP8=1): the two language models' linear layers in 8-bit float, weights scaled per output row,
  inputs scaled per token at run time (no calibration). The audio generator, encoder and vocoder stay in 16-bit."""

import os

import torch
import torch.nn as nn

FP8 = os.environ.get("VOXCPM2_FP8", "0").strip().lower() in ("1", "true", "yes", "on")
_MAX = 448.0


def share(fused: torch.Tensor, *layers: nn.Linear) -> torch.Tensor:
    i = 0
    for m in layers:
        n = m.weight.shape[0]
        m.weight.data = fused[i : i + n]
        i += n
    return fused


class FP8Linear(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        w = weight.detach().float()
        s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / _MAX
        self.register_buffer("q", (w / s).clamp(-_MAX, _MAX).to(torch.float8_e4m3fn), persistent=False)
        self.register_buffer("s", s.T.contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape, dtype = x.shape[:-1], x.dtype
        x = x.reshape(-1, x.shape[-1]).float()
        a = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / _MAX
        y = torch._scaled_mm(
            (x / a).to(torch.float8_e4m3fn), self.q.T, scale_a=a, scale_b=self.s, out_dtype=torch.bfloat16
        )
        return y.reshape(*shape, -1).to(dtype)


@torch.no_grad()
def quantize(*models: nn.Module) -> int:
    n = 0
    for model in models:
        for layer in model.layers:
            at, mlp = layer.self_attn, layer.mlp
            at.qkv_fp8 = FP8Linear(torch.cat([at.q_proj.weight, at.k_proj.weight, at.v_proj.weight], 0))
            for m in (at.q_proj, at.k_proj, at.v_proj):
                m.weight.data = m.weight.data.new_empty(0)
            at._fused_qkv_weight = at.qkv_fp8.q  # only marks it as fused
            at.o_proj = FP8Linear(at.o_proj.weight)
            for k in ("gate_proj", "up_proj", "down_proj"):
                setattr(mlp, k, FP8Linear(getattr(mlp, k).weight))
            n += 5
    torch.cuda.empty_cache()  # noqa: TID251
    return n
