"""Synthetic v5 Small block-scaled projections, attention and decoder workloads."""

from math import ceil
from types import SimpleNamespace

import torch

from ...devices import has_mx_cute
from .. import f16_dispatcher as f16
from .. import mx_decoder, mx_dispatcher
from ..triton.blackwell import mx_attention
from ..triton.blackwell.mxfp8 import pack
from .sweep import _FRAME_BUCKETS, Sweep, _run_stage


class MXSweep(Sweep):
    def weight(self, n, k):
        smooth = torch.ones(k, device=self.device, dtype=self.dtype)
        return *pack(self.tensor(n, k), for_export=True), smooth

    def projections(self):
        rows = (
            self.packed_rows()
            if self.full
            else sorted(
                self.fused_rows().union(self.scaled_rows((32, 64, 96, 2304, 4512))), reverse=True
            )
        )
        sm12x = torch.cuda.get_device_capability(self.device)[0] == 12
        if not sm12x:
            attn = self._attention_weights()
        for n, k in ((5120, 1280), (1280, 1280), (7360, 1280), (1280, 3680)):
            weight = self.weight(n, k)
            for m in rows:
                y = mx_dispatcher.project(self.tensor(1, m, k), weight)
                # The last two MX layers use FP16 Q/K. On SM10x the dense
                # sweep runs packed QKVG and never measures this separate path.
                if not sm12x and n == 5120:
                    positions = torch.arange(m, device=self.device) % _FRAME_BUCKETS[-1]
                    kv = y.new_empty(2, m, 1, 20, 64).unbind()
                    f16.qk(y, attn, positions, kv)
                    del kv
                del y
        up = self.weight(7360, 1280)
        down = self.weight(1280, 3680)
        from ...mx_weights import _mlp_weights

        pair = _mlp_weights(up, down)
        for m in rows:
            # A cached fused winner bypasses the separate activation. Measure
            # it explicitly so cold and warm sweeps export the same signatures.
            if sm12x:
                mx_dispatcher.activation(self.tensor(1, m, 7360), down, glu=True, paired=True)
            mx_dispatcher.gate_up(self.tensor(1, m, 1280), *pair)
        # The first two transposed convolutions expand each latent frame into
        # 12 and then 120 samples. Project the overlapping taps in one GEMM.
        for n, k, rate in ((10752, 1024, 25), (18432, 1536, 25), (7680, 768, 300)):
            weight = self.weight(n, k)
            for sec in (1, 2, 5, 10, 15, 20, 30, 45, 60) if self.full else (1, 5, 15, 60):
                m = 16 * ceil(sec * rate / 16)
                mx_dispatcher.project(self.tensor(1, m, k), weight)
        # Backbone, latent encoder and context K/V.
        shapes = [
            (768, 768),
            (768, 3072),
            (2304, 768),
            (6144, 768),
            (768, 2048),
            (3072, 768),
            (4096, 768),
            (30720, 512),
            (30720, 768),
        ]
        for n, k in shapes:
            weight = self.weight(n, k)
            for m in (
                (16, 32, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512)
                if self.full
                else (16, 64, 128, 256)
            ):
                mx_dispatcher.project(self.tensor(1, m, k), weight)

    def attention(self, qk):
        norm = SimpleNamespace(weight=self.tensor(20, 64), eps=1e-6)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        out = self.weight(1280, 1280)
        lengths = (
            sorted({*_FRAME_BUCKETS, 32, 64, 96, 192, *range(320, 1504, 128)})
            if self.full
            else _FRAME_BUCKETS
        )
        for batch, b in self.guidance_rows():
            for t in lengths:
                x = self.tensor(1, b * t, 5120)
                restore = torch.arange(b * t, device=self.device).view(b, t)
                positions = (restore % t).flatten()
                for width in (64, 96, 256) if self.full and t in _FRAME_BUCKETS else (96,):
                    mask = self.mask(b, t + width)
                    mask[:, t + width // 2 :] = False
                    kv = self.tensor(2, b * t + batch * width, 20, 64).unbind()
                    layout = (t + width, b * t, batch, b)
                    cache = mx_attention.prepare_context(kv, mask, [layout], t, 1, qk == "int8")
                    for weight in (None, out):
                        mx_attention.attention(
                            x,
                            attn,
                            positions,
                            mask,
                            kv,
                            weight,
                            context=layout,
                            qk_precision=qk,
                            cache=cache,
                            restore=restore,
                        )

    def layer(self, c, taps, dilation):
        k = c * taps
        data = self.tensor(c, k // 32, 32).to(torch.float8_e4m3fn)
        scales = torch.full((k // 32, c), 127, dtype=torch.uint8, device=self.device)
        return SimpleNamespace(
            channels=c,
            taps=taps,
            kwargs={"dilation": (1, dilation)},
            bias=self.tensor(c),
            smooth=torch.ones(c, device=self.device, dtype=self.dtype),
            mx_data=data,
            mx_scale=scales,
            mean_weight=self.tensor(k, c),
        )

    def decoder(self):
        for c, rate in ((768, 300), (384, 3000), (192, 24000), (96, 48000)):
            snake = SimpleNamespace(alpha=self.tensor(c).abs() + 1)
            out = self.layer(c, 1, 1)
            for d in (1, 3, 9):
                conv = self.layer(c, 7, d)
                for seconds in (1, 2, 5, 10, 15, 20, 30, 45, 60) if self.full else (1, 5, 15, 60):
                    x = self.tensor(1, c, rate * seconds)
                    mx_decoder.residual(x, (snake, conv, snake, out))


def run(device, full, batches=(1,)):
    if not has_mx_cute() or torch.cuda.get_device_capability(device)[0] not in (10, 12):
        raise RuntimeError("MX tuning requires SM10x or SM12x, CUDA 13 and CuTe DSL")
    with torch.cuda.device(device):
        torch.cuda.manual_seed(42)
        sweep = MXSweep(device, torch.float16, full, batches)
        print("Measuring MXFP8 projections", flush=True)
        _run_stage(sweep.projections)
        if torch.cuda.get_device_capability(device)[0] == 10:
            # The SM10x dense sweep doesn't cover the non-quantized
            # attention blocks in the MX reference encoder.
            for batch in reversed(batches):
                sweep.encoder(batch)
        for qk in ("int8", "mxfp8"):
            print(f"Measuring {qk} Q/K attention", flush=True)
            _run_stage(sweep.attention, qk)
        print("Measuring MXFP8 decoder", flush=True)
        _run_stage(sweep.decoder)
        torch.cuda.synchronize(device)
