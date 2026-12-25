"""Synthetic v5 Small block-scaled projections, attention and decoder workloads."""

from math import ceil
from types import SimpleNamespace

import torch

from ...devices import has_b12x
from ..triton.sm12x import mx_attention, mx_decoder, mxfp8
from ..triton.sm12x.mxfp4 import MXFP4
from .sweep import _FRAME_BUCKETS, Sweep, projection_rows


class MXSweep(Sweep):
    def weight(self, n, k, mx4):
        smooth = torch.ones(k, device=self.device, dtype=self.dtype)
        if not mx4:
            return *mxfp8.pack(self.tensor(n, k), for_export=True), smooth
        codes = torch.randint(256, (n, ceil(k / 128) * 64), device=self.device, dtype=torch.uint8)
        scales = torch.full(
            (ceil(n / 128) * ceil(k / 128) * 512,), 120, device=self.device, dtype=torch.uint8
        )
        return MXFP4(codes, scales.view(torch.float8_e8m0fnu), smooth)

    def projections(self, mx4):
        rows = (
            projection_rows(self.full)
            if self.full
            else (32, 64, 96, 128, 192, 256, 384, 512, 576, 768, 1152, 1504, 2304, 3008, 4512)
        )
        for n, k in ((5120, 1280), (1280, 1280), (7360, 1280), (1280, 3680)):
            weight = self.weight(n, k, mx4)
            for m in rows:
                mxfp8.project(self.tensor(1, m, k), weight, b12x=True)
        up = self.weight(7360, 1280, mx4)
        down = self.weight(1280, 3680, mx4)
        if mx4:
            down = down._replace(smooth=None, rotation=self.tensor(115, 32, 32))
        from ...mx_weights import _mlp_weights

        pair = _mlp_weights(up, down)
        for m in rows:
            # A cached fused winner bypasses the separate activation. Measure
            # it explicitly so cold and warm sweeps export the same signatures.
            if not mx4:
                mxfp8.activation(self.tensor(1, m, 7360), down, glu=True, b12x=True, paired=True)
            mxfp8.gate_up(self.tensor(1, m, 1280), *pair)
        # The first two transposed convolutions expand each latent frame into
        # 12 and then 120 samples. Project the overlapping taps in one GEMM.
        for n, k, rate in ((10752, 1024, 25), (18432, 1536, 25), (7680, 768, 300)):
            weight = self.weight(n, k, mx4)
            for sec in (1, 2, 5, 10, 15, 20, 30, 45, 60) if self.full else (1, 5, 15, 60):
                m = 16 * ceil(sec * rate / 16)
                mxfp8.project(self.tensor(1, m, k), weight, b12x=True)
        # Backbone, latent encoder and context K/V.
        shapes = [
            (768, 768),
            (768, 3072),
            (2304, 768),
            (6144, 768),
            (768, 2048),
            (3072, 768),
            (4096, 768),
        ]
        if not mx4:
            shapes.extend([(30720, 512), (30720, 768)])
        for n, k in shapes:
            weight = self.weight(n, k, mx4)
            for m in (
                (16, 32, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512)
                if self.full
                else (16, 64, 128, 256)
            ):
                mxfp8.project(self.tensor(1, m, k), weight, b12x=True)

    def attention(self, qk):
        norm = SimpleNamespace(weight=self.tensor(20, 64), eps=1e-6)
        attn = SimpleNamespace(q_norm=norm, k_norm=norm)
        out = self.weight(1280, 1280, False)
        lengths = (
            sorted({*_FRAME_BUCKETS, 32, 64, 96, 192, *range(320, 1504, 128)})
            if self.full
            else _FRAME_BUCKETS
        )
        for b in (1, 2, 3, 4) if self.full else (1, 3):
            start = torch.zeros(b, dtype=torch.long, device=self.device)
            for t in lengths:
                x = self.tensor(b, t, 5120)
                for width in (64, 96, 256) if self.full and t in _FRAME_BUCKETS else (96,):
                    mask = self.mask(b, t + width)
                    mask[:, t + width // 2 :] = False
                    kv = self.tensor(2, b * t + width, 20, 64).unbind()
                    layout = (t + width, b * t, 1, b)
                    cache = mx_attention.prepare_context(kv, mask, [layout], t, 1, qk == "int8")
                    for weight in (None, out):
                        mx_attention.attention(
                            x,
                            attn,
                            start,
                            mask,
                            kv,
                            weight,
                            context=layout,
                            qk_precision=qk,
                            cache=cache,
                        )

    def layer(self, c, taps, dilation, mx4):
        k = c * taps
        if mx4:
            data, scales, *_ = self.weight(c, k, True)
        else:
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

    def decoder(self, mx4):
        for c, rate in ((768, 300), (384, 3000), (192, 24000), (96, 48000)):
            snake = SimpleNamespace(alpha=self.tensor(c).abs() + 1)
            out = self.layer(c, 1, 1, mx4)
            for d in (1, 3, 9):
                conv = self.layer(c, 7, d, mx4)
                for seconds in (1, 2, 5, 10, 15, 20, 30, 45, 60) if self.full else (1, 5, 15, 60):
                    x = self.tensor(1, c, rate * seconds)
                    mx_decoder.residual(x, (snake, conv, snake, out))


def run(device, full):
    if not has_b12x() or torch.cuda.get_device_capability(device)[0] != 12:
        raise RuntimeError("MX tuning requires an SM12x device, CUDA 13 and CuTe DSL")
    with torch.cuda.device(device):
        torch.cuda.manual_seed(42)
        sweep = MXSweep(device, torch.float16, full)
        for mx4 in (False, True):
            print(f"Measuring {'W4A8' if mx4 else 'MXFP8'} projections", flush=True)
            sweep.projections(mx4)
        for qk in ("int8", "mxfp8"):
            print(f"Measuring {qk} Q/K attention", flush=True)
            sweep.attention(qk)
        for mx4 in (False, True):
            print(f"Measuring {'W4A8' if mx4 else 'MXFP8'} decoder", flush=True)
            sweep.decoder(mx4)
        torch.cuda.synchronize(device)
