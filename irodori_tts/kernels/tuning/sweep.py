"""Exercise v5 Small kernel layouts without loading model or codec weights."""

from types import SimpleNamespace

import torch

from .. import f16_dispatcher as f16
from ..flash import prefer_flash_attention
from ..triton.attention import pack_key_mask
from ..workspace import ContextLayout
from . import autotune

# The sampler pads a 25 Hz target to 32 tokens. Several CFG branches can
# produce the same projection shape, even when their attention layouts differ.
_FRAME_BUCKETS = (128, 256, 384, 768, 1504)
# For short utterances, sample both sides of the split-K cutoff at 512.
_QUICK_FUSED = (128, 192, 256, 384, 512, 576, 768, 1152, 1504, 3008)


def projection_rows(full):
    if not full:
        # Short GEMMs are sensitive to even one partial tile. Gradually
        # coarsen the grid as more full tiles contribute to the same launch.
        return sorted(
            {
                *_QUICK_FUSED,
                *range(96, 385, 32),
                *range(448, 769, 64),
                *range(896, 1537, 128),
            }
        )
    rows = {branches * t for branches in range(1, 5) for t in range(32, 1505, 32)}
    # Also benchmark the unpadded 15-second projection.
    return sorted(rows | {375})


class Sweep:
    def __init__(self, device, dtype, full, batches=(1,)):
        self.device = device
        self.dtype = dtype
        self.full = full
        self.batches = batches

    def scaled_rows(self, sizes):
        return sorted({batch * m for m in sizes for batch in self.batches})

    def guidance_rows(self):
        for batch in self.batches:
            for branches in (1, 2, 3, 4) if self.full else (1, 3):
                yield batch, batch * branches

    def fused_layouts(self):
        sizes = set(_QUICK_FUSED)
        if self.full:
            sizes.update((32, 64, 96, 640, 704, 896, 1472, 1600))
        # The dispatcher keys projections by total rows. Prefer a real CFG
        # layout at that size so rotary positions restart for each sequence.
        layouts = {m: (1, m) for m in sizes}
        for branches in range(1, 5):
            for t in _FRAME_BUCKETS:
                if self.full or branches * t in sizes:
                    layouts[branches * t] = (branches, t)
        return {
            batch * m: (batch * branches, t)
            for batch in self.batches
            for m, (branches, t) in layouts.items()
        }

    def tensor(self, *shape):
        return torch.empty(shape, dtype=self.dtype, device=self.device).normal_(std=0.02)

    def mask(self, b, t):
        return torch.ones(b, t, device=self.device, dtype=torch.bool)

    def projections(self, half):
        attn = SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.tensor(20, 64), eps=1e-6),
            k_norm=SimpleNamespace(weight=self.tensor(20, 64)),
        )
        qkvg, up = self.tensor(5120, 1280), self.tensor(7360, 1280)
        out, down = self.tensor(1280, 1280), self.tensor(1280, 3680)
        # Fused kernels use a smaller grid of samples around the transitions
        # between small-M tiles and the main CFG workloads.
        fused = self.fused_layouts()
        rows = self.scaled_rows(projection_rows(self.full))
        for i, m in enumerate(rows, 1):
            if i % 20 == 0 or i == len(rows):
                print(f"  Projection shapes {i}/{len(rows)} (M={m})", flush=True)
            b, t = fused.get(m, (1, m))
            x = self.tensor(b, t, 1280)
            f16.half_linear(x, out, fp16_accum=half)
            f16.half_linear(self.tensor(b, t, 3680), down, fp16_accum=half)
            # Time the separate projections even if the fused winners were cached.
            f16.half_linear(x, up, fp16_accum=half)
            if m not in fused:
                f16.half_linear(x, qkvg, fp16_accum=half)
                continue
            combined = f16.half_linear(x, qkvg, fp16_accum=half)
            start = torch.zeros(b, device=self.device, dtype=torch.long)
            kv = self.tensor(2, b, t, 20, 64).unbind()
            f16.qk(combined, attn, start, kv)
            del combined
            f16.qkvg(x, qkvg, attn, start, kv, fp16_accum=half)
            del kv
            f16.swiglu(x, up, fp16_accum=half)

    def attention(self, half):
        for t in _FRAME_BUCKETS if self.full else (128, 256, 768):
            for batch, b in self.guidance_rows():
                # Each candidate shares its context across mask-only CFG branches.
                for width in (64, 96):
                    length = t + width
                    valid = self.mask(b, length)
                    valid[:, -8:] = False
                    kv = self.tensor(2, b * t + batch * width, 20, 64)
                    f16.attention(
                        self.tensor(b, t, 20, 64),
                        *kv.unbind(),
                        valid,
                        self.tensor(b, t, 5120),
                        packed_mask=f16.prepare_key_mask(valid, self.dtype),
                        context=ContextLayout(length, b * t, batch, b),
                        fp16_accum=half,
                    )

    def encoder(self, batch):
        for t in (32, 128, 384, 768, 1504) if self.full else (128,):
            # Latent encoder V and gate are views into a joined projection.
            joined = self.tensor(batch, t, 4 * 768)
            v = joined[..., 2 * 768 : 3 * 768].view(batch, t, 12, 64)
            mask = self.mask(batch, t)
            if t >= 96:
                mask = pack_key_mask(mask, prefix=False)
            f16.attention(
                self.tensor(batch, t, 12, 64),
                self.tensor(batch, t, 12, 64),
                v,
                mask,
                joined,
                encoder=True,
            )

    def duration(self, batch):
        dims = (768, 512, 512)
        f16.duration_modulations(
            *(self.tensor(batch, d) for d in dims),
            [self.tensor(9216, d) for d in dims],
            self.tensor(9216),
        )

        def norm():
            return SimpleNamespace(weight=self.tensor(1024), eps=1e-6)

        def proj():
            return SimpleNamespace(weight=self.tensor(1, 1024), bias=self.tensor(1))

        predictor = SimpleNamespace(
            token_out_norm=norm(),
            token_out_proj=proj(),
            scope_rate_norm=norm(),
            scope_rate_out_proj=proj(),
            unit_out_norm=norm(),
            unit_out_proj=proj(),
        )
        for t in (32, 128, 512, 1024) if self.full else (128,):
            units = torch.zeros(batch, t, dtype=torch.int32, device=self.device)
            sources = torch.full((batch, 1, t), -1, dtype=torch.int32, device=self.device)
            f16.duration_readout(
                predictor,
                self.tensor(batch, t, 1024),
                self.tensor(batch, t, 1024),
                self.tensor(batch, 1024),
                self.mask(batch, t),
                units,
                sources,
            )

    def decoder(self):
        # DACVAE keeps the 96-channel upsample wide and uses FP32 for the
        # pointwise residual regardless of the decoder accumulation setting.
        both = self.full and self.dtype == torch.float16
        for seconds in (5, 10, 15, 30, 60) if self.full else (5,):
            t = seconds * 25
            for c, stride in ((768, 12), (384, 10), (192, 8), (96, 2)):
                x = self.tensor(1, t, 2 * c).transpose(1, 2)
                weight = self.tensor(2 * c, 1, 2 * stride, c).permute(0, 3, 1, 2)
                for wide in (True, False) if both and c != 96 else (True,):
                    f16.upsample(x, weight, self.tensor(c), wide)
                t *= stride
                x = self.tensor(1, t, c).transpose(1, 2)
                bias = self.tensor(c)
                alpha = self.tensor(c).add_(1)
                if c == 768:
                    f16.snake(x, alpha)
                    f16.snake(x, alpha, bias)
                    continue
                weight = self.tensor(c, 1, 7, c).permute(0, 3, 1, 2)
                proj = self.tensor(c, c, 1, 1)
                skip = self.tensor(1, t, c).transpose(1, 2)
                f16.decoder_conv(x, proj, bias, skip=skip)
                for wide in (True, False) if both and c == 96 else (c == 96,):
                    for dilation in (1, 3, 9):
                        f16.decoder_conv(x, weight, bias, alpha=alpha, dilation=dilation, wide=wide)
                        if c == 96:
                            f16.decoder_residual(
                                x, weight, bias, alpha, dilation, proj, bias, skip, wide=wide
                            )


@torch.inference_mode()
def run(device, full, batches=(1,)):
    with torch.cuda.device(device):
        torch.cuda.manual_seed(42)
        dtypes = [torch.float16]
        if full and torch.cuda.is_bf16_supported(including_emulation=False):
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            sweep = Sweep(device, dtype, full, batches)
            if not prefer_flash_attention(device):
                for half in (
                    (True, False) if full and dtype == torch.float16 else (dtype == torch.float16,)
                ):
                    print(
                        f"Measuring {dtype} projections and attention, fp16_accum={half}",
                        flush=True,
                    )
                    sweep.projections(half)
                    sweep.attention(half)
                print(f"Measuring {dtype} conditioning", flush=True)
                for batch in batches:
                    sweep.encoder(batch)
                    sweep.duration(batch)
            print(f"Measuring {dtype} decoder", flush=True)
            sweep.decoder()
        # A non-atomic winner also wins in the restricted candidate set.
        for sig, choice in autotune.measurements(device):
            if sig[0] != "gemm" or choice[0] != "triton_atomic":
                continue
            _, kind, m, n, k, half = sig
            dtype = torch.float16 if kind == "fp16" else torch.bfloat16
            sweep = Sweep(device, dtype, full)
            f16.half_linear(
                sweep.tensor(1, m, k), sweep.tensor(n, k), fp16_accum=half, deterministic=True
            )
        torch.cuda.synchronize(device)
