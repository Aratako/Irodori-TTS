"""Exercise v5 Small kernel layouts without loading model or codec weights."""

from types import SimpleNamespace

import torch

from .. import f16_dispatcher as f16
from ..flash import is_hopper, prefer_flash_attention
from ..triton.shared.attention import pack_key_mask
from . import autotune

# The sampler pads a 25 Hz target to 32 tokens. Several CFG branches can
# produce the same projection shape, even when their attention layouts differ.
_FRAMES = (125, 250, 375, 750, 1500)
_FRAME_BUCKETS = tuple((t + 31) // 32 * 32 for t in _FRAMES)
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

    def fused_rows(self):
        sizes = set(_QUICK_FUSED)
        if self.full:
            sizes.update((32, 64, 96, 640, 704, 896, 1472, 1600))
        return set(self.scaled_rows(sizes)).union(tokens for *_, tokens in self.paged_layouts())

    def paged_layouts(self):
        seen = set()
        for frames, t in zip(_FRAMES, _FRAME_BUCKETS, strict=True):
            if not self.full and t not in (128, 256, 768):
                continue
            for batch, b in self.guidance_rows():
                # Graphs round the total *live* frames once, not each row.
                # Also cover a full bucket when its packed capacity differs.
                for live in (frames, t):
                    tokens = t if b == 1 else (b * live + 63) // 64 * 64
                    key = b, t, tokens
                    if key not in seen:
                        seen.add(key)
                        yield batch, b, t, live, tokens

    def packed_rows(self):
        sizes = set(self.scaled_rows(projection_rows(self.full)))
        if self.full:
            # Sample uneven lengths without sweeping every multiple of 64
            # up to the largest requested batch.
            sizes.update(self.scaled_rows(range(64, 4 * _FRAME_BUCKETS[-1] + 1, 64)))
        sizes.update(tokens for _, _, _, _, tokens in self.paged_layouts())
        # Start with the largest outputs so both the warmup allocator and the
        # private CUDA graph pool can reuse their blocks for smaller trials.
        return sorted(sizes, reverse=True)

    def tensor(self, *shape):
        return torch.empty(shape, dtype=self.dtype, device=self.device).normal_(std=0.02)

    def mask(self, b, t):
        return torch.ones(b, t, device=self.device, dtype=torch.bool)

    def _attention_weights(self):
        return SimpleNamespace(
            heads=20,
            head_dim=64,
            q_norm=SimpleNamespace(weight=self.tensor(20, 64), eps=1e-6),
            k_norm=SimpleNamespace(weight=self.tensor(20, 64)),
        )

    def projections(self, half):
        attn = self._attention_weights()
        qkvg, up = self.tensor(5120, 1280), self.tensor(7360, 1280)
        out, down = self.tensor(1280, 1280), self.tensor(1280, 3680)
        # Fused kernels use a smaller grid of samples around the transitions
        # between small-M tiles and the main CFG workloads.
        fused = self.fused_rows()
        rows = self.packed_rows()
        for i, m in enumerate(rows, 1):
            if i % 20 == 0 or i == len(rows):
                print(f"  Projection shapes {i}/{len(rows)} (M={m})", flush=True)
            x = self.tensor(1, m, 1280)
            f16.half_linear(x, out, fp16_accum=half)
            f16.half_linear(self.tensor(1, m, 3680), down, fp16_accum=half)
            # Time the separate projections even if the fused winners were cached.
            f16.half_linear(x, up, fp16_accum=half)
            if m not in fused:
                f16.half_linear(x, qkvg, fp16_accum=half)
                continue
            combined = f16.half_linear(x, qkvg, fp16_accum=half)
            positions = torch.arange(m, device=self.device) % _FRAME_BUCKETS[-1]
            kv = self.tensor(2, m, 1, 20, 64).unbind()
            f16.qk(combined, attn, positions, kv)
            del combined
            f16.qkvg(x, qkvg, attn, positions, kv, fp16_accum=half)
            del kv
            f16.swiglu(x, up, fp16_accum=half)

    def _packed_qkvg(self, x, weight, attn, keys, values):
        angle = torch.rand(1, x.size(1), 32, device=self.device)
        return f16.packed_qkvg(x, weight, attn, angle.cos(), angle.sin(), keys, values)

    def packed_projections(self):
        attn = self._attention_weights()
        weight = self.tensor(7360, 1280)
        qkvg = self.tensor(5120, 1280)
        hopper = is_hopper(self.device)
        if hopper:
            shift, scale, gate = self.tensor(3, 1280)
        for rows in self.packed_rows():
            x = self.tensor(1, rows, 1280)
            if f16.hopper_cute(self.device) or f16.sm10x_cute(self.device):
                kv = x.new_empty(2, rows, 1, 20, 64)
                self._packed_qkvg(x, qkvg, attn, *kv.unbind())
            f16.packed_swiglu(x, weight)
            if hopper:
                f16.modulated_rms(x, shift, scale, 1e-6)
                f16.modulated_rms(x, shift, scale, 1e-6, self.tensor(*x.shape), gate)

    def paged_attention(self, half=False):
        from ...velocity_graphs import _PackedFrames

        hopper = is_hopper(self.device)
        if hopper and not f16.hopper_cute(self.device):
            return
        weight = self.tensor(5120, 1280)
        attn = self._attention_weights()
        for batch, b, t, live, tokens in sorted(self.paged_layouts(), key=lambda x: -x[-1]):
            mask = self.mask(b, t)
            mask[:, live:] = False
            x = self.tensor(1, tokens, 1280)
            for width in (64, 96, 128) if self.full else (64, 96):
                valid = torch.cat((mask, self.mask(b, width)), 1)
                valid[:, -8:] = False
                layout = _PackedFrames(mask, valid, tokens, batch, paged_layers=12)
                layout.prepare_pages(*self.tensor(2, batch, width, 12, 20, 64), fused=not hopper)
                # Use the winning projection's actual Q and gate strides.
                if hopper:
                    q, gate = self._packed_qkvg(x, weight, attn, layout.keys, layout.values)
                    f16.paged_attention(q.view(tokens, 20, 64), layout, 0, gate)
                    del gate
                else:
                    positions = layout.take % t
                    q, k, combined = f16.qkvg(
                        x, weight, attn, positions, (layout.keys, layout.values), fp16_accum=half
                    )
                    f16.warp_paged_attention(q[0], layout, 0, combined, half)
                    del k, combined
                del q, layout

    def encoder(self, batch):
        for t in (1504, 768, 384, 128, 32) if self.full else (128,):
            # Latent encoder V and gate are views into a joined projection.
            joined = self.tensor(batch, t, 4 * 768)
            v = joined[..., 2 * 768 : 3 * 768].view(batch, t, 12, 64)
            mask = self.mask(batch, t)
            if t >= 96:
                mask = pack_key_mask(mask)
            f16.encoder_attention(
                self.tensor(batch, t, 12, 64),
                self.tensor(batch, t, 12, 64),
                v,
                mask,
                joined,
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
        durations = (60, 30, 15, 10, 5) if self.full else (5,)
        if self.full and is_hopper(self.device):
            durations = (*durations, 2, 1)
        for seconds in durations:
            t = seconds * 25
            for c, stride in ((768, 12), (384, 10), (192, 8), (96, 2)):
                x = self.tensor(1, t, 2 * c).transpose(1, 2)
                if c == 768 and is_hopper(self.device):
                    f16.snake(x, self.tensor(2 * c).add_(1))
                weight = self.tensor(2 * c, 1, 2 * stride, c).permute(0, 3, 1, 2)
                fuse_up = (c == 96 or (c == 192 and t >= 2048)) and f16.hopper_cute(self.device)
                fuse_residual = fuse_up or (c in (96, 192) and f16.sm10x_cute(self.device))
                post = self.tensor(c).add_(1) if fuse_residual else None
                for wide in (True, False) if both and c != 96 else (True,):
                    f16.upsample(
                        x, weight, self.tensor(c), wide, next_alpha=post if fuse_up else None
                    )
                t *= stride
                x = self.tensor(1, t, c).transpose(1, 2)
                bias = self.tensor(c)
                alpha = self.tensor(c).add_(1)
                if c == 768 or is_hopper(self.device):
                    f16.snake(x, alpha)
                    f16.snake(x, alpha, bias)
                if c == 768 and not is_hopper(self.device):
                    continue
                weight = self.tensor(c, 1, 7, c).permute(0, 3, 1, 2)
                proj = self.tensor(c, c, 1, 1)
                skip = self.tensor(1, t, c).transpose(1, 2)
                f16.decoder_conv(x, proj, bias, skip=skip)
                for wide in (True, False) if both and c == 96 else (c in (96, 768),):
                    for dilation in (1, 3, 9):
                        f16.decoder_conv(x, weight, bias, alpha=alpha, dilation=dilation, wide=wide)
                        if c == 96 or (
                            c == 192 and (is_hopper(self.device) or f16.sm10x_cute(self.device))
                        ):
                            f16.decoder_residual(
                                x,
                                weight,
                                bias,
                                alpha,
                                dilation,
                                proj,
                                bias,
                                skip,
                                wide=wide,
                                next_alpha=post if dilation != 9 else None,
                            )


def _run_stage(measure, *args):
    try:
        measure(*args)
    finally:
        # The pool owner keeps graph scratch reserved even across empty_cache().
        autotune._timing_resources.cache_clear()
        torch.cuda.empty_cache()


@torch.inference_mode()
def run(device, full, batches=(1,)):
    with torch.cuda.device(device):
        torch.cuda.manual_seed(42)
        dtypes = [torch.float16]
        if full and torch.cuda.is_bf16_supported(including_emulation=False):
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            sweep = Sweep(device, dtype, full, batches)
            if is_hopper(device):
                print(f"Measuring {dtype} packed QKVG, SwiGLU, RMS and paged attention", flush=True)
                _run_stage(sweep.packed_projections)
                _run_stage(sweep.paged_attention)
            elif f16.sm10x_cute(device):
                print(f"Measuring {dtype} packed QKVG and SwiGLU", flush=True)
                _run_stage(sweep.packed_projections)
            elif not prefer_flash_attention(device):
                for half in (
                    (True, False) if full and dtype == torch.float16 else (dtype == torch.float16,)
                ):
                    print(
                        f"Measuring {dtype} projections and attention, fp16_accum={half}",
                        flush=True,
                    )
                    _run_stage(sweep.projections, half)
                    _run_stage(sweep.paged_attention, half)
                print(f"Measuring {dtype} conditioning", flush=True)
                for batch in sorted(batches, reverse=True):
                    sweep.encoder(batch)
                    sweep.duration(batch)
            print(f"Measuring {dtype} decoder", flush=True)
            _run_stage(sweep.decoder)
        # A non-atomic winner also wins in the restricted candidate set.
        for sig, choice in autotune.measurements(device):
            if sig[0] != "gemm" or choice[0] != "triton_atomic":
                continue
            _, kind, m, n, k, half = sig
            dtype = torch.float16 if kind == "fp16" else torch.bfloat16
            sweep = Sweep(device, dtype, full, batches)
            f16.half_linear(
                sweep.tensor(1, m, k), sweep.tensor(n, k), fp16_accum=half, deterministic=True
            )
        torch.cuda.synchronize(device)
