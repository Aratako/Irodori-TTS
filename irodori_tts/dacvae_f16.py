"""Channels-last execution of the full DACVAE codec on CUDA."""

import math

import torch
import torch.nn.functional as F

from .kernels.f16_dispatcher import decoder_residual, hopper_cute, sm10x_cute, snake, upsample
from .kernels.flash import is_hopper


class ChannelsLastConv(torch.nn.Module):
    """Keep activations in time-major layout between DACVAE operations."""

    def __init__(self, layer, *, in_decoder=False, decoder_fp16_accum=False):
        super().__init__()
        self.weight = torch.nn.Parameter(
            layer.weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last),
            requires_grad=False,
        )
        self.bias = layer.bias
        self.transpose = isinstance(layer, torch.nn.ConvTranspose1d)
        self.register_buffer("smooth", None, persistent=False)
        self.channels = layer.out_channels
        self.taps = layer.kernel_size[0]
        self.kwargs = {
            "stride": (1, *layer.stride),
            "padding": (0, *layer.padding),
            "dilation": (1, *layer.dilation),
            "groups": layer.groups,
        }
        if self.transpose:
            self.kwargs["output_padding"] = (0, *layer.output_padding)
        stride = layer.stride[0]
        c = layer.out_channels
        self.fast_upsample = (
            in_decoder
            and self.transpose
            and (c, stride) in ((768, 12), (384, 10), (192, 8), (96, 2))
            and layer.in_channels == 2 * c
            and layer.groups == 1
            and layer.kernel_size == (2 * stride,)
            and layer.padding == (stride // 2,)
            and layer.output_padding == (0,)
            and layer.dilation == (1,)
            and self.bias is not None
            and self.bias.is_contiguous()
        )
        self.wide_upsample = c == 96 or not decoder_fp16_accum
        self.mono = (
            in_decoder
            and not self.transpose
            and self.weight.shape == (1, 96, 1, 7)
            and layer.stride == layer.dilation == (1,)
            and layer.padding == (3,)
            and layer.groups == 1
            and self.bias is not None
        )

    def _can_upsample(self, x):
        return (
            self.fast_upsample
            and x.is_cuda
            and self.weight is not None
            and x.dtype == self.weight.dtype == self.bias.dtype in (torch.float16, torch.bfloat16)
            and x.device == self.weight.device == self.bias.device
            and x.size(1) == self.weight.size(0)
            and x.transpose(1, 2).is_contiguous()
            and self.weight.is_contiguous(memory_format=torch.channels_last)
            and x.numel() > 0
            and x.size(0) <= 65535
        )

    def _can_mono(self, x):
        return (
            self.mono
            and x.dtype == self.weight.dtype == self.bias.dtype in (torch.float16, torch.bfloat16)
            and x.device == self.weight.device == self.bias.device
            and x.size(1) == 96
            and 0 < x.size(0) <= 65535
            and 0 < x.size(2) < 2**31 // 96 - 64
            and x.transpose(1, 2).is_contiguous()
            and self.weight.is_contiguous(memory_format=torch.channels_last)
            and (hopper_cute(x.device) or sm10x_cute(x.device))
        )

    def forward(self, x, *, bias=True):
        if hasattr(self, "restore"):
            from .kernels.mx_decoder import synthesis

            return synthesis(x, self, bias=bias)
        if bias and self._can_upsample(x):
            return upsample(x, self.weight, self.bias, self.wide_upsample)
        if bias and self._can_mono(x):
            from .kernels.cutedsl.sm90_plus.mono import mono

            return mono(x, self.weight, self.bias)
        fn = F.conv_transpose2d if self.transpose else F.conv2d
        return fn(x.unsqueeze(2), self.weight, self.bias if bias else None, **self.kwargs).squeeze(
            2
        )


class Snake(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.alpha = layer.alpha

    def forward(self, x):
        return snake(x, self.alpha)


class SnakeResidual(torch.nn.Module):
    """Fold each convolution bias into the next activation or shortcut addition."""

    def __init__(self, block, *, in_decoder=False, decoder_fp16_accum=False):
        super().__init__()
        self.block = block
        _, conv, second, out = block
        c = conv.weight.shape[0]
        self.dilation = conv.kwargs["dilation"][1]
        self.wide = c == 768 or (c == 96 and not decoder_fp16_accum)
        self.fused_decoder = (
            in_decoder
            and c in (96, 192, 384, 768)
            and self.dilation in (1, 3, 9)
            and not conv.transpose
            and not out.transpose
            and conv.weight.shape == (c, c, 1, 7)
            and out.weight.shape == (c, c, 1, 1)
            and conv.kwargs["groups"] == out.kwargs["groups"] == 1
            and conv.kwargs["padding"] == (0, 3 * self.dilation)
            and out.kwargs["padding"] == (0, 0)
            and conv.bias is not None
            and out.bias is not None
            and second.alpha.numel() == c
            and second.alpha.is_contiguous()
        )

    def forward(self, x):
        first, conv, second, out = self.block
        if hasattr(conv, "mx_data"):
            from .kernels.mx_decoder import residual

            return residual(x, self.block)
        if (
            self.fused_decoder
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and x.shape[1] == conv.weight.shape[0]
            and (x.shape[1] != 768 or is_hopper(x.device))
            and x.transpose(1, 2).is_contiguous()
            and x.numel() > 0
            and x.size(0) <= 65535
        ):
            return self._after_snake(first(x), x)
        y = conv(first(x), bias=False)
        y = snake(y, second.alpha, bias=conv.bias)
        return snake(out(y, bias=False), None, bias=out.bias, skip=x)

    def _after_snake(self, activated, skip, next_alpha=None):
        _, conv, second, out = self.block
        return decoder_residual(
            activated,
            conv.weight,
            conv.bias,
            second.alpha,
            self.dilation,
            out.weight,
            out.bias,
            skip,
            wide=self.wide,
            next_alpha=next_alpha,
        )


class _DecoderStage(torch.nn.Module):
    """Keep the DACVAE block indices and pass both residual inputs between kernels."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        x = self.block[0](x)
        up, first, middle, last = (self.block[i] for i in (1, 4, 5, 8))
        hopper = hopper_cute(x.device)
        if (
            not up._can_upsample(x)
            or not (hopper or sm10x_cute(x.device))
            # Short Hopper grids don't amortize the upsample epilogue.
            or (hopper and up.channels == 192 and x.size(2) < 2048)
            # MX loading replaces the dense residual weights after prepare_codec.
            or any(hasattr(unit.block[1], "mx_data") for unit in (first, middle, last))
        ):
            x = up(x)
            x = first(x)
            x = middle(x)
            return last(x)

        # Only the upsample result is reused in place, never the stage input.
        if hopper:
            skip, h = upsample(
                x, up.weight, up.bias, up.wide_upsample, next_alpha=first.block[0].alpha
            )
            del x
        else:
            # SM10x fuses the next Snake only into the residual kernels.
            skip = upsample(x, up.weight, up.bias, up.wide_upsample)
            del x
            h = first.block[0](skip)
        skip, h = first._after_snake(h, skip, middle.block[0].alpha)
        skip, h = middle._after_snake(h, skip, last.block[0].alpha)
        return last._after_snake(h, skip)


class _MonoHead(torch.nn.Sequential):
    def forward(self, x):
        activation, conv, tanh, tail = self
        if (
            not conv._can_mono(x)
            or activation.alpha.dtype != x.dtype
            or activation.alpha.device != x.device
        ):
            return super().forward(x)
        from .kernels.cutedsl.sm90_plus.mono import mono

        return tail(tanh(mono(x, conv.weight, conv.bias, activation.alpha)))


def prepare_codec(module, *, in_decoder=False, decoder_fp16_accum=False):
    from dacvae.model.dacvae import DecoderBlock, ResidualUnit
    from dacvae.nn.layers import Snake1d

    if isinstance(module, DecoderBlock):
        # DACVAE interleaves pairs of synthesis and auxiliary layers. Keep indices
        # stable for DecoderBlock.forward and the calibrated residual projections.
        if module._chunk_size != 2 or len(module.block) != 12:
            raise ValueError("Unsupported DACVAE decoder block layout")
        for index in (2, 3, 6, 7, 10, 11):
            module.block[index] = torch.nn.Identity()

    for name, child in module.named_children():
        if (
            isinstance(child, (torch.nn.Conv1d, torch.nn.ConvTranspose1d))
            and getattr(child, "pad_mode", None) == "none"
        ):
            if hasattr(child, "weight_g"):
                torch.nn.utils.remove_weight_norm(child)
            setattr(
                module,
                name,
                ChannelsLastConv(
                    child, in_decoder=in_decoder, decoder_fp16_accum=decoder_fp16_accum
                ),
            )
        elif isinstance(child, Snake1d):
            setattr(module, name, Snake(child))
        else:
            prepare_codec(
                child,
                in_decoder=in_decoder or name == "decoder",
                decoder_fp16_accum=decoder_fp16_accum,
            )
            if in_decoder and isinstance(child, DecoderBlock):
                block = child.block
                up = block[1]
                if (
                    isinstance(up, ChannelsLastConv)
                    and up.fast_upsample
                    and up.channels in (96, 192)
                    and isinstance(block[9], torch.nn.Identity)
                    and all(
                        isinstance(block[i], SnakeResidual)
                        and block[i].fused_decoder
                        and block[i].block[0].alpha.numel() == up.channels
                        for i in (4, 5, 8)
                    )
                ):
                    setattr(module, name, _DecoderStage(block))
            if (
                in_decoder
                and name == "pre"
                and isinstance(child, torch.nn.Sequential)
                and len(child) == 4
                and isinstance(child[0], Snake)
                and isinstance(child[1], ChannelsLastConv)
                and child[1].mono
                and child[0].alpha.numel() == 96
                and child[0].alpha.is_contiguous()
            ):
                setattr(module, name, _MonoHead(*child))
            if isinstance(child, ResidualUnit) and len(child.block) == 4:
                first, conv, second, out = child.block
                if (
                    isinstance(first, Snake)
                    and isinstance(second, Snake)
                    and isinstance(conv, ChannelsLastConv)
                    and isinstance(out, ChannelsLastConv)
                    and conv.kwargs["stride"] == out.kwargs["stride"] == (1, 1)
                ):
                    setattr(
                        module,
                        name,
                        SnakeResidual(
                            child.block,
                            in_decoder=in_decoder,
                            decoder_fp16_accum=decoder_fp16_accum,
                        ),
                    )


def normalize_waveform(wav, rate, target):
    """Mono BS.1770 loudness with scalar gates and waveform-sized filter buffers."""
    import numpy as np
    import pyloudnorm

    data = wav.detach().cpu().numpy()
    filtered = np.pad(data, (0, max(0, rate // 2 - len(data))))
    for stage in pyloudnorm.Meter(rate)._filters.values():
        filtered = stage.apply_filter(filtered).astype(np.float32)
    step = rate // 10
    window = 4 * step
    blocks = []
    for i in range(0, len(filtered) - window + step, step):
        chunk = filtered[i : i + window]
        energy = float(np.dot(chunk, chunk)) / window
        if energy > 10 ** ((-70 + 0.691) / 10):
            blocks.append(energy)
    loudness = -70.0
    if blocks:
        threshold = sum(blocks) / len(blocks) * 0.1
        gated = [v for v in blocks if v > threshold]
        loudness = -0.691 + 10 * math.log10(sum(gated) / len(gated))
    gain = 10 ** ((target - loudness) / 20)
    peak = float(np.abs(data).max())
    if peak * gain > 1:
        gain = 1 / peak
    return wav * gain
