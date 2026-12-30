"""Device-specific MXFP8 activation packing and projection dispatch."""

import torch
import torch.nn.functional as F

from ..devices import has_mx_cute, has_scaled_mm
from . import require_sm12x
from .mx_layout import smoothing
from .triton.blackwell.mxfp8 import pack
from .tuning.autotune import ProjectionTrial, dispatch

_HAS_SCALED_MM = has_scaled_mm()


def sm12x_project(a, w, sa, sw, param):
    from .cutedsl.sm12x.b12x import gemm

    result = gemm(a, w, sa, sw, param[0] if len(param) == 1 else param)
    if result.ndim == 2:
        return result
    from .triton.sm12x.projection import combine

    return combine(result)


def activation(x, weight, glu=False, gate=None, *, paired=False):
    if isinstance(x, tuple):
        a, sa, shape = x
    else:
        smooth = smoothing(weight, x.size(-1) // (2 if glu else 1))
        if (
            glu
            and gate is None
            and has_mx_cute()
            and torch.cuda.get_device_capability(x.device)[0] == 12
            and smooth is not None
            and smooth.shape == (3680,)
            and x.size(-1) == 7360
            and x.dtype == smooth.dtype == torch.half
            and x.is_contiguous()
            and smooth.is_contiguous()
            and x.data_ptr() % 16 == smooth.data_ptr() % 16 == 0
        ):
            from .cutedsl.sm12x.swiglu import pack as cute_pack

            def pack_glu(choice):
                threads = choice[1][0] if choice[1] else 0
                if threads:
                    return cute_pack(x, smooth, threads, paired)
                return pack(x, glu=True, smooth=smooth, paired=paired)

            a, sa = dispatch(
                x,
                ("mx_swiglu", x.numel() // 7360),
                (("triton", ()), ("cutedsl", (64,)), ("cutedsl", (128,))),
                pack_glu,
            )
        else:
            a, sa = pack(x, glu, gate, smooth, paired=paired)
        shape = x.shape
    return a, sa, shape


def project(x, weight, glu=False, gate=None):
    a, sa, shape = activation(x, weight, glu, gate)
    w, sw = weight[:2]

    def run(choice, operands=(w, sw)):
        w, sw = operands
        if choice[0] == "cutedsl":
            return tiled(a, w, sa, sw, choice[1])
        block = F.ScalingType.BlockWise1x32
        layout = F.SwizzleType.SWIZZLE_32_4_4
        return F.scaled_mm(a, w.T, sa, block, sw, block, layout, layout, output_dtype=torch.float16)

    if has_mx_cute():
        major = torch.cuda.get_device_capability(a.device)[0]
        dims = (a.size(0), *w.shape)
        if major == 10:
            from .cutedsl.sm10x.mx import CANDIDATES as choices
            from .cutedsl.sm10x.mx import gemm as tiled
        elif major == 12:
            from .cutedsl.sm12x.b12x import candidates

            tiled = sm12x_project
            choices = candidates(*dims)
            if _HAS_SCALED_MM:
                choices = (("torch", ()),) + choices
        else:
            raise ValueError("MXFP8 projections require SM10x or SM12x")
        y = dispatch(
            a,
            ("mxfp8", *dims),
            choices,
            run,
            trial=ProjectionTrial(run, (w, sw), dims[0]),
        )
    elif _HAS_SCALED_MM:
        y = run(("torch", ()))
    else:
        raise RuntimeError("MXFP8 needs torch.nn.functional.scaled_mm or CUDA 13 with CuTe DSL")
    return y[: shape[:-1].numel()].view(*shape[:-1], -1)


def gate_up(h, up, down, smooth):
    """Emit a packed down-projection input without materializing gate/up on SM10x."""
    a, sa, shape = activation(h, up)
    operands = up[:2]
    if torch.cuda.get_device_capability(a.device)[0] == 10:
        from .cutedsl.sm10x.mx import swiglu

        y, sy = swiglu(a, operands[0], sa, operands[1], smooth)
        return y, sy, shape

    require_sm12x(a.device)

    def run(choice, pair=operands):
        if choice[0] == "cutedsl":
            from .cutedsl.sm12x.b12x import swiglu

            return swiglu(a, pair[0], sa, pair[1], smooth)
        x = project((a, sa, shape), pair)
        return activation(x, down, glu=True, paired=True)[:2]

    m = a.size(0)
    y, sy = dispatch(
        a,
        ("mx_mlp", m),
        (("gemm", ()), ("cutedsl", ())),
        run,
        trial=ProjectionTrial(run, operands, m),
    )
    return y, sy, shape
