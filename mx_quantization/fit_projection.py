"""Activation-aware block rounding for conditioning and synthesis projections."""

import torch
import torch.nn.functional as F

from irodori_tts.kernels.triton.sm12x.mxfp8 import pack

from .calibrate_backbones import fit
from .emulation import mx


def refine_mx8(weight, x, scale):
    # Normalize columns before damping so a few large channels cannot dominate
    # the least-squares update. Include the error from rounding activations.
    xq = mx(x, scale)
    length = xq.float().norm(dim=0).clamp_min(1e-5)
    z = (xq / length).half()
    gram = z.T @ z
    gram.diagonal().add_(0.2)
    cross = ((x / scale - xq) / length).half().T @ z
    target = weight * scale
    q = mx(target)
    offset = (target * length).half() @ cross
    diff = ((target - q) * length).half()
    # Update a full E8M0 group at a time, accepting each output channel
    # independently. Small moves can cross a rounding boundary on the next pass.
    for order in (range(0, x.size(1), 32), reversed(range(0, x.size(1), 32))):
        for start in order:
            j = slice(start, start + 32)
            g = gram[:, j].contiguous()
            grad = diff @ g + offset[:, j]
            trial = mx((q[:, j] + 0.75 * grad / length[j]).half())
            delta = ((trial - q[:, j]) * length[j]).half()
            improvement = (delta.float() * (2 * grad - delta @ g[j])).sum(1, True)
            q[:, j] = torch.where(improvement > 0, trial, q[:, j])
            diff[:, j] = ((target[:, j] - q[:, j]) * length[j]).half()
    return q


def fit_projection(weight, train, valid, precision):
    result, error = fit(weight, train, valid, precision)
    if precision == "mxfp8":
        scale = result["smooth"]
        q = refine_mx8(weight, train, scale)
        target = F.linear(valid, weight)
        y = F.linear(mx(valid, scale), q)
        score = (y - target).float().norm() / target.float().norm().clamp_min(1e-5)
        if score < error[1]:
            codes, scales = pack(q, for_export=True)
            result["codes"] = codes.view(torch.uint8)
            result["scales"] = scales.view(torch.uint8)
            error[1] = score
    if not error.isfinite().all():
        raise ValueError("Nonfinite projection calibration error")
    return result, error
