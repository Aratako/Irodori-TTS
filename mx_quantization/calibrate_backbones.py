"""Fit the ModernBERT projections on transcript and caption activations separately."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from irodori_tts.checkpoint import load_tokenizer
from irodori_tts.kernels.triton.sm12x.mxfp8 import pack
from irodori_tts.mx_weights import backbone_precision
from irodori_tts.tokenizer import encode_strict
from irodori_tts.velocity_graphs import _modernbert

from .calibrate_mxfp4 import quant, refine
from .calibrate_mxfp8 import smooth_mx
from .calibration import calibration_output, fingerprint, source_model
from .emulation import mx
from .packing import runtime_tensors


def collect(backbone, tokenizer, samples, device):
    ids, mask = encode_strict(tokenizer, samples, 512, "calibration")
    ids, mask = ids.to(device), mask.to(device)
    valid = mask.flatten().nonzero().flatten()
    inputs = {}

    def record(layer, args):
        x = args[0].flatten(0, 1)
        inputs[layer] = x.index_select(0, valid)

    with ExitStack() as hooks:
        for layer in backbone.modules():
            if isinstance(layer, torch.nn.Linear):
                hooks.enter_context(layer.register_forward_pre_hook(record))
        _modernbert(backbone, ids, mask, paged=False, dense=True)
    return inputs


def fit(w, x, valid, precision):
    # Compare each transform with plain rounding on unseen token sequences.
    target = F.linear(valid, w)
    one = w.new_ones(w.size(1))

    def loss(q, smooth):
        activations = mx(valid, smooth)
        return (F.linear(activations, q) - target).float().norm()

    if precision == "mxfp8":
        q = mx(w)
        best = baseline = loss(q, one)
        scale = one
        adjusted, smooth = smooth_mx(w, x)
        score = loss(mx(adjusted), smooth)
        if score < best:
            best, scale = score, smooth
        codes, scales = pack(w * scale, for_export=True)
        result = {
            "codes": codes.view(torch.uint8),
            "scales": scales.view(torch.uint8),
            "smooth": scale,
        }
    else:
        q = quant(w)
        best = baseline = loss(q, one)
        scale = one
        wn = w.float().norm(dim=0).clamp_min(1e-5)
        xn = x.float().norm(dim=0).clamp_min(1e-5)
        smooth = ((xn / xn.mean()) / (wn / wn.mean())).clamp(0.125, 8.0).sqrt().half()
        for s in (one, smooth):
            for proposal in refine(w, x, s, polish=True):
                score = loss(proposal, s)
                if score < best:
                    best, scale, q = score, s, proposal
        result = runtime_tensors(q, scale)
    denominator = target.float().norm().clamp_min(1e-5)
    return result, torch.stack((baseline, best)) / denominator


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("../Irodori-TTS-v5-Small/model.safetensors")
    )
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--precision", choices=("mxfp8", "w4a8"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = calibration_output("backbones", args.precision, args.output)
    if args.caption_reference is not None and path.resolve() == args.caption_reference.resolve():
        parser.error("Choose an --output different from --caption-reference")
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    for field in ("text", "voice", "style"):
        rows = samples[field]
        if (
            not isinstance(rows, list)
            or len(rows) < 5
            or not all(isinstance(t, str) and t.strip() for t in rows)
        ):
            raise ValueError(f"Expected at least five nonempty {field} strings")
    captions = [f"{kind.title()}: {t}" for kind in ("voice", "style") for t in samples[kind]]
    device = torch.device("cuda")
    model, _ = source_model(args.checkpoint, device)
    tokenizer = load_tokenizer(args.checkpoint, model.cfg)
    state = {}
    for kind, rows in (("text", samples["text"]), ("caption", captions)):
        prefix = f"pretrained_{kind}_backbone.backbone"
        backbone = model.get_submodule(prefix)
        train = collect(backbone, tokenizer, [t for i, t in enumerate(rows) if i % 5], device)
        valid = collect(backbone, tokenizer, rows[::5], device)
        scores = []
        for name, layer in backbone.named_modules():
            if not isinstance(layer, torch.nn.Linear):
                continue
            mode = backbone_precision(kind, name, args.precision)
            result, score = fit(layer.weight, train[layer], valid[layer], mode)
            if not score.isfinite().all():
                raise ArithmeticError(f"Nonfinite projection error in {prefix}.{name}")
            scores.append(score)
            for key, value in result.items():
                state[f"{prefix}.{name}.{key}"] = value.cpu().contiguous()
        print(
            kind,
            len(scores),
            "projections, mean validation relative L2 (plain, fitted)",
            torch.stack(scores).mean(0).tolist(),
            flush=True,
        )
        del train, valid
    save_file(
        state,
        path,
        metadata={
            "checkpoint": fingerprint(args.checkpoint),
            "format": f"{args.precision}-backbones-v1",
        },
    )
    print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
