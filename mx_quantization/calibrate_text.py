"""Reconstruct the complete quantized text backbone against FP16 conditioning."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from irodori_tts.checkpoint import (
    build_model,
    load_checkpoint,
    load_tokenizer,
    read_export_header,
    split_export_config,
)
from irodori_tts.devices import move_module
from irodori_tts.packed_weights import check_header
from irodori_tts.text_normalization import strip_annotation_tags
from irodori_tts.tokenizer import encode_strict

from .calibration import calibration_output, fingerprint
from .emulation import mx
from .packing import pack_embedding

PREFIX = "pretrained_text_backbone.backbone."
EMBED = "embeddings.tok_embeddings"


class TextFeatures(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.text_encoder
        self.norm = model.text_norm
        self.text = model.pretrained_text_backbone

    def forward(self, ids, mask):
        return self.norm(self.encoder(self.text, ids, mask))


def teacher(source, base):
    checkpoint = load_checkpoint(source)
    _, config, encoder = read_export_header(base)
    if (
        split_export_config(config)[0] != checkpoint.model_config
        or encoder != checkpoint.text_encoder_config
    ):
        raise ValueError("Base and teacher model configurations must match")
    model = build_model(checkpoint)
    tokenizer = load_tokenizer(source, model.cfg)
    features = TextFeatures(model).eval().requires_grad_(False)
    return move_module(features, device=torch.device("cuda"), dtype=torch.half), tokenizer


def samples(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["text"]
    if (
        not isinstance(rows, list)
        or len(rows) < 5
        or any(not isinstance(t, str) or not t.strip() for t in rows)
    ):
        raise ValueError("Expected at least five nonempty transcripts")
    return [t for i, t in enumerate(rows) if i % 5], rows[::5]


@torch.no_grad()
def fit_embedding(embedding, norm):
    """Exploit the adjacent LayerNorm's insensitivity to row shifts and rescaling."""
    table = []
    for w in embedding.weight.split(4096):
        target = norm(w).float()
        spread = w.float().std(1, keepdim=True)
        best = mx(w)
        loss = (norm(best).float() - target).square().sum(1, keepdim=True)
        for offset in (-0.2, -0.1, 0.0, 0.1, 0.2):
            shifted = w + offset * spread
            for i in range(8):
                q = mx((shifted * 2 ** (i / 8)).half())
                error = (norm(q).float() - target).square().sum(1, keepdim=True)
                best = torch.where(error < loss, q, best)
                loss = torch.minimum(error, loss)
        table.append(best)
    return torch.cat(table)


class _Input(torch.autograd.Function):
    """Use the exact rounded input and differentiate through channel scaling."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(x, scale)
        return mx(x, scale)

    @staticmethod
    def backward(ctx, grad):
        x, scale = ctx.saved_tensors
        dx = grad / scale
        ds = -(dx.float() * x).flatten(0, -2).sum(0) / scale
        return dx, ds


class ReconstructionLinear(nn.Module):
    def __init__(self, name, tensors):
        super().__init__()
        codes = tensors[name + ".codes"].cuda()
        n, k = codes.shape
        swizzled = tensors[name + ".scales"].cuda()
        tiles = swizzled.reshape(n // 128, k // 128, 32, 4, 4)
        scales = tiles.permute(0, 3, 2, 1, 4).reshape(n, k // 32)
        blocks = codes.view(torch.float8_e4m3fn).float().view(n, -1, 32)
        self.q = (blocks * (scales.float() - 127).exp2()[..., None]).flatten(1).half()
        self.initial = tensors[name + ".smooth"].cuda().float()
        self.delta = nn.Parameter(torch.zeros_like(self.initial))

    def scale(self):
        return (self.initial * (1 + self.delta.clamp(-0.15, 0.15))).half()

    def forward(self, x):
        return F.linear(_Input.apply(x, self.scale()), self.q)


class NormGain(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros_like(value, dtype=torch.float32))

    def forward(self, w):
        return (w * (1 + self.delta.clamp(-0.12, 0.12))).half()


def install(backbone, state, embedding):
    backbone.get_submodule(EMBED).weight.copy_(embedding)
    for name, layer in list(backbone.named_modules()):
        if isinstance(layer, nn.Linear):
            backbone.set_submodule(name, ReconstructionLinear(name, state))
        elif isinstance(layer, nn.LayerNorm) and layer.weight is not None:
            nn.utils.parametrize.register_parametrization(layer, "weight", NormGain(layer.weight))


@torch.no_grad()
def snapshot(backbone):
    result = {}
    for name, layer in backbone.named_modules():
        if isinstance(layer, ReconstructionLinear):
            result[name + ".smooth"] = layer.scale().cpu()
        elif isinstance(layer, nn.LayerNorm) and layer.weight is not None:
            result[name + ".weight"] = layer.weight.cpu()
    return result


@torch.no_grad()
def batches(features, tokenizer, rows, size):
    ids, mask = encode_strict(tokenizer, rows, 512, "text")
    order = mask.sum(1).argsort(stable=True)
    result = []
    for indices in order.split(size):
        active = mask[indices]
        width = int(active.sum(1).max())
        x, m = ids[indices, :width].cuda(), active[:, :width].cuda()
        result.append((x, m, features(x, m)))
    return result


@torch.no_grad()
def score(features, data):
    errors = []
    for group in data:
        loss = []
        for x, m, target in group:
            y = features(x, m)
            loss.append(
                torch.stack(((y.float() - target).square().sum(), target.float().square().sum()))
            )
        diff, energy = torch.stack(loss).sum(0)
        errors.append((diff / energy).sqrt())
    result = torch.stack(errors)
    if not result.isfinite().all():
        raise ArithmeticError("Nonfinite text validation error")
    return result


def reconstruct(features, train, valid, epochs, lr):
    params = [p for p in features.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs * len(train), eta_min=0.075 * lr
    )
    rng = torch.Generator().manual_seed(5080)
    best = score(features, valid)
    chosen = snapshot(features.text.backbone)
    print("Initial validation relative L2 (tagged, plain)", best.tolist(), flush=True)
    for epoch in range(epochs):
        for i in torch.randperm(len(train), generator=rng).tolist():
            x, m, target = train[i]
            optimizer.zero_grad(set_to_none=True)
            output = features(x, m)
            diff = (output.float() - target).square().sum((1, 2))
            energy = target.float().square().sum((1, 2)).clamp_min(1e-6)
            loss = (diff / energy).mean()
            (loss * 256).backward()
            torch.nn.utils.clip_grad_norm_(params, 4.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        current = score(features, valid)
        print("Epoch", epoch + 1, "validation relative L2", current.tolist(), flush=True)
        if current.mean() < best.mean():
            best = current
            chosen = snapshot(features.text.backbone)
    print("Selected", best.tolist(), flush=True)
    return chosen


def save_text_fit(state, source):
    """Persist the fitted MXFP8 text tensors independently of the donor model."""
    path = calibration_output("text", "mxfp8")
    tensors = {k: v for k, v in state.items() if k.startswith(PREFIX)}
    save_file(
        tensors, path, metadata={"checkpoint": fingerprint(source), "format": "mxfp8-text-v1"}
    )
    print("Saved", path)


def run(args):
    train, valid = samples(args.samples)
    features, tokenizer = teacher(args.checkpoint, args.base)
    backbone = features.text.backbone
    with safe_open(args.base, framework="pt") as f:
        check_header(f.metadata(), "model", torch.half, mx_precision="mxfp8")
        state = {k.removeprefix(PREFIX): f.get_tensor(k) for k in f.keys() if k.startswith(PREFIX)}
    embedding = fit_embedding(backbone.get_submodule(EMBED), backbone.embeddings.norm)
    codes, scales = pack_embedding(embedding, "mxfp8")
    state[EMBED + ".codes"] = codes.cpu()
    state[EMBED + ".scales"] = scales.cpu()

    plain = [strip_annotation_tags(t) for t in train]
    extended = [
        a + b
        for a, b in zip(train[::2], train[1::2], strict=False)
        if tokenizer.encode(a + b).numel() <= 512
    ]
    data = batches(features, tokenizer, train + plain + extended, 16)
    validation = [
        batches(features, tokenizer, rows, 16)
        for rows in (valid, [strip_annotation_tags(t) for t in valid])
    ]
    install(backbone, state, embedding)
    selected = reconstruct(features, data, validation, args.epochs, 0.0005)
    state.update(selected)
    save_text_fit({PREFIX + k: v.contiguous() for k, v in state.items()}, args.checkpoint)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("../Irodori-TTS-v5-Small/model.safetensors")
    )
    parser.add_argument("--base", type=Path, required=True, help="Complete MXFP8 model export")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
