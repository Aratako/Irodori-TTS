"""Calibrate and export packed conditioning projections and synthesis filters."""

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from irodori_tts.checkpoint import build_model, load_checkpoint, load_tokenizer
from irodori_tts.codec import DACVAECodec
from irodori_tts.devices import move_module
from irodori_tts.kernels.f16_dispatcher import latent_attention, project
from irodori_tts.kernels.triton.attention import phase
from irodori_tts.kernels.triton.norm import norm
from irodori_tts.layers import patch_sequence_with_mask
from irodori_tts.packed_weights import check_header, join_projections, projection_views
from irodori_tts.tokenizer import encode_strict

from . import calibrate_synthesis
from .fit_projection import fit_projection


def audio_examples(codec_path, audio_dir, ids):
    wanted = set(ids)
    paths = {p.stem: p for p in audio_dir.rglob("*.wav") if p.stem in wanted}
    missing = wanted - paths.keys()
    if missing:
        raise ValueError(
            f"Missing {len(missing)} calibration recordings in {audio_dir}, including {min(missing)}"
        )
    codec = DACVAECodec.load(str(codec_path), dtype=torch.half)
    return [codec.encode_file(paths[key]).squeeze(0) for key in ids]


def batch_for(tokenizer, samples, latents, start):
    batch = {}
    for name in ("text", "voice", "style"):
        rows = samples[name][start : start + len(latents)]
        if name != "text":
            rows = [f"{name.title()}: {row}" for row in rows]
        ids, mask = encode_strict(tokenizer, rows, 512, "conditioning calibration")
        batch[name + "_ids"] = ids.cuda()
        batch[name + "_mask"] = mask.cuda()
    x = torch.nn.utils.rnn.pad_sequence(latents, batch_first=True).cuda()
    lengths = torch.tensor([len(item) for item in latents], device=x.device)
    mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
    for key in ("prefix", "ref"):
        batch[key + "_latent"] = x
        batch[key + "_mask"] = mask
    return batch


def latent_inputs(encoder, x, mask):
    factors = phase(torch.arange(x.size(1), device=x.device), dtype=x.dtype)
    x = encoder.in_proj(x.masked_fill(~mask[..., None], 0)) / 6.0
    residual = None
    for index, block in enumerate(encoder.blocks):
        qkv, up = join_projections([block])[0]
        ln = block.attention_norm
        h = norm(x, ln.weight, ln.eps, residual=residual)
        if residual is None:
            residual = x
        y = latent_attention(F.linear(h, qkv), block.attention, factors, mask)
        yield index, "qkv", h[mask]
        yield index, "out", y[mask]
        ln = block.mlp_norm
        h = norm(block.attention.wo(y), ln.weight, ln.eps, residual=residual)
        yield index, "up", h[mask]
        pair = F.linear(h, up)
        a, b = pair.chunk(2, -1)
        yield index, "down", (F.silu(a) * b)[mask]
        x = project(pair, block.mlp.w2.weight, glu=True)


def collect(model, tokenizer, samples, latents):
    rows = {}
    for offset in range(0, len(latents), 8):
        batch = batch_for(tokenizer, samples, latents[offset : offset + 8], offset)
        cond = model.encode_conditions(batch)
        for name in ("text", "voice", "style", "speaker", "prefix"):
            values = getattr(cond, name)[getattr(cond, name + "_mask")]
            rows.setdefault(name, []).append(values)
        for name in ("speaker", "prefix"):
            encoder = getattr(model, name + "_encoder")
            patches = patch_sequence_with_mask(
                batch["ref_latent"], batch["ref_mask"], getattr(model.cfg, name + "_patch_size")
            )
            for index, op, values in latent_inputs(encoder, *patches):
                rows.setdefault((name, index, op), []).append(values)
        print("Collected", offset + len(batch["ref_latent"]), flush=True)
    return {key: torch.cat(vals) for key, vals in rows.items()}


def export(base, output, component, mode, inputs):
    if output.resolve() == base.resolve():
        raise ValueError("Choose an output directory separate from the base exports")
    target = output / mode
    target.mkdir(parents=True, exist_ok=True)
    folder = base / mode
    filename = component + ".safetensors"
    with safe_open(folder / filename, framework="pt") as f:
        metadata = f.metadata()
        check_header(metadata, component, torch.half, mx_precision=mode)
        state = {key: f.get_tensor(key) for key in f.keys()}
    if component == "codec":
        calibrate_synthesis.pack_synthesis(state, inputs, mode)
        metadata["decoder_output"] = "mono"
    else:
        pack_conditioning(state, inputs, mode)
    save_file(state, target / filename, metadata=metadata)
    if component == "model" and (folder / "tokenizer").is_dir():
        shutil.copytree(folder / "tokenizer", target / "tokenizer", dirs_exist_ok=True)
    print(target / filename, (target / filename).stat().st_size / 2**20, "MiB", flush=True)


def pack_conditioning(state, inputs, precision):
    def store(key, weight, input_key, mode):
        def padded(split):
            x = split[input_key]
            return F.pad(x, (0, weight.size(1) - x.size(1))) if x.size(1) != weight.size(1) else x

        train, valid = map(padded, inputs)
        packed, error = fit_projection(weight.contiguous(), train, valid, mode)
        print(key, mode, error.tolist(), flush=True)
        for suffix, value in packed.items():
            state[key + "." + suffix] = value.cpu().contiguous()

    blocks = sum(key.endswith(".attention.wk_text.weight") for key in state)
    if not blocks:
        raise ValueError("Expected dense context projections")
    for role in ("text", "speaker", "voice", "style", "latent"):
        weights = [
            state.pop(f"blocks.{i}.attention.{op}_{role}.weight")
            for op in ("wk", "wv")
            for i in range(blocks)
        ]
        store(
            "context_kv." + role,
            torch.cat(weights).cuda(),
            "prefix" if role == "latent" else role,
            "mxfp8",
        )

    for name in ("speaker", "prefix"):
        prefix = name + "_encoder.blocks."
        count = sum(k.startswith(prefix) and k.endswith("attention.wq.weight") for k in state)
        # Early speaker blocks amplify rounding errors in later reference tokens.
        for i in range(3 if name == "speaker" else 0, count):
            path = prefix + str(i) + "."

            def take(op, path=path):
                return state.pop(path + op + ".weight").cuda()

            qkv = torch.cat([take("attention." + op) for op in ("wq", "wk", "wv", "gate")])
            w1, w3 = take("mlp.w1"), take("mlp.w3")
            pad = -len(w1) % 128
            up = torch.cat([F.pad(w, (0, 0, 0, pad)) for w in (w1, w3)])
            down = F.pad(take("mlp.w2"), (0, pad))
            for op, w in (("qkv", qkv), ("out", take("attention.wo")), ("up", up), ("down", down)):
                store(path + op, w, (name, i, op), precision)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("../calibration/staging"))
    parser.add_argument("--fp16-dir", type=Path, help="Teacher directory (default: BASE/fp16)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument(
        "--precision", choices=("mxfp8", "w4a8"), nargs="+", default=["mxfp8", "w4a8"]
    )
    parser.add_argument("--component", choices=("model", "codec", "both"), default="both")
    args = parser.parse_args()
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    fp16 = args.fp16_dir or args.base / "fp16"
    count = 24 if args.component == "codec" else 96
    if len(samples["id"]) < count or (
        args.component != "codec"
        and any(len(samples[key]) < count for key in ("text", "style", "voice"))
    ):
        parser.error(f"Expected at least {count} calibration examples")
    latents = audio_examples(fp16 / "codec.safetensors", args.audio, samples["id"][:count])
    if args.component != "model":
        codec = DACVAECodec.load(str(fp16 / "codec.safetensors"), dtype=torch.half)
        inputs = [
            calibrate_synthesis.collect(codec, split) for split in (latents[:20], latents[20:24])
        ]
        del codec
        for mode in args.precision:
            export(args.base, args.output, "codec", mode, inputs)
    if args.component != "codec":
        path = fp16 / "model.safetensors"
        device = torch.device("cuda")
        checkpoint, _ = projection_views(load_checkpoint(path), device, torch.half)
        model = move_module(build_model(checkpoint), device=device, dtype=torch.half).eval()
        tokenizer = load_tokenizer(path, model.cfg)
        inputs = []
        for split in (slice(0, 80), slice(80, 96)):
            rows = {k: samples[k][split] for k in ("text", "voice", "style")}
            inputs.append(collect(model, tokenizer, rows, latents[split]))
        del model
        for mode in args.precision:
            export(args.base, args.output, "model", mode, inputs)


if __name__ == "__main__":
    main()
