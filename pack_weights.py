"""Pack model and codec weights for FP16 or BF16 inference on CUDA."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from irodori_tts.checkpoint import (
    build_model,
    copy_bundled_tokenizer,
    load_checkpoint,
    read_safetensors_metadata,
)
from irodori_tts.codec import FAST_DECODER_FORMAT, DACVAECodec
from irodori_tts.devices import move_module, supports_triton_kernels
from irodori_tts.packed_weights import FORMAT, PACKED_DTYPES, PREFIX, PROJECTIONS
from irodori_tts.quantization.torchao import QUANTIZATION_METADATA_KEY


def _store(state, key, value):
    if value is None:
        return
    state[key] = value.detach().to("cpu", copy=True).contiguous()


def _save(path, precision, component, state, metadata):
    metadata.update(irodori_format=FORMAT, component=component, precision=precision)
    save_file(state, str(path), metadata=metadata)
    print(f"Saved {path} ({path.stat().st_size / 2**20:.1f} MiB)")


def export_model(source, output, precision, device):
    metadata = read_safetensors_metadata(source)
    if "irodori_format" in metadata or QUANTIZATION_METADATA_KEY in metadata:
        raise ValueError("Export from an unquantized v5 Small safetensors checkpoint")
    model = move_module(
        build_model(load_checkpoint(source)), device=device, dtype=PACKED_DTYPES[precision]
    ).eval()
    state = {}
    skip = {f"blocks.{i}.{name}.weight" for i in range(len(model.blocks)) for name in PROJECTIONS}
    for name, tensor in model.state_dict().items():
        if name not in skip:
            _store(state, name, tensor)
    for i, block in enumerate(model.blocks):
        a, m = block.attention, block.mlp
        qkv = torch.cat([p.weight for p in (a.wq, a.wk, a.wv, a.gate)])
        layer = (qkv, a.wo.weight, torch.cat((m.w1.weight, m.w3.weight)), m.w2.weight)
        for j, weight in enumerate(layer):
            key = f"{PREFIX}{i}.{j}."
            _store(state, key + "weight", weight)
    _save(output, precision, "model", state, metadata)
    copy_bundled_tokenizer(source, output)


def export_codec(source, output, precision, device):
    if not supports_triton_kernels(device):
        raise RuntimeError("Exporting a packed codec requires compatible Triton kernels.")
    payload = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    if payload.get("format") == FAST_DECODER_FORMAT:
        raise ValueError(
            "Use the fast decoder weights.pth directly. Only full DACVAE codecs support packing."
        )
    kwargs = payload["metadata"]["kwargs"]
    del payload
    codec = DACVAECodec.load(
        repo_id=str(source), device=str(device), dtype=PACKED_DTYPES[precision]
    )
    state = {}
    for name, tensor in codec.model.state_dict().items():
        _store(state, name, tensor)
    _save(output, precision, "codec", state, {"kwargs": json.dumps(kwargs)})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("../Irodori-TTS-v5-Small/model.safetensors")
    )
    parser.add_argument(
        "--codec-repo", type=Path, default=Path("../Semantic-DACVAE-Japanese-32dim/weights.pth")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=tuple(PACKED_DTYPES), nargs="+", default=("fp16",))
    parser.add_argument("--component", choices=("model", "codec", "both"), default="both")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or torch.version.cuda is None or not torch.cuda.is_available():
        parser.error("Packing weights requires a CUDA device.")
    for precision in args.precision:
        folder = args.output_dir / precision
        folder.mkdir(parents=True, exist_ok=True)
        for component, source, export in (
            ("model", args.checkpoint, export_model),
            ("codec", args.codec_repo, export_codec),
        ):
            if args.component in (component, "both"):
                path = folder / f"{component}.safetensors"
                if path.resolve() == source.resolve():
                    raise ValueError(f"Refusing to overwrite source {source}")
                with torch.cuda.device(device):
                    export(source, path, precision, device)


if __name__ == "__main__":
    main()
