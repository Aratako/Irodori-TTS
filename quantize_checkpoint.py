#!/usr/bin/env python3
"""Quantize an exported Irodori model with TorchAO or calibrated MXFP8."""

from __future__ import annotations

import argparse
from pathlib import Path

from irodori_tts.quantization import torchao
from irodori_tts.quantization.export import export_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "input_checkpoint",
        type=Path,
        nargs="?",
        help="Source model .safetensors file. Omit for a codec-only MXFP8 export.",
    )
    parser.add_argument(
        "--quantization",
        choices=(*torchao.QUANTIZATION_CLI_CHOICES, "mxfp8"),
        default="int8-weight-only",
        help="Quantization scheme (default: int8-weight-only).",
    )
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument(
        "--output",
        type=Path,
        help="Single output path (default: <input>.<quantization>.safetensors).",
    )
    destination.add_argument(
        "--output-dir",
        type=Path,
        help="Write model.safetensors or codec.safetensors under DIR/<quantization>/.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Conversion device (auto, cpu, cuda or xpu). MXFP8 requires SM12x CUDA.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing output files.")

    ao = parser.add_argument_group("TorchAO")
    ao.add_argument(
        "--profile",
        choices=torchao.QUANTIZATION_PROFILES,
        help="Quantize transformer attention and MLP weights (core, default) "
        "or every compatible Linear (all-linear).",
    )
    ao.add_argument(
        "--int4-group-size",
        type=int,
        choices=torchao.INT4_GROUP_SIZES,
        help=f"Group size for int4-weight-only (default: {torchao.DEFAULT_INT4_GROUP_SIZE}).",
    )

    mx = parser.add_argument_group("MXFP8")
    mx.add_argument(
        "--codec-repo",
        type=Path,
        help="Full DACVAE weights.pth. Use --output-dir to export both model and codec.",
    )
    mx.add_argument("--scales", type=Path, help="Model smoothing scales.")
    mx.add_argument("--mxfp8-backbones", type=Path, help="Backbone calibration file.")
    text = mx.add_mutually_exclusive_group()
    text.add_argument(
        "--no-text-fit", action="store_true", help="Use projection calibration alone for text."
    )
    text.add_argument(
        "--mxfp8-text-checkpoint",
        type=Path,
        help="Reuse the reconstructed text backbone from a complete MXFP8 model.",
    )
    mx.add_argument("--w8a8-codec", type=Path, help="Decoder calibration file.")
    return parser.parse_args()


def main() -> None:
    export_checkpoint(**vars(parse_args()))


if __name__ == "__main__":
    main()
