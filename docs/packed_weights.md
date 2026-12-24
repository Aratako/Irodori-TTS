# Packed inference weights

Run the commands from the repository root. The examples use a local v5 Small RF
`model.safetensors` with its `tokenizer/` directory and the full 48 kHz
Semantic-DACVAE-Japanese-32dim `weights.pth`. See the
[CUDA inference guide](inference.md#half-precision-inference) for kernel
requirements and autotuning. The TorchAO exporter is a separate workflow.

## Export FP16 and BF16

The exporter requires CUDA. Packing and loading the full DACVAE codec also
requires Triton. Use a fast decoder's `weights.pth` directly with `--codec-repo`
at inference time. Neither half-precision format requires calibration.

```bash
python pack_weights.py --precision fp16 bf16 --output-dir ../opt_weights
```

To export one precision, use `--precision fp16` (default) or `--precision bf16`.
Use `--component model` or `--component codec` for an independent export.
Override the input paths with `--checkpoint` and `--codec-repo`. Use
`--device cuda:1` to select the second GPU. Use a fresh output
directory for each checkpoint pair. Exporting to an existing directory replaces
the selected files.

The exporter creates one directory per requested precision (`fp16/` or `bf16/`).
Each full export contains `model.safetensors`, a copy of the bundled `tokenizer/`
when available and `codec.safetensors`. Each file includes its configuration
and weights in the selected precision.
The model file stores fused projections once.
The codec contains both the encoder and decoder. Inference reads these files
directly and needs no calibration files or original weights. If the original
checkpoint had no bundled tokenizer, the configured tokenizer must be available.

## Load and verify

Match each flag to the precision of its file. For example, use the BF16 model
with the FP16 codec. The profiler resolves both files under `--packed-dir`.

```bash
python gradio_app.py --checkpoint ../opt_weights/bf16/model.safetensors --codec-repo ../opt_weights/fp16/codec.safetensors --model-precision bf16 --codec-precision fp16
python profile_inference.py --packed-dir ../opt_weights --model-precision bf16 --codec-precision fp16
```

## TorchAO

Run `python quantize_checkpoint.py --help` for TorchAO weight-only profiles.

## MXFP8 and W4A8

Use [offline calibration and export](../mx_quantization/README.md) or
start from complete packed files. Both formats require an SM12x GPU and
Triton. Install CUDA 13, CuTe DSL and apache-tvm-ffi for the mixed FP4/FP8
kernels. MXFP8 can also use PyTorch's block-scaled `scaled_mm` where available.
The runtime reads packed operands and scales directly. The original FP32
files cannot be used with these precision flags.

```bash
python gradio_app.py --checkpoint ../opt_weights/w4a8/model.safetensors \
  --codec-repo ../opt_weights/mxfp8/codec.safetensors \
  --model-precision w4a8 --codec-precision mxfp8 --attention-precision int8
```

Keep CUDA graphs and context K/V caching enabled for a packed MX model.
LoRA updates to an MX model and low-VRAM offloading of MX weights are
unsupported. A dense model can also use a packed MX codec.

### Gradio source list

Pass `--model-sources ../model_sources.json` to index several local files.
Paths are relative to the JSON file. Each source can supply a model, a
codec or both. The two selectors are independent. Gradio reads the headers
to determine available precisions and filters them by device. Give multiple
files of the same component and precision distinct source names.

```json
{
  "v5 Small": {
    "model": ["opt_weights/mxfp8/model.safetensors", "opt_weights/w4a8/model.safetensors"],
    "codec": ["opt_weights/fp16/codec.safetensors", "opt_weights/w4a8/codec.safetensors"]
  },
  "Fast decoder": {
    "codec": "Semantic-DACVAE-Japanese-32dim-Fast-Decoder/weights.pth"
  }
}
```
