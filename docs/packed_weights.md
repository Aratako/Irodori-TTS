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

Enter local files in Gradio’s **Checkpoint** and **Codec** fields. Gradio reads each
packed file’s header and locks its precision independently. For ordinary checkpoints,
choose a precision supported by the selected device.

The profiler resolves both files under `--packed-dir`. Match its precision flags to
the files you want to load. These examples use the BF16 model with the FP16 codec.

```bash
python gradio_app.py --checkpoint ../opt_weights/bf16/model.safetensors --codec-repo ../opt_weights/fp16/codec.safetensors
python profile_inference.py --packed-dir ../opt_weights --model-precision bf16 --codec-precision fp16
```

## TorchAO

Run `python quantize_checkpoint.py --help` for TorchAO weight-only profiles.

## MXFP8

Use complete packed files or [calibrate and export them with `quantize_checkpoint.py --quantization mxfp8`](../irodori_tts/quantization/mx/README.md).
MXFP8 requires an NVIDIA Blackwell GPU (SM10x or SM12x) and Triton.
Install CUDA 13, [CuTe DSL and apache-tvm-ffi](inference.md#cute-dsl)
unless your PyTorch build supports MXFP8 with `torch.nn.functional.scaled_mm`.

```bash
python gradio_app.py --checkpoint ../opt_weights/mxfp8/model.safetensors \
  --codec-repo ../opt_weights/mxfp8/codec.safetensors
```

For `infer.py`, set `--model-precision mxfp8` or `--codec-precision mxfp8`
for each MXFP8 file. Keep CUDA graphs and context K/V caching enabled for
an MXFP8 model. MXFP8 weights must stay on the GPU. The MXFP8 model does
not support LoRA updates.
