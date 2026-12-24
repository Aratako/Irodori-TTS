# Packing FP16 and BF16 weights

Run the commands from the repository root. The examples use a local v5 Small RF
`model.safetensors` with its `tokenizer/` directory and the full 48 kHz
Semantic-DACVAE-Japanese-32dim `weights.pth`. See the
[CUDA inference guide](inference.md#half-precision-inference) for kernel
requirements and autotuning. The TorchAO exporter is a separate workflow.

## Export

The exporter requires CUDA. Packing and loading the full DACVAE codec also
requires Triton. Use a fast decoder's `weights.pth` directly with `--codec-repo`
at inference time. Neither half-precision format requires calibration.

```powershell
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

```powershell
python gradio_app.py --checkpoint ../opt_weights/bf16/model.safetensors --codec-repo ../opt_weights/fp16/codec.safetensors --model-precision bf16 --codec-precision fp16
python profile_inference.py --packed-dir ../opt_weights --model-precision bf16 --codec-precision fp16
```

## TorchAO

Run `python quantize_checkpoint.py --help` for TorchAO weight-only profiles.
