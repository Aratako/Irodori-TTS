# Offline calibration for Irodori v5 Small

To use existing checkpoints, follow the [packed inference guide](../../../docs/packed_weights.md).
Only the export machine needs the source weights, prompts, recordings and calibration files.

Run from the repository root in a CUDA 13 environment with PyTorch, Triton,
CuTe DSL and apache-tvm-ffi on SM12x. The default sources are
`../Irodori-TTS-v5-Small/model.safetensors` and
`../Semantic-DACVAE-Japanese-32dim/weights.pth`. Use the full DACVAE decoder.
The scripts write calibration artifacts to `../calibration`. Use a separate
working directory for a new checkpoint or dataset to preserve prior fits.
The exporter checks source fingerprints.

## Fit projections and backbones

The model and residual convolution fits collect FP16 activations from
synthesized speech. Pass `--ref-wav` to include reference conditioning.
MXFP8 stores E4M3 codes with one E8M0 scale per group of 32 values.

For the text and caption backbones, provide a UTF-8 JSON object with
parallel lists named `text`, `voice` and `style`. Each list contains
nonempty strings. Include tagged and untagged Japanese prompts.
The final conditioning pass also reads an `id` list of matching WAV
filenames without extensions. It needs 96 rows with distinct recording
IDs for model calibration and uses the first 24 for synthesis.

```bash
samples=../dataset/jsut_calibration/calibration.json
model=../Irodori-TTS-v5-Small/model.safetensors
python -m irodori_tts.quantization.mx.calibrate_mxfp8
python -m irodori_tts.quantization.mx.calibrate_w8a8
python -m irodori_tts.quantization.mx.calibrate_backbones --samples "$samples"
```

## Reconstruct text conditioning

Fit the text backbone against the FP16 teacher using the initial MXFP8 export.

```bash
python quantize_checkpoint.py "$model" --quantization mxfp8 \
  --output-dir ../calibration/initial --no-text-fit
python -m irodori_tts.quantization.mx.calibrate_text --samples "$samples" \
  --base ../calibration/initial/mxfp8/model.safetensors
```

## Export compact weights

If matching calibration artifacts already exist, start here. The first export
provides the FP16 teacher. The staging exports keep dense conditioning
projections and synthesis filters so the final fit can use their weights.
The last command writes the deployable pair into the `mxfp8` subdirectory.
Choose a fresh output directory.

```bash
python pack_weights.py --precision fp16 --output-dir ../calibration/staging
python quantize_checkpoint.py ../Irodori-TTS-v5-Small/model.safetensors \
  --quantization mxfp8 --codec-repo ../Semantic-DACVAE-Japanese-32dim/weights.pth \
  --output-dir ../calibration/staging
python -m irodori_tts.quantization.mx.calibrate_conditioning \
  --base ../calibration/staging --samples ../dataset/jsut_calibration/calibration.json \
  --audio ../dataset/jsut_ver1.1 --output ../compact_weights
```

To export only the model, omit `--codec-repo`. For just the codec, omit the
positional model path. Select `--component model` or `--component codec` on
the final conditioning command to match. Keep the FP16 codec for either
fit because it encodes the reference audio.

Keep each model's tokenizer directory beside its safetensors file.
The compact model uses MXFP8 for context K/V and keeps
the first three speaker blocks in FP16. The codec retains the higher-precision
window means and omits unused output branches.
