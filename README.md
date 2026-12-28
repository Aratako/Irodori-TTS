# Irodori-TTS

[![arXiv](https://img.shields.io/badge/arXiv-2612.20156-b31b1b.svg)](https://arxiv.org/abs/2612.20156)
[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)
[![Demo](https://img.shields.io/badge/Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/Aratako/Irodori-TTS-v5-Small-Demo)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Training and inference code for **Irodori-TTS v5**, a Flow Matching-based Text-to-Speech
model. The architecture and training design largely follow
[Echo-TTS](https://jordandarefsky.com/blog/2025/echo/): a Rectified Flow Diffusion
Transformer (RF-DiT) generates continuous [DACVAE](https://github.com/facebookresearch/dacvae)
latents, which a codec decodes to a waveform.

This repository supports **v5 only**. For earlier models see
[Previous versions](#previous-versions).

The released weights are at
[Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small).

For an OpenAI-compatible inference API server, see
[Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server).
For continuous batching on NVIDIA GPUs, see [Serving with SGLang-Omni](#serving-with-sglang-omni).

## Features

- **Voice from a caption**: describe the speaker in words (a *Voice caption*); the model
  conditions the voice on the description, without any audio.
- **Voice cloning**: give *reference audio* of a speaker instead. One or more clips can be
  concatenated.
- **Style caption**: describe the delivery (emotion, pace, manner) in words. It can be
  combined with either way of choosing the voice.
- **Inline tags**: annotate the text itself. `[...]` holds a free-form description such as
  `[soft breathy giggle]`; seven scoped tags (`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`,
  `<stress>`, `<forceful>`, each with a closing tag) apply to the span they enclose.
- **Continuation**: generate the audio that follows an existing recording, given the
  recording and its transcript.
- **Automatic duration**: a Duration Predictor estimates the length of the output from the
  text and the conditions; it can be scaled or overridden.
- **Long text** — synthesize up to 60 seconds per pass and automatically join longer readings.
- **MeanFlow**: a distilled variant of the model generates in a few sampling steps.
- **Fine-tuning**: full fine-tuning, LoRA adapters (PEFT), and Speaker Inversion, which
  learns a reusable speaker embedding for one voice.
- **Quantization**: INT8, INT4 and FP8 variants of a checkpoint through torchao.
- **Watermarking**: generated audio is watermarked with
  [SilentCipher](https://github.com/sony/silentcipher) when it is available.
- **Interfaces**: command line, Gradio web UI, a Python API, and checkpoints loaded directly
  from the Hugging Face Hub.

## Model

A v5 model has five conditions, each optional: the text, a speaker reference, a Voice
caption, a Style caption, and the preceding audio of a continuation.

1. **Text encoder**: a pretrained ModernBERT backbone, trained further with the model, and a
   projector. The scoped tags are control tokens added to its vocabulary.
2. **Caption encoder**: a second, independent ModernBERT backbone that encodes the Voice
   caption and the Style caption separately, each with its own projector.
3. **Speaker reference encoder**: a Transformer over patched reference latents.
4. **Prefix encoder**: a Transformer of the same design over the preceding audio of a
   continuation.
5. **Diffusion Transformer**: joint-attention blocks with separate key/value projections
   per condition, low-rank AdaLN timestep conditioning, half-RoPE, and SwiGLU MLPs.
6. **Duration Predictor**: a tag-aware predictor of the output length.

Audio is represented by the 32-dimensional latents of
[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
at 25 frames per second, decoded to a 48 kHz waveform. A smaller decoder for the same
latents writes 24 kHz audio; see [Fast decoder](docs/inference.md#fast-decoder).

See [docs/architecture.md](docs/architecture.md) for the full description.

## Installation

Python 3.12 or newer is required; the repository's `.python-version` selects Python 3.12.
Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Aratako/Irodori-TTS.git
cd Irodori-TTS
uv sync --extra cu128  # NVIDIA CUDA 12.8 (Linux/Windows)
```

Select the PyTorch backend with one of the extras:

```bash
# NVIDIA CUDA 12.8 on Linux/Windows
uv sync --extra cu128

# NVIDIA CUDA 13.2 on Linux/Windows, including PyTorch FlashAttention 2 on Windows
uv sync --extra cu132

# AMD ROCm on Linux/WSL
uv sync --extra rocm

# Intel XPU on Linux/Windows
uv sync --extra xpu

# CPU-only, or CPU/MPS on Apple Silicon with macOS 14 or later
uv sync --extra cpu
```

The backend extras are mutually exclusive. `cu128` and `cu132` use the matching PyTorch CUDA indexes, `rocm`
the PyTorch ROCm index on Linux, and `xpu` the PyTorch XPU index on Linux/Windows.
Add `--extra dev` to install `ruff`.

The `cpu` extra uses PyTorch 2.10 from the CPU index on Linux/Windows. On macOS it uses
PyTorch 2.14.1 from PyPI to avoid [background noise on MPS](https://github.com/Aratako/Irodori-TTS/issues/84)
and keep MPS support on macOS 14. After updating the repository, run `uv sync --extra cpu`
again to update an existing installation.

After syncing with a backend extra, run the commands below with `uv run --no-sync ...`, so
that the environment is not re-synced without the selected backend.

For [CUDA graph inference](docs/inference.md#cuda-graphs) on Windows x64 with an
Ampere or newer GPU and a compatible driver, use `cu132` (PyTorch 2.15).
The `cu128` extra uses PyTorch 2.10.

The `rocm` extra includes `pytorch-triton-rocm` because `triton-rocm` alone does not provide
`triton.language` for the `transformers` to `torch._dynamo` import path.

## Quick start

### Command line

A voice from a caption, with a style:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --voice-caption "落ち着いた低めの声の男性" \
  --style-caption "穏やかに、ゆっくりと話す" \
  --output-wav outputs/sample.wav
```

On CUDA, add `--model-precision fp16 --codec-precision fp16` to the command
above or to `gradio_app.py` for [half-precision inference](docs/inference.md#half-precision-inference).
You can also select `bf16` for either component. Both settings default to FP32.
Use the published checkpoints directly or
[export packed FP16 or BF16 weights](docs/packed_weights.md).

A cloned voice from reference audio:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_clone.wav
```

`--hf-checkpoint` downloads `model.safetensors` and its tokenizer from the Hugging Face Hub.
The first run also downloads two models that are not part of a checkpoint: the codec
(`weights.pth` from the repository named by `--codec-repo`, by default
`Aratako/Semantic-DACVAE-Japanese-32dim`) and the SilentCipher watermark model (from
`sony/silentcipher`). All of them are stored in the Hugging Face cache. Without the
watermark model the audio is still generated and a warning says that it is not watermarked;
the checkpoint and the codec are required. The output length is predicted automatically.

### Gradio web UI

```bash
uv run --no-sync python gradio_app.py --server-name 0.0.0.0 --server-port 7860
```

Open `http://localhost:7860`. The page loads `Aratako/Irodori-TTS-v5-Small` by default
(`--checkpoint` selects another repository or a local file) and exposes the same settings
as the command line, with tag buttons and tag suggestions for the text and inputs for continuation, LoRA
adapters and Speaker Inversion embeddings.

### Serving with SGLang-Omni

[SGLang-Omni](https://github.com/sgl-project/sglang-omni) loads the v5 Small and Small-MF
checkpoints directly. On Linux with an NVIDIA GPU, follow the
[CUDA prerequisites](https://github.com/sgl-project/sglang-omni/blob/main/docs/get_started/installation.md#pip--uv)
and install SGLang-Omni from source in a separate environment with `uv`.

```bash
git clone --depth 1 https://github.com/sgl-project/sglang-omni.git
cd sglang-omni
uv venv --python 3.12
source .venv/bin/activate
uv pip install --prerelease=allow -e .
```

Start the server with one checkpoint. For MeanFlow, replace the model path with
`Aratako/Irodori-TTS-v5-Small-MF`.

```bash
sgl-omni serve --model-path Aratako/Irodori-TTS-v5-Small --host 127.0.0.1 --port 8000
```

The first launch downloads the checkpoint and the fast decoder. In another terminal,
wait for `curl -fsS http://127.0.0.1:8000/health` to report `"status":"healthy"`.
The same request works with either checkpoint and saves a 24 kHz WAV.

```bash
curl -fsS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "こんにちは、私はAIです。これは音声合成のテストです。",
    "instructions": "穏やかに、ゆっくりと話す",
    "response_format": "wav",
    "seed": 1234
  }' --output speech.wav
```

`instructions` sets the Style caption. SGLang-Omni uses 24 RF steps or 4 MeanFlow
steps by default and does not apply the SilentCipher watermark. See the
[Irodori-TTS cookbook](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/irodori_tts.md)
for reference audio, Voice captions (RF only) and the 40-step RF schedule.

## Inference

This section shows what the model can be asked to do. The
[inference and control guide](docs/inference.md) explains how to write tags and captions,
how to choose reference audio and how to adjust the guidance; every option is described in
[docs/parameters.md](docs/parameters.md#inference-runtimekey-samplingrequest-and-inferpy-options).

### Choosing the voice

A request takes its voice from at most one source:

| Source | Option |
| --- | --- |
| A description | `--voice-caption "..."` |
| Reference audio | `--ref-wav file.wav`, or several clips with `--ref-wavs a.wav b.wav` |
| Precomputed reference latents | `--ref-latent file.pt`, `--ref-latents a.pt b.pt` |
| A Speaker Inversion embedding | `--ref-embed file.speaker.safetensors` |
| None | (no option) the voice is not constrained |

A Style caption (`--style-caption`) can be added to any of them. With several reference
clips, each is encoded on its own and the latents are concatenated in the given order, up
to the reference length the checkpoint was trained with.

### Tags

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "[soft breathy giggle]そんなこと、<whisper>誰にも言わないでね</whisper>。" \
  --voice-caption "明るい声の若い女性" \
  --output-wav outputs/sample_tags.wav
```

[docs/tag_examples.md](docs/tag_examples.md) has about 100 texts with tags, grouped by use, to copy
and adapt.

### Continuation

Give the existing audio and its transcript; `--text` is only what is spoken next. The
output contains the new part only.

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --original-text "元の音声で読み上げている文章です。" \
  --continuation-wav path/to/original.wav \
  --text "これはその続きとして生成する文章です。" \
  --output-wav outputs/sample_continuation.wav
```

The two texts are joined as they are. The existing audio is separate from the speaker
reference: add `--ref-wav`, a Voice caption or a Style caption as for any other request.

The existing audio and the new audio share the 60-second window: when both do not fit,
only the most recent part of the existing audio is given to the model, while
`--original-text` is still used in full. A continuation can be at most 59 seconds long.

### Output length

In automatic mode, pass the entire text as usual. If it exceeds the text token limit
or the predicted duration exceeds one pass (60 seconds for the released models),
the runtime [splits the text and joins the audio](docs/inference.md#long-text).
Use `--duration-scale` to change the pace and `--predict-seconds` to estimate the length.
To keep a single pass, use `--no-split-long-text`. A manual duration (`--seconds`),
an explicit cap (`--max-seconds`) or a continuation also keeps the single-pass limit.

### Agent skill

[skills/irodori-tts](skills/irodori-tts/SKILL.md) is a skill for coding agents (Claude Code,
Codex and other agents that read skill files): it tells an agent how to write text with tags,
captions and reference setups that the model follows, and how to run the model. Agents
working in this repository are pointed to it by `AGENTS.md`, so nothing has to be installed
there.

To use it in another project, install it with the [skills](https://github.com/vercel-labs/skills)
command line (Node.js 22.20 or later), which puts it where your agents look for skills:

```bash
npx skills add Aratako/Irodori-TTS
```

Without Node.js, copy the `skills/irodori-tts` directory into the skills directory of your
agent: `.agents/skills/` in the project for Codex and most other agents, `.claude/skills/`
for Claude Code.

### Several candidates

`--num-candidates 4` generates four candidates in one batched pass and writes
`sample_001.wav` to `sample_004.wav`. `--seed` makes a result reproducible.

### MeanFlow checkpoints

A MeanFlow checkpoint is used like any other; the sampler is selected from the checkpoint
and defaults to 4 steps (`--num-steps` changes it). Its guidance was distilled into the
weights, so the guidance and RF sampler options have no effect. An exported MeanFlow
checkpoint (`.safetensors`) does not accept a Voice caption.

The released MeanFlow model is
[Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF):

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small-MF \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_meanflow.wav
```

### Local checkpoints, LoRA adapters and quantized checkpoints

`--checkpoint` loads a local `.safetensors` or `.pt` file instead of a Hub repository.
`--lora-adapter path/to/adapter_dir` applies a LoRA adapter at run time without merging it.
A quantized checkpoint is loaded like any other; `--hf-checkpoint owner/repo/subfolder`
selects a variant stored in a subfolder of a repository.

Pre-quantized checkpoints are published at
[Aratako/Irodori-TTS-v5-Small-Quantized](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized),
one variant per subfolder.

### Python API

```python
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    download_hf_checkpoint,
    save_wav,
)

checkpoint = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small")
runtime = InferenceRuntime.from_key(RuntimeKey(checkpoint=checkpoint, model_device="cuda"))
result = runtime.synthesize(
    SamplingRequest(text="こんにちは。", voice_caption="落ち着いた低めの声の男性")
)
save_wav("outputs/api.wav", result.audio, result.sample_rate)
```

## Training

The full guide is [docs/training.md](docs/training.md). In outline:

1. **Prepare data.** `prepare_manifest.py` encodes a Hugging Face dataset into DACVAE
   latents and writes a JSONL manifest. Every row needs a transcript, a list of Voice
   captions and a list of Style captions; a speaker identifier enables training with
   reference audio.
2. **RF phase.** `configs/train_v5_small.yaml` trains the flow model, starting from the
   published v4.1 weights or from scratch.
3. **Duration phase.** `configs/train_v5_small_duration.yaml` trains the Duration Predictor
   on the frozen result.
4. **MeanFlow distillation** (optional). `configs/train_v5_small_meanflow.yaml` distills a
   few-step model from the result.

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small.yaml \
  --manifest data/train_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --output-dir outputs/v5_rf
```

Released weights can be fine-tuned in three ways, each with an example config:

| Method | Config | Result |
| --- | --- | --- |
| Full fine-tuning | `configs/train_v5_small.yaml`, then the Duration phase | A new checkpoint |
| LoRA | `configs/train_v5_small_lora.yaml` | An adapter directory, usable at run time or merged |
| Speaker Inversion | `configs/train_v5_small_speaker_inversion.yaml` | A `.speaker.safetensors` embedding for `--ref-embed` |

Multi-GPU training uses `torchrun`. `convert_checkpoint_to_safetensors.py` exports a
training checkpoint (or merges a LoRA adapter) for inference, and `quantize_checkpoint.py`
quantizes an exported checkpoint. Config keys and command-line options are listed in
[docs/parameters.md](docs/parameters.md).

## Project structure

```text
Irodori-TTS/
├── train.py                              # Training entry point (all modes, DDP)
├── infer.py                              # Command-line inference
├── profile_inference.py                  # CUDA synthesis benchmarks and Nsight capture
├── gradio_app.py                         # Gradio web UI
├── prepare_manifest.py                   # Dataset -> DACVAE latents and manifest
├── convert_checkpoint_to_safetensors.py  # Export a checkpoint / merge a LoRA adapter
├── quantize_checkpoint.py                # torchao quantization of an exported checkpoint
├── pack_weights.py                       # Pack FP16 or BF16 model and codec weights
├── AGENTS.md                             # Guide for contributors and coding agents
│
├── configs/
│   ├── train_v5_small.yaml                    # Phase 1: RF model
│   ├── train_v5_small_duration.yaml           # Phase 2: Duration Predictor
│   ├── train_v5_small_meanflow.yaml           # MeanFlow distillation
│   ├── train_v5_small_lora.yaml               # LoRA fine-tuning
│   └── train_v5_small_speaker_inversion.yaml  # Speaker Inversion
│
├── docs/
│   ├── architecture.md         # The model as implemented
│   ├── training.md             # Training guide
│   ├── inference.md            # Inference and control guide
│   ├── packed_weights.md       # FP16 and BF16 weight packing
│   ├── tuning.md               # CUDA kernel selection and GPU profiles
│   ├── tags.csv                # Frequent free-form tags with a frequency tier
│   ├── tag_examples.md         # Texts with tags, grouped by use
│   ├── parameters.md           # Reference of all settings
│   └── images/architecture.svg # Architecture figure
│
├── skills/irodori-tts/         # Agent skill: writing inputs for the model
│
├── irodori_tts/                # Core library
│   ├── config.py               # ModelConfig, TrainConfig, SamplingConfig
│   ├── model.py                # TextToLatentRFDiT: joint attention, diffusion blocks
│   ├── encoders.py             # Pretrained backbones, projectors, latent encoders
│   ├── layers.py               # RMSNorm, LowRankAdaLN, SwiGLU, RoPE helpers
│   ├── attention.py            # Masked attention dispatch for the latent encoders
│   ├── conditions.py           # Encoded conditions and their masks
│   ├── duration_predictor.py   # Duration Predictor
│   ├── duration_units.py       # Scope-tag and bracket-unit layout for durations
│   ├── rf.py                   # Rectified Flow utilities and Euler CFG sampler
│   ├── guidance.py             # Guidance scales and intervals
│   ├── meanflow.py             # MeanFlow targets, loss and sampler
│   ├── generation.py           # One sampler pass for a batch
│   ├── request.py              # SamplingRequest, SamplingResult, request checks
│   ├── inference_runtime.py    # InferenceRuntime, RuntimeKey (public inference API)
│   ├── kernels/                # Triton, CuTe DSL, FlashAttention and tuning
│   ├── velocity_graphs.py      # CUDA graph capture and replay
│   ├── velocity_ops.py         # Shared diffusion forward and backend operations
│   ├── conditioning_graphs.py  # Fused reference encoding and duration prediction
│   ├── dacvae_f16.py           # FP16 and BF16 codec execution
│   ├── packed_weights.py       # Packed model and codec loading
│   ├── reference.py            # Loading of reference audio and preceding audio
│   ├── checkpoint.py           # Checkpoint formats, tokenizer lookup, Hub download
│   ├── initialization.py       # Starting weights; v4.1 -> v5 mapping
│   ├── dataset.py              # Manifest index, dataset, collator
│   ├── tokenizer.py            # Tokenizer wrapper and strict length checks
│   ├── text_normalization.py   # Text normalization and tag handling
│   ├── token_split.py          # Splitting of words that v5 misreads, at inference
│   ├── v5_token_splits.tsv     # Those words and their replacement tokens
│   ├── lora.py                 # LoRA presets and adapter loading
│   ├── speaker_inversion.py    # Speaker Inversion embedding
│   ├── quantization.py         # torchao quantization and checkpoint layout
│   ├── optim.py                # Muon + AdamW optimizer, LR schedules
│   ├── codec.py                # DACVAE codec wrapper
│   ├── audio_io.py             # Audio file I/O, tail detection
│   ├── watermark.py            # SilentCipher watermark
│   ├── devices.py              # Device and precision helpers
│   ├── progress.py             # Training progress bar
│   └── training/               # The steps of a training run (see docs/training.md)
│
└── tests/                      # Unit tests by area, one end-to-end test
```

## Previous versions

This code base loads v5 checkpoints only. Checkpoints of v4.1 and earlier cannot be used for
inference here; the published v4.1 weights are accepted in one place, as the starting
weights of v5 RF training (`train.py --init-checkpoint`).

The code for v4.1 and earlier models is available at the git tag `v4`.

## License

- **Code**: [MIT License](LICENSE)
- **Model weights**: please refer to the model card for licensing details.

## Acknowledgments

This project builds upon the following works:

- [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) — Architecture and training design reference
- [dots.tts](https://github.com/studio-dots-ai/dots.tts) — MeanFlow implementation reference
- [DACVAE](https://github.com/facebookresearch/dacvae) — Audio VAE
- [Liquid Codec](https://huggingface.co/LiquidAI/Liquid-Codec) — Decoder architecture of the fast decoder
- [SilentCipher](https://github.com/sony/silentcipher) — Audio watermarking

## Citation

```bibtex
@misc{irodorittsv5,
  title         = {{Irodori-TTS} v5 Technical Report},
  author        = {Chihiro Arata},
  year          = {2026},
  eprint        = {2612.20156},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.20156}
}
```

## Sponsors

Thank you to our sponsors for supporting the development of Irodori-TTS!

- [オナカユル](https://github.com/onaka-yurusugi)
- [黒神](https://github.com/kokushin)
