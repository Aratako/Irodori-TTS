# Training guide

This guide covers preparing data, training Irodori-TTS v5 in its three phases, fine-tuning
released weights (full fine-tuning, LoRA, Speaker Inversion), and turning the result into a
checkpoint for inference. Every setting mentioned here is described in
[parameters.md](parameters.md); the model itself is described in
[architecture.md](architecture.md).

Commands are written for an environment created with `uv sync --extra <backend>` (see the
[README](../README.md#installation)) and are run from the repository root.

## Overview

| Step | Config | Starts from | Trains | Result |
| --- | --- | --- | --- | --- |
| 1. RF | `configs/train_v5_small.yaml` | v4.1 weights, a v5 checkpoint, or pretrained backbones only | Everything except the Duration Predictor | RF model without Duration Predictor |
| 2. Duration | `configs/train_v5_small_duration.yaml` | Result of step 1 | The Duration Predictor only | RF model with automatic length |
| 3. MeanFlow (optional) | `configs/train_v5_small_meanflow.yaml` | Result of step 2 | The diffusion transformer of a student | Few-step model |
| LoRA | `configs/train_v5_small_lora.yaml` | A v5 RF checkpoint | Low-rank adapters (and the Duration Predictor) | Adapter directory |
| Speaker Inversion | `configs/train_v5_small_speaker_inversion.yaml` | A v5 RF checkpoint | A speaker embedding | `.speaker.safetensors` file |

The example configs are recipes for the Small model. Their `batch_size`,
`gradient_accumulation_steps`, `num_workers` and schedule lengths are placeholders to adapt
to your hardware and data; the comments in each file say which.

## 1. Prepare the data

Training does not read audio files. It reads a JSONL **manifest** in which every row points
to the precomputed codec latent of one clip. `prepare_manifest.py` builds both from a
Hugging Face dataset (a dataset on the Hub, or local files through a loader such as
`json` or `parquet` with `--data-files`):

```bash
uv run --no-sync python prepare_manifest.py \
  --dataset myorg/my_dataset \
  --split train \
  --audio-column audio \
  --text-column text \
  --voice-caption-column voice_captions \
  --style-caption-column style_captions \
  --speaker-column speaker \
  --max-seconds 60 \
  --output-manifest data/train_manifest.jsonl \
  --latent-dir data/latents \
  --device cuda
```

This encodes every clip with the codec, writes one latent file per clip to `data/latents/`
and one row per clip to `data/train_manifest.jsonl`. With `--num-gpus N --merge-output` the
work is divided between N GPUs and the shards are merged at the end. The codec is
downloaded on the first run (`--codec-repo`).

The script overwrites its outputs: an existing `--output-manifest` is replaced, and latent
files are named by row number, so a second dataset needs its own `--latent-dir`.

### What the dataset must contain

| Column | Required | Content |
| --- | --- | --- |
| audio | yes | The clip. |
| text | yes | The transcript of the whole clip, optionally with tags. |
| Voice captions | no | A list of strings, each describing the speaker (who speaks). |
| Style captions | no | A list of strings, each describing the delivery (how it is spoken). |
| speaker | no | A speaker identifier. Needed for training with reference audio. |

A caption list holds one or more alternative descriptions of the whole clip; training
picks one at random each time the row is read. The two lists are independent of each
other.

Captions are optional, per column and per row. Leave out `--voice-caption-column` or
`--style-caption-column` for a dataset without that kind of caption; in a column that is
given, a row may hold null or an empty list. A clip without a caption is trained without
that condition, in the same way as a clip without `speaker_id` is trained without reference
audio. What the model learns about a condition comes only from the rows that have it: data
without Voice captions teaches nothing about voice design, and data without Style captions
nothing about style control.

A caption value that is present must be a list of non-empty strings. A single string, or a
list that holds an empty string or a non-string, stops the script with an error that names
the row and the column; wrap single captions in a one-element list before running the
script. Rows whose audio cannot be decoded or encoded, whose text is empty, or which a filter option
excludes are skipped and counted. The first few failures of each kind are printed to stderr
with the row number and the exception (for example a missing FFmpeg shared library behind an
`audio_decode` skip); later failures of the same kind are only counted, so a decoder that
fails on every row does not flood the terminal. The script ends with a line of counters
(`seen`, `written`, `skipped_*`) and a `skip breakdown` by reason. Check that `written` is
what you expect.

### Manifest row format

```json
{"text": "[soft laugh]こんにちは、<whisper>ここだけの話</whisper>です。", "latent_path": "latents/00000000_00000000.pt", "num_frames": 132, "voice_captions": ["落ち着いた低めの男性の声"], "style_captions": ["親しげに、少し声をひそめて話す"], "speaker_id": "myorg-my_dataset:speaker_001"}
```

| Key | Meaning |
| --- | --- |
| `text` | The transcript, already normalized. Required, not empty. |
| `latent_path` | The latent file (`.pt`, a tensor of shape frames × `latent_dim`). A relative path is resolved against the directory of the manifest. Required. |
| `num_frames` | Number of latent frames of the clip (25 per second). It must equal the length of the latent. |
| `voice_captions`, `style_captions` | Optional. Lists of non-empty strings. A row without the key, or with null or an empty list, has no such caption. |
| `speaker_id` | Optional. Clips with the same value are treated as one speaker; the reference audio of a clip is assembled from *other* clips of its speaker. A row without `speaker_id`, or the only clip of its speaker, is trained without reference audio. |

You can write the manifest yourself, as long as the rows follow this format and the text is
normalized as described next.

The first run on a manifest builds an index of it and caches the index next to the manifest
(`<manifest>.irodori_index.pt`); the cache is rebuilt whenever the manifest changes.

### Tags in the text

Tags are annotations inside the text that are not spoken:

- `[...]` holds a free-form description, for example `[soft laugh]` or `[pause]`.
- A scoped tag encloses a span: `<whisper>...</whisper>`, and likewise `emphasis`, `soft`,
  `fast`, `slow`, `stress` and `forceful`.

The model learns the meaning of tags only from the data: write them where the audio
actually shows what they describe.

### Text normalization

`prepare_manifest.py` normalizes the text with `normalize_text(text, preserve_tags=True)`
from `irodori_tts/text_normalization.py`, unless `--no-text-normalize` is given. Inference
applies the same function, so training text and inference text agree. If you build a
manifest yourself, apply it too. It

- applies Unicode NFKC normalization (full-width letters, digits and punctuation become
  half-width);
- turns tabs and full-width spaces into a space;
- unifies hyphen and minus variants to `-`, long horizontal bars to `—`, and wave dashes
  to `ー`; removes box-drawing lines and a few decorative symbols;
- shortens `...` and `..` to `…`, and runs of three or more `…` characters to `……` (dots
  are converted afterwards, so nine dots become `………`);
- removes one of the pairs `「」`, `『』`, `（）` / `()` and `【】` when it encloses the whole
  text;
- leaves complete `[...]` and `<...>` tags exactly as written.

### Length limits are errors, not truncation

Training rejects over-limit clips, text and captions rather than shortening them. Rows that
exceed a limit must be removed from the manifest beforehand. They are not found when a run starts: training stops with an
error when a batch that contains such a row is read, which can be long after the start.

| Limit | Setting | Default |
| --- | --- | --- |
| Clip length | `sampling.max_clip_frames` | 1500 frames (60 s) |
| Text tokens | `train.max_text_len` | 1024 |
| Voice caption tokens | `train.max_voice_len` | 256 |
| Style caption tokens | `train.max_style_len` | 256 |

`--max-seconds 60` in `prepare_manifest.py` skips longer clips whole. Token counts include
the BOS token and, for captions, the prefix they are encoded with.

The errors do not name a manifest line. In `text row N: M tokens outside [1,1024]` (and the
same message for `voice` and `style`), `N` is the position of the row inside its batch. In
`Row N: ... frames exceeds clip policy`, `N` counts the rows of the training split, which is
the manifest without the validation rows. To find the rows before a long run, scan the
manifest; this prints the line number of every row over a default limit (`num_frames` is
the clip length that `prepare_manifest.py` recorded):

```python
import json

from irodori_tts.checkpoint import build_tokenizer
from irodori_tts.config import ModelConfig

tokenizer = build_tokenizer(ModelConfig())


def too_long(text, limit):
    return len(tokenizer.encode(text)) > limit


with open("data/train_manifest.jsonl", encoding="utf-8") as manifest:
    for line_number, line in enumerate(manifest, start=1):
        row = json.loads(line)
        if (
            row["num_frames"] > 1500
            or too_long(row["text"], 1024)
            or any(too_long("Voice: " + c, 256) for c in row.get("voice_captions") or [])
            or any(too_long("Style: " + c, 256) for c in row.get("style_captions") or [])
        ):
            print(line_number)
```

## 2. Train the RF model

The first phase trains the flow model: the diffusion transformer and all condition
encoders, including both pretrained backbones. The model has no Duration Predictor yet
(`model.use_duration_predictor: false`).

Starting from the published v4.1 weights, which is what the recipe is written for:

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small.yaml \
  --manifest data/train_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --output-dir outputs/v5_rf
```

`--init-checkpoint` loads weights only; the optimizer, the schedule and the step counter
start fresh. The v4.1 tensors are mapped to the v5 layout as described in
[architecture.md](architecture.md#initialization-from-v41-weights). The embeddings of the
14 new control tokens are initialized from existing vocabulary tokens according to
`train.special_token_init`.

To train from scratch, leave out `--init-checkpoint`. The two backbones are then downloaded
from `model.text_tokenizer_repo` and every other part starts from its random
initialization.

If you do not have the weights locally, this prints the path of a downloaded
`model.safetensors` (and downloads the `tokenizer/` directory beside it, if the repository
has one):

```bash
uv run --no-sync python -c "from irodori_tts.inference_runtime import download_hf_checkpoint; print(download_hf_checkpoint('Aratako/Irodori-TTS-v4.1-Small'))"
```

### What a run writes

In `--output-dir`:

| File | Content |
| --- | --- |
| `config.json` | The resolved configuration of the run. |
| `initialization.json` | For a run started with `--init-checkpoint`: which tensors were copied, newly created or discarded, and how control-token embeddings were initialized. |
| `checkpoint_0001000.pt`, ... | Periodic training checkpoints (every `save_every` steps): weights, optimizer, schedule, step and data position. How many stay on disk is set by `checkpoint_best_n`; see [Validation and checkpoint retention](#validation-and-checkpoint-retention). |
| `checkpoint_best_val_loss_<step>_<loss>.pt` | Best checkpoints by validation loss, when retention is enabled. |
| `checkpoint_final.pt` | Written when `max_steps` is reached. |

**Give every new run its own `--output-dir`.** An existing directory is not refused: files
of the same name are overwritten, and checkpoint retention counts, and may delete, the
checkpoints that are already in it. Reuse a directory only together with `--resume`.

A checkpoint of this phase cannot predict durations. For inference it needs an explicit
length (`infer.py --seconds`).

## 3. Train the Duration Predictor

The second phase adds a Duration Predictor to the trained flow model and trains only that;
every other parameter is frozen.

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small_duration.yaml \
  --manifest data/train_manifest.jsonl \
  --init-checkpoint outputs/v5_rf/checkpoint_final.pt \
  --output-dir outputs/v5_duration
```

The target is the number of frames of each whole clip, so this phase needs no noise and no
forward pass of the diffusion transformer. The predictor always starts from
its initial state in this mode, also when the base checkpoint already has one.
`model.duration_token_init_frames` is the number of frames every plain token predicts
before training (the bias of the output layer).

The log shows the loss (a Huber loss on `log1p(frames)`), the mean absolute error in frames
(`dur_mae`) and the mean signed error (`dur_bias`), in total and by clip length and
available conditions.

`outputs/v5_duration/checkpoint_final.pt` is the complete RF model.

## 4. Distill a MeanFlow model (optional)

An RF model needs many sampling steps, each with several guidance branches. MeanFlow
distillation trains a student that predicts the average velocity over an interval and
generates in a few steps without guidance; see
[architecture.md](architecture.md#meanflow) for the method.

The FP32 teacher target accumulates Euler updates before computing the average velocity,
avoiding subtraction of nearly equal latent endpoints for short intervals.

Set `train.teacher_checkpoint` in `configs/train_v5_small_meanflow.yaml` to the RF model
of step 3 (the file already points to `outputs/v5_duration/checkpoint_final.pt`), then:

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small_meanflow.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/v5_meanflow
```

- The teacher checkpoint is also the student's starting point; `--init-checkpoint` is not
  needed (if given, it must be the same file).
- Only the student's diffusion transformer is trained. Its condition encoders and Duration
  Predictor stay identical to the teacher's.
- The teacher guidance that the student learns is set by the `meanflow_cfg_*` keys.
- The recipe distills without Voice captions (`voice_condition_dropout: 1.0`); the
  resulting model accepts reference audio and Style captions and refuses a Voice caption.
  The refusal is decided from the stored `voice_condition_dropout`, which only a training
  checkpoint (`.pt`) holds: an exported MeanFlow `.safetensors` never accepts a Voice
  caption, also when the model was distilled with a rate below 1.
- Each training step runs the teacher `teacher_steps` times per guidance branch. Three keys
  trade memory for speed: `meanflow_teacher_chunk_size`,
  `meanflow_teacher_branch_batch_size` and `meanflow_teacher_fuse_base_branch`.

**Teacher on separate GPUs.** By default each teacher shares the GPU of its student. The
setting has no command-line option: set `meanflow_teacher_device_offset: 2` in the config
file (the recipe has `0`). With four visible GPUs, two student processes then use `cuda:0`
and `cuda:1` and their teachers `cuda:2` and `cuda:3`:

```bash
uv run --no-sync torchrun --nproc_per_node 2 train.py \
  --config configs/train_v5_small_meanflow.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/v5_meanflow
```

**Resuming.** A MeanFlow run resumes with `--resume` like any other, and the teacher
checkpoint must still be at the configured path. The settings that define the target
(teacher, `teacher_steps`, interval distribution, guidance, loss weighting, condition
dropout) must equal those of the checkpoint. The batching and device settings of the
teacher may change.

## Fine-tuning released weights

Download the released checkpoint first:

```bash
uv run --no-sync python -c "from irodori_tts.inference_runtime import download_hf_checkpoint; print(download_hf_checkpoint('Aratako/Irodori-TTS-v5-Small'))"
```

The commands below call the printed path `path/to/Irodori-TTS-v5-Small/model.safetensors`.
Keep the `tokenizer/` directory beside it: a run started from the file then needs no
network access.

`--init-checkpoint` requires an RF checkpoint in full precision. A MeanFlow training
checkpoint can be continued with `--resume` but cannot initialize a new run, and a quantized
checkpoint is for inference only.

### Full fine-tuning

Full fine-tuning repeats the phases above, starting from the released model:

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small.yaml \
  --manifest data/train_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v5-Small/model.safetensors \
  --output-dir outputs/v5_finetune_rf \
  --lr 1e-5 --pretrained-text-encoder-learning-rate 1e-6 \
  --lr-scheduler none --max-steps 20000
```

The learning rates and the step count in this command are placeholders that show how to
override the recipe; choose them for your data. RF training works on a model without a
Duration Predictor, so the predictor of the released checkpoint is left behind (it appears
under `discarded` in `initialization.json`). Train a new one on the fine-tuned model with
step 3, and optionally distill a MeanFlow model with step 4.

### LoRA

LoRA trains small low-rank adapters on selected layers and leaves the base model
untouched. The result is an adapter directory that can be applied at inference or merged
into the base.

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small_lora.yaml \
  --manifest data/train_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v5-Small/model.safetensors \
  --output-dir outputs/v5_lora
```

- `lora_target_modules` selects the layers. The default preset `diffusion_attn` adapts the
  attention projections of the diffusion blocks;
  [parameters.md](parameters.md#lora) lists all presets. A regular expression over module
  names or a list of module-name suffixes also works.
- `lora_modules_to_save: auto` trains the Duration Predictor in full alongside the adapter
  and stores it in the adapter, so that predicted lengths follow the new data. The run then
  optimizes the RF loss plus `duration_loss_weight` times the duration loss.
- `model.use_duration_predictor` must match the base checkpoint (`true` for the released
  model).
- Checkpoints are directories: `outputs/v5_lora/checkpoint_0001000/`, ...,
  `outputs/v5_lora/checkpoint_final/`. Each holds the adapter in PEFT format, the config of
  the run and the trainer state, and records the path of its base checkpoint.

Use the adapter directly, without merging:

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/Irodori-TTS-v5-Small/model.safetensors \
  --lora-adapter outputs/v5_lora/checkpoint_final \
  --text "こんにちは。LoRAを適用した音声です。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/lora.wav
```

Or merge it into its base and export a standalone checkpoint:

```bash
uv run --no-sync python convert_checkpoint_to_safetensors.py \
  outputs/v5_lora/checkpoint_final \
  --base-checkpoint path/to/Irodori-TTS-v5-Small/model.safetensors \
  --output outputs/v5_lora_merged/model.safetensors
```

`--base-checkpoint` may be omitted when the base is still at the path the adapter recorded.
The base must be the model the adapter was trained on. The merge is always computed in FP32,
and every tensor is then stored in the dtype it has in the base checkpoint.

`lora_bias` accepts `none` and `all`. The backbone presets (`pretrained_backbone_attn`,
`pretrained_backbone_attn_mlp`) match ModernBERT-style and T5Gemma 2 backbones only.

### Speaker Inversion

Speaker Inversion learns a speaker embedding (16 tokens by default) for one voice while the
whole model stays frozen. The embedding is then used in place of reference audio. Prepare a
manifest that contains only clips of the target speaker; neither `speaker_id` nor captions
are needed.

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small_speaker_inversion.yaml \
  --manifest data/target_speaker_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v5-Small/model.safetensors \
  --output-dir outputs/v5_speaker_inversion
```

The checkpoints hold the embedding alone, for example
`outputs/v5_speaker_inversion/checkpoint_final.speaker.safetensors`. Use one with the same
base model:

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/Irodori-TTS-v5-Small/model.safetensors \
  --ref-embed outputs/v5_speaker_inversion/checkpoint_final.speaker.safetensors \
  --text "こんにちは。学習した話者埋め込みを使った音声です。" \
  --output-wav outputs/speaker_inversion.wav
```

- `model.use_duration_predictor` must match the base checkpoint (`true` for the released
  model). A base without a Duration Predictor is refused when the config asks for one: the
  predictor would be untrained, frozen and never saved.
- Such a run cannot be resumed with `--resume`. To continue, start a new run with
  `--speaker-inversion-init-embedding path/to/checkpoint.speaker.safetensors`.
- The optimizer is AdamW (Muon has no parameter to work on here).
- Gradients pass through every diffusion block of the frozen model, so the recipe enables
  `gradient_checkpointing`.
- The recipe turns all condition dropout off: the embedding is the speaker source of every
  row.
- The Duration Predictor is not adapted. It stays frozen and its inputs carry no gradient,
  so the duration loss in the log is informational; `duration_loss_weight`,
  `duration_huber_delta` and `duration_style_dropout` only change the logged values, and
  `duration_speaker_dropout` and `duration_voice_dropout` are not used in this mode. With
  `--ref-embed` the predictor reads the first token of the embedding where it was trained on
  the summary token of an encoded reference. `--seconds` sets the length directly and
  `--duration-scale` multiplies the prediction.

## Running a training job

### How options override the config

A run is configured in three layers, each overriding the one before:

1. the defaults of `ModelConfig`, `TrainConfig` and `SamplingConfig`;
2. the `model`, `train` and `sampling` sections of the `--config` file;
3. `train.py` options, each of which replaces one key of the `train` section.

An option has the name of its key with dashes (`--batch-size` sets `train.batch_size`),
with a few shorter names: `--lr` (`learning_rate`), `--manifest` (`manifest_path`), `--tf32`
(`allow_tf32`), `--progress-all` (`progress_all_ranks`), and `--lora`,
`--speaker-inversion`, `--wandb` for the three `*_enabled` keys. Options left out leave the
config untouched. The `model` and `sampling` sections can only be changed in the file.

Config files are validated strictly. An unknown key, a key in the wrong section or a value
of the wrong type is an error that names the key; there are no aliases for old key names.

### Resuming

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/v5_rf \
  --resume outputs/v5_rf/checkpoint_0010000.pt
```

Name a checkpoint that is still in the output directory. With the retention of the recipes
(`checkpoint_best_n: 5` and validation) that is the latest periodic checkpoint or one of
the `checkpoint_best_val_loss_*` files; earlier periodic checkpoints have been deleted.

`--resume` restores the weights, the optimizer and schedule state, the step counter and the
position in the data, including the middle of an epoch. Use the config of the original run.
The model sizes, the `sampling` section and `length_repeat` must be unchanged. The state of
the random number generators is not stored, so the noise and dropout drawn after a resume
differ from what an uninterrupted run would have drawn.

A LoRA run is resumed from its checkpoint directory:

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small_lora.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/v5_lora \
  --resume outputs/v5_lora/checkpoint_0010000
```

The base model is reloaded from the path recorded in the adapter. If it has moved, add
`--init-checkpoint path/to/Irodori-TTS-v5-Small/model.safetensors`; this is the only case
in which `--resume` and `--init-checkpoint` are combined.

### Multiple GPUs

Launch one process per GPU with `torchrun`:

```bash
uv run --no-sync torchrun --nproc_per_node 4 train.py \
  --config configs/train_v5_small.yaml \
  --manifest data/train_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --output-dir outputs/v5_rf
```

`batch_size` is per process: the effective batch size is `batch_size` ×
`gradient_accumulation_steps` × number of processes. Only the first process logs and writes
files. `ddp_find_unused_parameters` defaults to `true`, which is always safe; the example
configs set it to `false` to save time. Turn it back on if DDP reports parameters
that did not receive a gradient.

### Precision and memory

- `precision: bf16` runs the forward pass in bfloat16 autocast. Weights, gradients and
  optimizer state are always FP32. On a device without bfloat16 support the run falls back
  to `fp32` and says so.
- `allow_tf32` (`--tf32`) allows TF32 kernels on CUDA.
- `gradient_checkpointing` (`--gradient-checkpointing`) recomputes activations in the
  backward pass instead of storing them, which lowers memory use at the cost of speed. `gradient_checkpointing_store_every: N` keeps the activations of every N-th
  diffusion block to recover part of the speed.
- `batch_size` with `gradient_accumulation_steps` trades memory against the same effective
  batch size.
- `length_bucket_enabled` forms batches from clips of similar length, which reduces
  padding.
- `compile_model` (`--compile-model`) wraps the model in `torch.compile`.

### Validation and checkpoint retention

`valid_ratio` holds out that share of the manifest rows (at least one, chosen by `seed`) and
`valid_every` runs a validation pass every N steps. Validation computes the training
objective on the held-out rows; for the RF and Duration objectives it keeps the text and
the Style caption instead of dropping them at random.

`checkpoint_best_n` controls what stays on disk:

| `checkpoint_best_n` | Validation | Kept |
| --- | --- | --- |
| `0` | any | Every periodic checkpoint. |
| `N > 0` | enabled | The latest periodic checkpoint and the `N` checkpoints with the lowest validation loss. |
| `N > 0` | disabled | The latest `N + 1` periodic checkpoints. |

The final checkpoint is always kept. Retention looks at the files in the output directory,
not at which run wrote them: periodic checkpoints are ranked by step number and best
checkpoints by the loss in their file name, so the checkpoints of an earlier run in the
same directory take part and can displace, or be displaced by, those of the new run.

### Logging

Every `log_every` steps the run prints the loss values and the learning rate. With
`wandb_enabled: true` (`--wandb`) the same values go to Weights & Biases, together with
`sampling/*` (lengths of the sampled clips, targets and preceding audio, and the share of
whole-clip reads) and `conditioning/*_rate` (how often each condition was present, missing
or dropped). Set `wandb_project`, `wandb_entity` and `wandb_run_name` for your account.

### A quick smoke run

To check an environment and a manifest end to end before a long run, train a few steps:

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/smoke \
  --max-steps 20 --batch-size 1 --gradient-accumulation-steps 1 \
  --num-workers 0 --log-every 1 --gradient-checkpointing --no-wandb
```

Without `--init-checkpoint` this downloads the pretrained backbones and trains a randomly
initialized model, which is enough to exercise the data pipeline, the loss and
checkpointing.

## Export for inference

`infer.py` and the Gradio app can load a training checkpoint (`.pt`) directly. For
distribution, convert it to safetensors:

```bash
uv run --no-sync python convert_checkpoint_to_safetensors.py \
  outputs/v5_duration/checkpoint_final.pt \
  --output outputs/v5_release/model.safetensors
```

This writes `outputs/v5_release/model.safetensors` and the tokenizer, including the control
tokens, to `outputs/v5_release/tokenizer/`. The safetensors header stores the model
configuration, the architecture of the backbones and the limits inference needs (token
limits, reference cap, `sampling` section), so the two together hold everything of the
model: keep them side by side. Inference additionally needs the codec, which is a separate
model. A Hugging Face model repository with `model.safetensors` and `tokenizer/` at its
root can be used with `infer.py --hf-checkpoint owner/repo`.

Without `--output` the file is written next to the input, and `tokenizer/` with it, that
is, into the run directory. An existing output file is refused unless `--force` is given;
the `tokenizer/` directory beside it is rewritten in either case. Exporting a `.pt`
checkpoint reads the tokenizer from the Hugging Face repository of the backbone
(`model.text_tokenizer_repo`), and its configuration too if the checkpoint does not store
it, so this step needs network access or a filled Hugging Face cache.

The same command exports a MeanFlow checkpoint, and merges a LoRA adapter when given its
directory (see [LoRA](#lora)).

### Quantization

`quantize_checkpoint.py` stores an exported checkpoint with quantized weights to reduce the
memory the model needs at inference:

```bash
uv run --no-sync python quantize_checkpoint.py \
  outputs/v5_release/model.safetensors \
  --quantization int8-weight-only \
  --output outputs/v5_release/int8-weight-only/model.safetensors
```

For calibrated MXFP8 weights on SM12x, follow the [MXFP8 export guide](../irodori_tts/quantization/mx/README.md).

The TorchAO schemes are `int8-weight-only`, `int8-dynamic`, `int4-weight-only`,
`float8-weight-only` and `float8-dynamic`. The default profile `core` quantizes the
attention and MLP weights of the backbones, the two latent encoders and the diffusion
blocks, and keeps the projectors, the adaptive normalization, the timestep embedding and
the Duration Predictor in bfloat16; `--profile all-linear` quantizes every Linear layer. The
`core` profile recognizes the layers of ModernBERT-style and T5Gemma 2 backbones; the layers
of another backbone are not selected by it. The tokenizer is copied next to the output.

A TorchAO checkpoint is for inference only. It loads like any other checkpoint; with a
repository layout as above, `--hf-checkpoint owner/repo/int8-weight-only` selects the
variant in a subfolder. To use LoRA with it, either apply the adapter at run time
(`--lora-adapter`), or merge the adapter into the full-precision base and quantize the
result.

## When a run refuses to start

`train.py` checks the configuration and the base checkpoint before it builds anything, and
refuses combinations whose result could not be used. The most common messages:

| Message (abridged) | Meaning and fix |
| --- | --- |
| `Unknown keys in 'train' config: [...]` | The config has a key this version does not know. Remove or rename it. |
| `Config key 'train.x' must be a number, got None` | A value has the wrong type. `null` is only valid for keys whose default is `null`. |
| `train_mode='rf' trains the model without a Duration Predictor` | Set `model.use_duration_predictor: false` for RF training. |
| `train_mode='duration_only' requires --init-checkpoint or --resume` | The Duration phase needs a trained flow model to build on. |
| `LoRA training needs a v5 base checkpoint, but ... holds v4.1 weights` | v4.1 weights can only start full RF training. Train a v5 model first. The same holds for Speaker Inversion and for a MeanFlow teacher. |
| `LoRA training needs an RF base checkpoint, but ... holds a MeanFlow model` | Train the adapter on the RF model. |
| `The base checkpoint ... has a Duration Predictor, but model.use_duration_predictor is false` | For LoRA, the model section must match the base; otherwise the adapter could not be merged. |
| `The base checkpoint ... has no Duration Predictor, but model.use_duration_predictor is true` | Speaker Inversion cannot add a Duration Predictor. Set `model.use_duration_predictor` to match the base. |
| `lora_bias must be one of: none, all` | `lora_only` is not supported: the saved adapter would not contain the trained biases. |
| `Initialization requires RF weights; use resume for an MF checkpoint` | A MeanFlow checkpoint cannot be an `--init-checkpoint`. |
| `Quantized checkpoints are inference-only` | Use the full-precision checkpoint for training. |
| `A base checkpoint is a .pt or .safetensors file, but ... is a directory` | A LoRA adapter directory is continued with `--resume`; to start from its weights, merge it first. |
| `Adding text tokens requires full RF training first` | Only full RF training may start from a base with fewer control tokens than the config. |
| `MeanFlow student and teacher must initialize from the same RF checkpoint` | Omit `--init-checkpoint`, or make it equal to `train.teacher_checkpoint`. |
| `MeanFlow resume checkpoint expects train.x=...` | A setting that defines the distillation target differs from the resumed run. |
| `Checkpoint/config mismatch for 'x'` | The `model` section does not describe the checkpoint. Use the model section of the config the checkpoint was trained with. |
| `Unsupported model config: expected a v5 checkpoint ...` | The file is not a v5 checkpoint of this code base, for example weights of v4.1 or earlier passed to inference. |
| `--resume expects a training checkpoint` | Exported `.safetensors` files hold no optimizer state. Use `--init-checkpoint` to start a new run from them. |

Errors in the data are different: they are raised when a batch with the offending row is
read, in a data-loader worker, and can therefore stop a run that has been training for a
while. The number in the message is not a manifest line; see
[Length limits are errors, not truncation](#length-limits-are-errors-not-truncation) for
what it counts and for a scan that finds the rows.

| Message (abridged) | Meaning and fix |
| --- | --- |
| `text row N: M tokens outside [1,1024]; truncation is disabled` | A text is empty or longer than its token limit (`voice row N` and `style row N` for the captions). Remove the row from the manifest or raise the limit. |
| `Row N: ... frames exceeds clip policy` | A clip is longer than `sampling.max_clip_frames`. Remove it from the manifest. |
| `Row N: voice_captions must be a string array`, `... contains a non-string or empty caption` | A caption value is not a list, or the list holds an empty string or a non-string. Fix the row, or remove the key if the clip has no caption. |
| `Row N: num_frames differs from full latent length` | `num_frames` of the row is not the length of its latent file. |

## How a run is put together

`train.py` is only the entry point. The steps of a run are the modules of
`irodori_tts/training/`, in the order a run goes through them:

| Module | Step |
| --- | --- |
| `cli.py` | Command line, config file and resume checkpoint, combined into the run configuration |
| `config_checks.py` | Settings derived from the train mode; validation of the result |
| `distributed.py` | Process setup for multi-GPU runs; reduction of metrics over processes |
| `text_assets.py` | The tokenizer of the run and where it comes from |
| `data.py` | Train/validation split, samplers, data loaders and their resumable position |
| `checkpoint_init.py` | The base checkpoint of the run and whether the run can use it |
| `freezing.py` | Which parameters each train mode updates |
| `model_setup.py` | Model, MeanFlow teacher, LoRA, Speaker Inversion, optimizer, resume |
| `condition_dropout.py` | Per-row choice of the speaker source and dropout of the conditions |
| `losses.py`, `duration_metrics.py` | RF and MeanFlow objectives; Duration Predictor metrics |
| `step.py` | Forward pass and loss of one batch, shared by training and validation |
| `validation.py` | The validation pass |
| `checkpoints.py` | Checkpoint files, their names and retention |
| `reporting.py` | Log lines and Weights & Biases metrics |
| `loop.py` | The training loop |

What each mode updates:

| Mode | Trainable parameters |
| --- | --- |
| `rf` | Everything |
| `rf` with LoRA | The adapters, and the modules of `lora_modules_to_save` |
| `rf` with Speaker Inversion | The speaker embedding |
| `duration_only` | The Duration Predictor |
| `meanflow_distill` | The diffusion transformer (timestep embeddings, input and output projections, blocks) |
