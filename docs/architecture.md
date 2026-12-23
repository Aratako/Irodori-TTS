# Architecture

This document describes the Irodori-TTS v5 model as it is implemented in this repository:
what goes in, how each input is encoded, how the diffusion transformer combines them, how
the length of the output is predicted, and how sampling and guidance work. Settings are
named as in the config files; [parameters.md](parameters.md) lists all of them.

## Overview

Irodori-TTS generates speech as a sequence of continuous audio-codec latents and decodes
that sequence to a waveform. The generator is a diffusion transformer (DiT) trained with
rectified flow (RF), following [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/): it
starts from Gaussian noise and moves it towards a latent sequence in a number of steps,
guided by its conditions.

Terms used below:

- A **frame** is one latent vector of the codec. There are 25 frames per second of audio.
- A **token** is one unit of the text tokenizer.
- **Flow time** `t` runs from 1 (noise) to 0 (audio).
- The **text** is what is spoken. A **caption** is a free-form description that is not
  spoken: the **Voice caption** describes who speaks, the **Style caption** describes how.
  A **tag** is an annotation written inside the text.
- **Reference audio** is a recording of the voice to clone.
- **Continuation** generates the audio that follows an existing recording; that recording
  is the **preceding audio**, called the *prefix* in the code.

The model has five conditions. Each can be absent, in training (condition dropout) and at
inference.

| Condition | Input | Encoder | Used for |
| --- | --- | --- | --- |
| text | Text with tags, as tokens | Text backbone and projector | What is spoken |
| speaker | Reference audio latents, or a Speaker Inversion embedding | Speaker reference encoder | Voice cloning |
| voice | Voice caption, as tokens | Caption backbone and Voice projector | Voice from a description |
| style | Style caption, as tokens | Caption backbone and Style projector | Delivery |
| prefix | Latents of the preceding audio | Prefix encoder | Continuation |

![Architecture of Irodori-TTS v5: condition encoders, diffusion transformer, Duration Predictor and sampling loop](images/architecture.svg)

Every encoder output passes an RMS norm before it reaches the diffusion blocks (not drawn).
A Speaker Inversion embedding, when used, takes the place of the encoded reference audio.

The class is `TextToLatentRFDiT` in `irodori_tts/model.py`. With the default (Small)
configuration it has 1,160,438,560 parameters without the Duration Predictor and
1,186,935,331 with it:

| Part | Parameters |
| --- | ---: |
| Text backbone | 314,622,720 |
| Caption backbone | 314,622,720 |
| Text, Voice and Style projectors | 3 × 1,706,752 |
| Speaker reference encoder | 60,506,880 |
| Prefix encoder | 60,506,880 |
| Diffusion blocks | 397,762,560 |
| Timestep embedding, input and output projections, norms | 7,296,544 |
| Duration Predictor | 26,496,771 |

## Audio codec and latents

Audio is encoded and decoded by a [DACVAE](https://github.com/facebookresearch/dacvae)
codec (`irodori_tts/codec.py`). The default is
[Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim),
whose latents have 32 values per frame (`model.latent_dim`) at 25 frames per second. The
codec is a separate model: it is not part of a checkpoint and is loaded by repository name.
Waveforms are loudness-normalized to -16 dB before they are encoded.

The model works on latent sequences of shape `(batch, frames, latent_dim)` with a boolean
mask that marks the real frames of each row.

## Text and its control tokens

The text is tokenized with the tokenizer of the pretrained backbone
(`model.text_tokenizer_repo`, by default `sbintuitions/modernbert-ja-310m`) and a BOS token
is prepended. Two kinds of tags can be written into the text:

- **Free-form tags** `[...]` describe a sound or a manner in words, for example
  `[soft breathy chuckle]`. They are tokenized like ordinary text.
- **Scoped tags** enclose a span of text: `<whisper>...</whisper>`, `<emphasis>`, `<soft>`,
  `<fast>`, `<slow>`, `<stress>` and `<forceful>`. Each opening and closing tag is one
  control token of its own. The 14 tokens are appended to the backbone vocabulary in the
  order of `model.text_special_tokens`, so with the default vocabulary of 102,400 tokens
  they have the ids 102,400 to 102,413.

Text is normalized before tokenization (`irodori_tts/text_normalization.py`); tags are
protected from normalization and reach the tokenizer exactly as written.

The transcript must fit `train.max_text_len` tokens per training example or inference
pass. At inference, [long text](inference.md#long-text) can span several passes.
Both captions must fit their own token limits. Nothing is silently truncated.

## Condition encoders

All encoders are in `irodori_tts/encoders.py`.

### Text encoder

`pretrained_text_backbone` is a pretrained Hugging Face encoder that is trained together
with the rest of the model. The released configuration uses ModernBERT. The wrapper also
accepts an encoder-decoder model, of which it keeps only the encoder, and has a dedicated
loading path for T5Gemma 2 that instantiates only its text encoder. The LoRA presets for the
backbones and the `core` quantization profile know the layer names of ModernBERT-style and
T5Gemma 2 backbones; other encoder-decoder backbones load, but those presets and that
profile do not cover them.

The backbone states go through a **condition projector**: a linear map plus a residual MLP
(RMS norm, linear, SiLU, linear) whose last layer starts at zero, so that training begins at
the linear map. An RMS norm follows. The result is the text condition, `text_dim` wide.

### Caption encoder: Voice and Style

Captions have their own backbone, `pretrained_caption_backbone`. It has the same
architecture as the text backbone and starts as a copy of it, but its parameters are
independent. The Voice caption and the Style caption are encoded as two separate sequences
through this one backbone, each behind a fixed prefix (`Voice: ` and `Style: `), and each
has its own projector and norm. Voice and Style stay separate conditions all the way into
the attention layers, which is what allows either to be dropped or guided on its own.

In the code the Voice projector and norm are called `caption_encoder` and `caption_norm`,
and the Style ones `style_encoder` and `style_norm`.

### Speaker reference encoder

Reference latents are grouped into patches of `speaker_patch_size` frames (4 frames, 160
ms) and encoded by a `LatentEncoder`: a linear input projection followed by pre-norm
Transformer blocks with gated self-attention, rotary positions over the patch index, and
SwiGLU MLPs. A last, incomplete patch is zero-padded and kept. After an RMS norm, one
summary token (the mean over the valid patches) is prepended. The speaker condition is that
summary token followed by the patch states.

In training, the reference of a clip is built from other clips of the same speaker,
concatenated up to a random length between `train.ref_min_seconds` and
`train.ref_max_seconds`. At inference several reference files can be given and are
concatenated in the same way.

A **Speaker Inversion** embedding is a small learned matrix of
`speaker_inversion_tokens × speaker_dim` values. When one is used, it takes the place of the
whole encoded reference.

### Prefix encoder: the preceding audio of a continuation

The preceding audio has a second `LatentEncoder` of the same structure with its own weights
(`prefix_encoder`). Unlike the speaker reference it gets no summary token: its patch states
keep their position in time, because the model has to continue exactly where that audio
ends.

Positions work as follows. Let `H` be the number of frames of preceding audio that are
given to the model.

- Inside the prefix encoder, rotary positions are patch indices.
- In the diffusion transformer, the key of each prefix patch carries the frame index of the
  first frame of its patch (0, 4, 8, ...), counted from the start of the given audio.
- Target frame `i` has position `H + i`. Without preceding audio, `H` is 0.

Positions are therefore local to what the model is given, not to the original recording:
however long the recording was, the given part starts at 0 and the target follows it
directly.

## Diffusion transformer

The noisy latents are projected to `model_dim` and pass through `num_layers` identical
blocks, an RMS norm and an output projection that starts at zero. The output is the
predicted velocity, zero outside the mask.

Each block (`DiffusionBlock` in `irodori_tts/model.py`) has two sub-layers, joint attention
and a SwiGLU MLP, each wrapped the same way:

```text
h, gate = LowRankAdaLN(x, timestep condition)
x = x + gate * sublayer(h)
```

**Joint attention.** Queries come from the target frames only. Keys and values are the
concatenation of six sequences: the target frames themselves and the five conditions. Every
condition has its own key and value projection in every block (`wk_text` / `wv_text`,
`wk_speaker` / `wv_speaker`, `wk_voice` / `wv_voice`, `wk_style` / `wv_style`, and
`wk_latent` / `wv_latent` for the prefix), so one attention operation mixes self-attention
and cross-attention to all conditions. Queries and keys are RMS-normalized per head, and
the attention output is multiplied by a learned sigmoid gate of the input.

**Positions.** Rotary position embeddings are applied to half of the attention heads, on the
target frames and on the prefix patches, which share one time axis. The other half of the
heads, and the text, speaker, Voice and Style keys, carry no position.

**Dropping a condition.** A condition is removed for a row by clearing its key mask; its
states stay in place. Since the projected keys and values do not depend on the flow time, a
sampler computes them once per run for each guidance branch and reuses them at every step
(`context_kv_cache`).

**Timestep conditioning.** The flow time is embedded sinusoidally and mapped by a
three-layer MLP to a shift, a scale and a gate vector shared by all blocks. `LowRankAdaLN`
(`irodori_tts/layers.py`) refines each of the three per block with a low-rank residual of
rank `adaln_rank` that starts at zero, RMS-normalizes the activations, applies
`x * (1 + scale) + shift`, and returns `tanh(gate)` as the gate of the sub-layer output.

## Duration Predictor

The Duration Predictor (`irodori_tts/duration_predictor.py`) estimates how many frames a
text takes, so that the length of the output does not have to be given. It is a small
network on top of the text condition and is trained after the flow model, which stays
frozen.

**Inputs.** The text states and their token ids, and one vector per other condition: the
first token of the speaker condition (the summary token of an encoded reference, or the
first token of a Speaker Inversion embedding; a learned vector when there is no speaker),
and the mean of the Voice caption states and of the Style caption states (zero when
absent).

**Blocks.** The text states pass through `duration_layers` SwiGLU blocks. Each block is
modulated by the three condition vectors: three projections, all starting at zero, are
summed into a shift, a scale and a gate. The Voice and Style projections have no bias, so an
absent caption contributes exactly nothing.

**Tag-aware token sum.** Each text token predicts its own number of frames (a softplus), and
the prediction for the text is the sum over its tokens. Two kinds of markup do not fit a
plain sum and are handled separately (`irodori_tts/duration_units.py`):

- *Scoped tags take no time but change the time of what they enclose.* The tag tokens add
  no frames. Every plain token inside a scope is multiplied by a rate `exp(alpha)`, where
  `alpha` is predicted from the state of the opening tag and starts at 0 (rate 1). A `[...]`
  unit inside a scope keeps its own frame count. Scopes of different tags multiply, and the
  total log-rate is clamped to ±3; of nested scopes of the same tag only the innermost
  counts; an opening tag without its closing tag applies to the rest of the text.
- *A free-form tag is one event, however many tokens describe it.* The tokens of a closed
  `[...]` span are averaged into one unit that predicts one frame count; they add no frames
  individually. Which tokens contain brackets is stored in a table that is saved with the
  weights.

Before training, a plain token predicts `duration_token_init_frames` frames and a bracket
unit `duration_bracket_init_frames`.

**Output and loss.** The predictor returns `log1p(frames)` and is trained with a Huber loss
against the length of the whole clip.

**At inference** the predicted frame count is multiplied by `duration_scale` and clamped to
the allowed range. For a continuation the predictor reads only the new text, while the flow
model is conditioned on the original and the new text together.

## Rectified flow

`irodori_tts/rf.py`. For a clean latent `x0` and Gaussian noise `z`, the training input is
the straight-line interpolation and the target is its velocity:

```text
x_t = (1 - t) * x0 + t * z        target velocity = z - x0
```

The training time `t` is drawn from a logit-normal distribution, stratified over the batch.
The loss is the squared error averaged over the valid frames of each clip and then over the
batch, so that every clip weighs the same whatever its length.

Sampling integrates the predicted velocity with Euler steps from `t = 0.999` down to 0 (40
uniform steps by default). The optional 24-step schedule combines intervals in the
middle of the grid. Sway Sampling places more steps near the noise end. The sampler
also supports scaling the initial noise (`truncation_factor`) and temporal score
rescaling (`rescale_k`, `rescale_sigma`).

## Classifier-free guidance

Guidance compares the prediction with a condition to the prediction without it and moves
further in that direction. `CfgGuidance` (`irodori_tts/guidance.py`) holds one scale and one
time interval per condition; the RF sampler and MeanFlow distillation both use it.

```text
v = v(all conditions) + Σ_c scale_c * ( v(all conditions) - v(all conditions except c) )
```

| Guided condition | Default scale | Guided for flow times |
| --- | --- | --- |
| text | 3 | 0.5 to 1.0 |
| speaker (reference audio or Speaker Inversion) | 5 | 0.5 to 1.0 |
| Voice caption | 3 | 0.7 to 1.0 |
| Style caption | 5 | 0.7 to 1.0 |
| tags | 5 | 0.7 to 1.0 |

A condition is guided only when its scale is positive and at least one row of the batch has
it. Outside its interval a condition still conditions the model; only the extra guidance
term is switched off. The Voice, Style and tag terms are applied only at high noise (`t ≥
0.7` by default).

**The tag branch.** Tags are part of the text, so dropping the text also drops them. To give
tags their own scale, text guidance is split in two: the words, `v(text without tags) -
v(no text)`, and the tags, `v(full text) - v(text without tags)`. This needs one additional
branch, the text with all tags removed. The branch is evaluated only when it changes the
result, that is, when the tag scale differs from the text scale or the tag interval starts
later than the text interval, and only for rows that contain tags.

**Independent and alternating.** With `cfg_guidance_mode: independent`, every condition
that is guided at a step is evaluated at that step; the conditioned branch and all dropped
branches are stacked into one forward pass, so the batch grows with the number of guided
conditions. With `alternating`, each step evaluates the conditioned branch and the dropped
branch of one guided condition, taking the conditions in turn. The tag term is applied on
the text turn, where the tag branch is evaluated as well (three forward passes instead of
two). This costs less per step and applies each guidance term only on some of the steps.

**Speaker options.** `speaker_uncond_mode: noise` replaces the speaker states of the
speaker-dropped branch by noise instead of masking them. Speaker key/value scaling
(`speaker_kv_scale`) multiplies the speaker keys and values in the attention during the
early, noisy part of sampling.

## MeanFlow

A MeanFlow model (`irodori_tts/meanflow.py`) predicts the *average* velocity over an
interval of flow time, from `t` down to `r`, instead of the velocity at `t`. One evaluation
then replaces many small Euler steps, and generation takes a few steps (4 by default).
Structurally it is the same network with one addition: a second timestep MLP for the
interval length `t - r`, whose last layer starts at zero and whose output is added to the
timestep condition. `model.flow_parameterization` is `meanflow` for such a model, and the
sampler is selected from it automatically.

The MeanFlow model is distilled from a trained RF model:

1. Student and teacher start from the same RF checkpoint. The teacher is frozen.
2. For each row two times are drawn from a logit-normal distribution; the larger is `t`,
   the smaller `r`. With probability `meanflow_anchor_prob` the interval is empty (`r = t`)
   and the target is the ordinary RF velocity.
3. Otherwise the teacher integrates the noisy latent from `t` to `r` in `teacher_steps`
   Euler steps with classifier-free guidance applied (the `meanflow_cfg_*` settings, in
   independent mode). The target is the displacement divided by `t - r`.
4. The student is regressed on the target with a per-clip loss, weighted adaptively.

Only the diffusion transformer of the student is trained. Its condition encoders and
Duration Predictor remain equal to the teacher's. Because the guidance is part of the
target, the student is sampled without guidance: a MeanFlow checkpoint ignores the guidance
and RF sampler options. The provided recipe distills without Voice captions
(`voice_condition_dropout: 1.0`). At inference a Voice caption is accepted only by a
MeanFlow training checkpoint (`.pt`) whose stored `voice_condition_dropout` is below 1. An
exported `.safetensors` MeanFlow checkpoint does not store that setting and always refuses
a Voice caption.

## Training windows

A training clip is at most `sampling.max_clip_frames` long (1500 frames, 60 s), which is
also the limit for one inference pass. Each time a clip is read, one target window is
drawn by `sample_window` in `irodori_tts/dataset.py`.

1. A clip of at most `min_frames` (1 s), and otherwise a share `full_probability` (0.9) of
   the reads, generates **the whole clip without preceding audio**.
2. The remaining reads train **continuation**. The target starts at frame 0 with
   probability `start_probability` (0.1), so that it has no preceding audio either, else at
   a uniformly drawn later frame that leaves at least `min_frames` of target. With the
   defaults, about 9 % of the reads of a clip longer than `min_frames` have preceding audio.
3. The target runs to the end of the clip with probability `target_max_probability` (0.5),
   else its length is drawn uniformly.
4. The preceding audio is the stretch directly before the target, at most
   `max_prefix_frames` long: all of it with probability `prefix_max_probability` (0.5),
   else a uniformly drawn length of at least `min_frames` (all of it when less than
   `min_frames` precedes the target).

The loss covers the target window only. The text is always the text of the whole clip, and
so are the captions and the reference: the model learns to find its place in the text from
the preceding audio. The Duration Predictor is always trained on the length of the whole
clip.

With automatic duration, RF and MeanFlow split text when it exceeds the token limit
or the scaled duration prediction exceeds `max_clip_frames`. They join the generated
segments with 300 ms pauses. Manual duration, an explicit `max_seconds`, continuation
and `split_long_text=False` keep the request to one pass. Continuation uses up to
`max_prefix_frames` of recent audio, shortened as needed to fit the preceding
audio and target into `max_clip_frames` together.

## Condition dropout in training

For classifier-free guidance to work, the model must have seen each condition missing.
Per training row (`irodori_tts/training/condition_dropout.py`):

- **Speaker source.** A row that has both a Voice caption and a reference keeps exactly
  one: the caption with probability `voice_probability_with_reference`, else the reference.
  The chosen source is then dropped with `voice_condition_dropout` or
  `speaker_condition_dropout`. A row never has both, which is why inference accepts only one
  speaker source per request. In a Speaker Inversion run the learned embedding is the
  speaker source of every row.
- **Style caption.** Dropped with `style_condition_dropout`, independently of the speaker
  source. Rows whose text contains a scoped tag can use a different rate
  (`style_condition_dropout_tagged`).
- **Text.** Dropped entirely with `text_condition_dropout`.
- **Tags.** With probability `tag_dropout`, all tags are removed from the text while the
  spoken words stay.
- The preceding audio is never dropped.

## From request to waveform

`InferenceRuntime` (`irodori_tts/inference_runtime.py`) processes a request in four steps:

1. **Plan.** Validate the request and resolve its defaults from the checkpoint.
2. **Prepare.** Normalize and tokenize the text and captions, encode the reference audio,
   load the preceding audio, and fix the target length, from `seconds` or from the Duration
   Predictor.
3. **Generate.** Run one sampler pass for all candidates and all requests of the batch
   (`irodori_tts/generation.py`).
4. **Finish.** Decode each candidate with the codec, cut it where the latent goes flat after
   the end of the speech (`trim_tail`), and embed a
   [SilentCipher](https://github.com/sony/silentcipher) watermark.

A continuation returns only the new audio. To avoid a discontinuity at the seam, the new
latents are decoded together with the last second of the preceding audio, and that second
is cut from the output.

## Initialization from v4.1 weights

Checkpoints of v4.1 and earlier cannot be loaded for inference. The published v4.1 weights
can, however, be the starting point of v5 RF training: `irodori_tts/initialization.py`
renames their tensors to the v5 layout and reports the result.

| v5 module | Initialized from (v4.1) |
| --- | --- |
| `pretrained_text_backbone` | `pretrained_text_backbone` |
| `pretrained_caption_backbone` | a copy of `pretrained_text_backbone` |
| `text_encoder`, `text_norm` | the same names |
| `caption_encoder`, `caption_norm` (Voice) | the same names (the single caption path of v4.1) |
| `style_encoder`, `style_norm` | copies of `caption_encoder`, `caption_norm` |
| `speaker_encoder`, `speaker_norm` | the same names |
| `prefix_encoder`, `prefix_norm` | copies of `speaker_encoder`, `speaker_norm` |
| `wk_voice` / `wv_voice` and `wk_style` / `wv_style` of every block | copies of `wk_caption` / `wv_caption` |
| `wk_latent` / `wv_latent` of every block | newly initialized |
| Everything else in the diffusion transformer | the same names |
| Embedding rows of the 14 control tokens | appended; see `train.special_token_init` |
| `duration_predictor` | not carried over; trained anew in the Duration phase |

Because the prefix encoder is a copy of the speaker reference encoder, its five size
settings must equal the speaker encoder's. The copies are independent parameters from the
first step on. Anything else that is missing, left over or of a different shape is an
error, not a partial load. The run writes what was copied, created and discarded to
`initialization.json` in its output directory.

## Module map

Entry points, in the repository root:

| File | Purpose |
| --- | --- |
| `train.py` | Training, all modes |
| `infer.py` | Command-line inference |
| `gradio_app.py` | Web UI |
| `prepare_manifest.py` | Dataset to latents and training manifest |
| `convert_checkpoint_to_safetensors.py` | Export a training checkpoint or merge a LoRA adapter |
| `quantize_checkpoint.py` | Quantize an exported checkpoint |

The `irodori_tts` package:

| Module | Implements |
| --- | --- |
| `config.py` | `ModelConfig`, `TrainConfig`, `SamplingConfig`; strict config loading |
| `model.py` | `TextToLatentRFDiT`, `JointAttention`, `DiffusionBlock` |
| `encoders.py` | Pretrained backbone wrapper, condition projector, `LatentEncoder` |
| `layers.py` | RMS norm, `LowRankAdaLN`, SwiGLU, timestep embedding, rotary positions, patching |
| `attention.py` | Masked self-attention dispatch for the two latent encoders |
| `conditions.py` | `Conditions`: the encoded conditions and their masks |
| `duration_predictor.py`, `duration_units.py` | Duration Predictor; scope-tag and bracket-unit layout |
| `rf.py` | RF interpolation and timesteps; Euler sampler with guidance |
| `guidance.py` | `CfgGuidance`: scales and intervals |
| `meanflow.py` | Teacher rollout target, MeanFlow loss, few-step sampler |
| `generation.py` | One sampler pass for a batch of rows, including cropping of the preceding audio |
| `request.py` | `SamplingRequest`, `SamplingResult`, request validation, batching key |
| `inference_runtime.py` | `InferenceRuntime`, `RuntimeKey`; the public inference API |
| `reference.py` | Loading and caching reference audio and the preceding audio of a continuation |
| `checkpoint.py` | Checkpoint formats, tokenizer lookup, Hugging Face download, compatibility checks |
| `initialization.py` | Starting weights of a run; the v4.1 to v5 mapping |
| `dataset.py` | Manifest index, dataset with window sampling, collator |
| `tokenizer.py` | Tokenizer wrapper, strict length checks, control tokens |
| `text_normalization.py` | Text normalization and tag handling |
| `token_split.py` | Splitting of the listed single-token words that v5 misreads, at inference |
| `split_dictionary.py` | The list of those words: file format, local copy, download and updates |
| `lora.py` | LoRA presets and adapter loading |
| `speaker_inversion.py` | Speaker Inversion embedding and its file format |
| `quantization.py` | Quantization with torchao and the quantized checkpoint layout |
| `optim.py` | Muon and AdamW parameter groups, learning-rate schedules |
| `codec.py`, `audio_io.py` | DACVAE wrapper; audio file I/O and tail detection |
| `watermark.py` | SilentCipher watermark |
| `devices.py`, `progress.py` | Device and precision helpers; training progress bar |
| `training/` | The steps of a training run; see [training.md](training.md#how-a-run-is-put-together) |
