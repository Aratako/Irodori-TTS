# AGENTS.md

Guidance for coding agents and human contributors working in this repository.

## What this project is

- Irodori-TTS v5: a text-to-speech model, with the code to train it and to run it.
- A rectified-flow diffusion transformer generates continuous DACVAE codec latents (25
  frames per second), conditioned on text, reference audio, a Voice caption, a Style caption
  and, for continuation, the preceding audio. A Duration Predictor sets the output length.
- Training modes: `rf`, `duration_only`, `meanflow_distill`; fine-tuning by full training,
  LoRA or Speaker Inversion.
- Only v5 is supported. v4.1 weights are accepted solely as starting weights of RF training.
- Docs: [README.md](README.md), [docs/architecture.md](docs/architecture.md),
  [docs/training.md](docs/training.md), [docs/inference.md](docs/inference.md),
  [docs/tag_examples.md](docs/tag_examples.md), [docs/parameters.md](docs/parameters.md).

## Environment

Python 3.12+, dependencies managed with `uv` (`pyproject.toml`, `uv.lock`).

```bash
uv sync --extra cpu --extra dev      # or cu128 / rocm / xpu instead of cpu
```

The backend extras are mutually exclusive. Run commands with `uv run --no-sync ...` so the
environment keeps the selected backend. Commands below are run from the repository root.

## Map of the code

Entry points (repository root). `train.py` and `infer.py` are thin scripts over
`irodori_tts/`; the other four hold their own logic (the user interface, manifest building,
the LoRA merge, the quantization command line).

| File | Purpose |
| --- | --- |
| `train.py` | Training; calls the modules of `irodori_tts/training/` in order |
| `infer.py` | Command-line inference; options are generated from dataclass fields |
| `gradio_app.py` | Web UI over the same runtime |
| `prepare_manifest.py` | Dataset to latents and JSONL manifest |
| `convert_checkpoint_to_safetensors.py` | Export a `.pt` checkpoint or merge a LoRA adapter |
| `quantize_checkpoint.py` | Quantize an exported checkpoint |

Where to make which kind of change:

| Change | Files |
| --- | --- |
| Model architecture | `irodori_tts/model.py`, `encoders.py`, `layers.py`, `duration_predictor.py`, `duration_units.py` |
| Config fields and validation | `irodori_tts/config.py`, `irodori_tts/training/config_checks.py` |
| Sampling and guidance | `irodori_tts/rf.py`, `meanflow.py`, `guidance.py`, `generation.py` |
| Inference requests and runtime | `irodori_tts/request.py`, `inference_runtime.py`, `reference.py` |
| Checkpoint formats, loading, export | `irodori_tts/checkpoint.py`, `initialization.py`, `convert_checkpoint_to_safetensors.py` |
| Data, tokenization, text | `irodori_tts/dataset.py`, `tokenizer.py`, `text_normalization.py`, `prepare_manifest.py` |
| Words that v5 misreads as one token | `irodori_tts/token_split.py`, `split_dictionary.py`; the words themselves are in the [irodori-v5-split-dict](https://github.com/Rose3a/irodori-v5-split-dict) repository |
| Training options | `irodori_tts/training/cli.py` |
| Which base checkpoint a run may start from | `irodori_tts/training/checkpoint_init.py` |
| Train/validation split, samplers, resume position in the data | `irodori_tts/training/data.py` |
| Speaker source and condition dropout per training row | `irodori_tts/training/condition_dropout.py` |
| Training checkpoint files, their names and retention | `irodori_tts/training/checkpoints.py` |
| Training loop, losses, logging | `irodori_tts/training/loop.py`, `step.py`, `losses.py`, `reporting.py` |
| What a mode trains; model and optimizer setup | `irodori_tts/training/freezing.py`, `model_setup.py`, `irodori_tts/optim.py` |
| LoRA, Speaker Inversion, quantization | `irodori_tts/lora.py`, `speaker_inversion.py`, `quantization.py` |

`irodori_tts/training/__init__.py` lists the training modules in the order a run goes
through them. `docs/architecture.md` has a module map of the whole package.

Tests live in `tests/`, one file per area (`test_model.py`, `test_training_config.py`,
`test_lora.py`, ...). `tests/support.py` builds tiny models, tokenizers and checkpoints; use
it instead of real weights. `tests/test_end_to_end.py` is the one slow test: it runs the
command-line scripts as subprocesses on a tiny model.

## Commands

```bash
# Whole test suite (unit tests and the end-to-end test; no GPU or network needed)
uv run --no-sync python -m unittest discover -s tests

# One test file, one test class, one test
uv run --no-sync python -m unittest tests.test_model
uv run --no-sync python -m unittest tests.test_lora.LoraPresetTests
uv run --no-sync python -m unittest tests.test_lora.LoraPresetTests.test_every_preset_is_pinned

# The end-to-end test alone (the slow one)
uv run --no-sync python -m unittest tests.test_end_to_end

# Lint and format (line length 100; settings in pyproject.toml)
uv run --no-sync ruff check .
uv run --no-sync ruff format .
```

Tests run without setting `PYTHONPATH`. A few tests are skipped without CUDA.

Inference (downloads the checkpoint, the codec and the watermark model; `--checkpoint`
takes a local file instead):

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --text "こんにちは。" --style-caption "明るく元気に話す" \
  --output-wav outputs/sample.wav
```

When asked to write the text, tags or captions of a synthesis (for example to generate
samples or voice lines), read the skill in
[skills/irodori-tts/SKILL.md](skills/irodori-tts/SKILL.md) first and follow it: it explains
how to write tags and captions that the model follows, with wordings and amounts for
different situations. [docs/inference.md](docs/inference.md)
is the full guide for people and [docs/tag_examples.md](docs/tag_examples.md) has about 100
texts to start from. What matters most:

- Most of the training data is tagged, so text without tags tends to sound flat. Start the
  text with a delivery tag of two or three comma-separated descriptors, such as
  `[calm, measured narration]`, and put sound tags such as `[soft inhalation]` or `[pause]`
  at phrase boundaries.
- Tags and their descriptors are written in English, also for Japanese text. Prefer wordings
  from [docs/tags.csv](docs/tags.csv) (tier 1 is the most frequent) over invented ones.
- The seven scoped tags (`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`,
  `<forceful>`) need their closing tag.
- A request takes its voice from reference audio or from a Voice caption, not both.

Without the released weights, the end-to-end test (`tests/test_end_to_end.py`) is the
reference for a complete train, export and infer run on a tiny model; `tests/support.py`
builds the pieces.

Training smoke run (a few steps of the real model; needs a manifest, see
`docs/training.md`). For changes to training code, prefer the tiny-model tests.

```bash
uv run --no-sync python train.py \
  --config configs/train_v5_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/smoke \
  --max-steps 20 --batch-size 1 --gradient-accumulation-steps 1 \
  --num-workers 0 --log-every 1 --gradient-checkpointing --no-wandb
```

Every script supports `--help`.

## Invariants

Breaking one of these breaks released checkpoints or users' configs. Do not change them as
a side effect of another change.

1. **Parameter names and registration order.** Released checkpoints are loaded by tensor
   name, and optimizer state in training checkpoints is positional, following
   `named_parameters()` order. Do not rename, reorder, add or remove parameters or
   persistent buffers of `TextToLatentRFDiT` and its submodules. Some names are historical
   (`caption_encoder` is the Voice projector, `wk_latent` projects the preceding audio); keep
   them. `tests/test_model.py` (`test_registration_order_and_copied_initial_values`) pins
   the order.
2. **Strict configuration.** Config files and the configs stored in checkpoints are
   validated against the dataclasses: an unknown key or a wrongly typed value is an error.
   Never add silent fallbacks or aliases for old keys.
3. **No silent truncation of inputs.** Token limits apply per inference pass. Automatic
   splitting may divide an overlong transcript into chunks. Each chunk and each caption
   must fit its token limit. Reject overlong transcripts when splitting is disabled or
   impossible. Training clips over `sampling.max_clip_frames` are errors. Inference bounds
   the generated duration and may crop preceding audio to fit the continuation window.
4. **v5 only.** Only v5 checkpoints load. The reader of the published v4.1 weights in
   `irodori_tts/initialization.py` exists to start RF training and for nothing else.
5. **Public inference API.** The names in `__all__` of `irodori_tts.inference_runtime`
   (`InferenceRuntime` with `from_key` / `synthesize` / `synthesize_batch`, `RuntimeKey`,
   `SamplingRequest`, `SamplingResult`, `batch_compatibility_key`, `get_cached_runtime`,
   `clear_cached_runtime`, `default_runtime_device`, `list_available_runtime_devices`,
   `list_available_runtime_precisions`, `download_hf_checkpoint`, `save_wav`) are used by
   an external server project. Keep them importable from that module with the same roles.
6. **Random draws in training.** Seeded runs depend on the order and number of random
   draws; the docstrings in `irodori_tts/training/step.py` and `condition_dropout.py`
   state the order. Changing it changes every seeded run.
7. **Example configs are recipes.** `configs/*.yaml` must start a run of their mode with the
   current code and must not contain machine-specific or account-specific values;
   `tests/test_configs.py` checks both.

## Conventions

- Comments and docstrings are in English and explain *why* (a constraint, a unit, a
  non-obvious consequence), not what the next line does. Do not describe the history of the
  code in comments.
- No compatibility shims: no version switches, no aliases or re-exports for old names, no
  options kept "just in case". If something is replaced, the old form is removed.
- Fail loudly: validate early and raise an error that names the offending key or file,
  rather than falling back to a default.
- Units are part of names: `*_frames` are latent frames, `*_seconds` seconds, `*_len` token
  counts. Flow time `t` is 1 at noise and 0 at data.
- Tests are organized by area. Add a test to the file of the area you change; add a new
  `tests/test_<area>.py` only for a new area. Use `unittest` and the fixtures of
  `tests/support.py`.
- `ruff check` and `ruff format` must pass.
- Keep the docs in step with the code: a new or changed setting belongs in
  `docs/parameters.md`, a changed behavior in the guide that describes it.

## Common tasks

**Add a training config field.** Add it to `TrainConfig` (or `ModelConfig` /
`SamplingConfig`) in `irodori_tts/config.py` with its default and a comment if the meaning
is not obvious; validate it in `irodori_tts/training/config_checks.py`; document it in
`docs/parameters.md`; add it to the example configs only if a recipe needs a non-default
value. Two places do not pick a new `TrainConfig` field up by themselves: add it to
`INFERENCE_CONFIG_KEYS` in `irodori_tts/checkpoint.py` if inference must read it from an
exported checkpoint (an export stores only those keys of the train config), and to
`MEANFLOW_RESUME_OBJECTIVE_FIELDS` in `irodori_tts/training/config_checks.py` if it changes
the MeanFlow distillation target.

A new `ModelConfig` field is *not* rejected for existing checkpoints: a key that a
checkpoint does not store takes the dataclass default (only unknown keys are errors). The
default must therefore reproduce the behavior of every released checkpoint exactly. Also
add the field to `_V5_ONLY` in `irodori_tts/initialization.py` (unless v4.1 configs have
it), or the published v4.1 weights are not recognized any more. Removing or renaming a
field makes every existing checkpoint fail to load (unknown key).

**Add a `train.py` option.** Add one `add_argument` in `build_parser`
(`irodori_tts/training/cli.py`) whose `dest` is the `TrainConfig` field name and whose
default is `None`, so that an omitted option leaves the config value alone.
`tests/test_training_config.py` (`test_options_have_no_default_of_their_own`,
`test_every_option_sets_its_train_config_field`) checks the mapping.

**Add an `infer.py` option.** Add the field to `SamplingRequest` (`irodori_tts/request.py`)
or `RuntimeKey` (`irodori_tts/inference_runtime.py`), then one `_add(...)` or
`_add_flag(...)` call in `infer.py`; the option takes its name and default from the field.
`tests/test_inference_cli.py`
(`test_every_option_sets_one_field_and_every_field_has_an_option`) fails if a field has no
option or an option sets no field. Add a control to `gradio_app.py` if it should be in the
UI, and decide whether the field belongs in `batch_compatibility_key`.

**Add a LoRA preset.** Add a regular expression over full module names to
`LORA_TARGET_PRESETS` in `irodori_tts/lora.py`. `tests/test_lora.py`
(`LoraPresetTests`) pins the set of modules every preset matches and fails for a preset
without a pinned set; add the expected set there. The same pattern applies to quantization
profiles (`irodori_tts/quantization.py`, `tests/test_quantization.py`).

**Change the model without breaking checkpoints.** Changes that keep every parameter and
persistent buffer (name, shape, order) are safe: restructuring `forward`, moving code between
functions, non-persistent buffers. Anything that adds, removes, renames, reshapes or
reorders parameters is a new checkpoint format: existing weights stop loading and optimizer
state stops matching. If that is intended, it needs an explicit migration path through
`irodori_tts/initialization.py` and updated example configs and docs. Run
`tests.test_model`, `tests.test_checkpoint`, `tests.test_initialization` and
`tests.test_end_to_end` after any change to the model.

**Change request handling at inference.** Validation lives in `irodori_tts/request.py`
(pure functions that turn request fields into a `RequestPlan`); loading and generation in
`inference_runtime.py` and `generation.py`. `tests/test_inference_runtime.py` and
`tests/test_generation.py` cover them with a tiny model and a dummy codec.
