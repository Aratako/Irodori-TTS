# Parameter reference

This document lists every setting of Irodori-TTS v5: the three sections of a training
config, the options of each command-line script, and the fields of the Python inference
API. Defaults are the values in the code. For what the settings act on, see
[architecture.md](architecture.md); for how to use them in a training run, see
[training.md](training.md).

Units used throughout:

- A **frame** is one latent vector of the audio codec. There are 25 frames per second of
  audio, so 1500 frames are 60 seconds.
- A **token** is one unit of the text tokenizer. Token limits (`max_*_len`) count tokens,
  including the BOS token and, for captions, the `Voice: ` / `Style: ` prefix.
- **Flow time** `t` runs from 1 (pure noise) to 0 (audio). Guidance intervals and timestep
  settings are expressed in it.

## Where settings live

| Setting | Defined in | Set by |
| --- | --- | --- |
| Model architecture | `ModelConfig` | `model` section of the config file |
| Training windows | `SamplingConfig` | `sampling` section of the config file |
| Training run | `TrainConfig` | `train` section of the config file, or a `train.py` option |
| What inference loads | `RuntimeKey` | `infer.py` option, Gradio control, or Python |
| One utterance to synthesize | `SamplingRequest` | `infer.py` option, Gradio control, or Python |

A config file is YAML with the top-level keys `model`, `train` and `sampling`. All three are
validated strictly: an unknown key, a key in the wrong section, or a value of the wrong type
(for example `null` for a number) stops the run with an error that names the key. A key that
is left out takes the default listed here. `train.py` writes the resolved configuration to
`config.json` in the output directory; that file can itself be passed to `--config`.

## Model configuration (`model`)

The `model` section fills `ModelConfig` (`irodori_tts/config.py`). It describes the network,
so it is stored in every checkpoint and a checkpoint can only be loaded into a model with
the same sizes. The defaults are the Small model; the example configs repeat them
explicitly. When you fine-tune released weights, copy the `model` section of the matching
example config and change only `use_duration_predictor` where a training mode asks for it.

### Latents and diffusion transformer

| Key | Default | Description |
| --- | --- | --- |
| `latent_dim` | `32` | Values per latent frame. It must equal the latent dimension of the codec; inference refuses a codec that differs. |
| `model_dim` | `1280` | Width of the diffusion transformer. |
| `num_layers` | `12` | Number of diffusion blocks. |
| `num_heads` | `20` | Attention heads of a diffusion block. `model_dim / num_heads` must be an even integer (rotary positions). |
| `mlp_ratio` | `2.875` | Hidden width of the SwiGLU MLP of a diffusion block, as a multiple of `model_dim`. |
| `timestep_embed_dim` | `512` | Size of the sinusoidal embedding of the flow time (and, in a MeanFlow model, of the interval length). |
| `adaln_rank` | `192` | Rank of the low-rank refinement in the adaptive normalization of each block (clamped to `[1, model_dim]`). |
| `norm_eps` | `1e-05` | Epsilon of every RMS normalization. The example configs do not set it. |
| `dropout` | `0.0` | Residual dropout of the diffusion blocks and of the two latent encoders. Not set in the example configs. |
| `flow_parameterization` | `rf_velocity` | `rf_velocity` (the model predicts the instantaneous velocity) or `meanflow` (the average velocity over an interval). `meanflow` is valid only with `train_mode: meanflow_distill`, which also sets it by itself. |

### Text and caption encoders

| Key | Default | Description |
| --- | --- | --- |
| `text_tokenizer_repo` | `sbintuitions/modernbert-ja-310m` | Hugging Face repository of the pretrained backbone and its tokenizer. The text encoder and the caption encoder each hold their own copy of this backbone. |
| `text_encoder_revision` | `77675fc96a7e445e982e2ba90246b816efc74ec6` | Revision of that repository, pinned so that the tokenizer and the backbone architecture stay reproducible. `null` follows the repository head. |
| `text_vocab_size` | `102400` | Vocabulary size of the backbone before the control tokens are appended. |
| `text_special_tokens` | the 14 tag tokens | Control tokens appended to the vocabulary, in this order: the opening and closing token of each of the seven scoped tags. Their ids follow the base vocabulary. A checkpoint can never drop or reorder them. |
| `text_add_bos` | `true` | Prepend the tokenizer's BOS token to the text and to both captions. |
| `text_dim` | `512` | Width of the text condition (output of the text projector). |
| `caption_dim` | `512` | Width of the Voice caption and Style caption conditions. |
| `pretrained_projector_hidden_ratio` | `2.0` | Hidden width of the residual MLP of a condition projector, as a multiple of its output width. |
| `pretrained_projector_dropout` | `0.0` | Dropout inside that residual MLP. |

### Speaker reference encoder

| Key | Default | Description |
| --- | --- | --- |
| `speaker_dim` | `768` | Width of the speaker reference encoder and of the speaker condition. A Speaker Inversion embedding has this width. |
| `speaker_layers` | `8` | Transformer blocks of the speaker reference encoder. |
| `speaker_heads` | `12` | Attention heads of the speaker reference encoder. |
| `speaker_mlp_ratio` | `2.6` | MLP ratio of the speaker reference encoder. |
| `speaker_patch_size` | `4` | Latent frames merged into one input token of the speaker reference encoder (4 frames are 160 ms). |

### Prefix encoder (preceding audio of a continuation)

| Key | Default | Description |
| --- | --- | --- |
| `prefix_dim` | `768` | Width of the prefix encoder and of the prefix condition. |
| `prefix_layers` | `8` | Transformer blocks of the prefix encoder. |
| `prefix_heads` | `12` | Attention heads of the prefix encoder. `prefix_dim / prefix_heads` must be an even integer. |
| `prefix_mlp_ratio` | `2.6` | MLP ratio of the prefix encoder. |
| `prefix_patch_size` | `4` | Latent frames merged into one input token of the prefix encoder. |

### Duration Predictor

| Key | Default | Description |
| --- | --- | --- |
| `use_duration_predictor` | `false` | Whether the model has a Duration Predictor. `false` for RF training (`train_mode: rf` without LoRA or Speaker Inversion refuses `true`), `true` for `duration_only`, and for MeanFlow, LoRA and Speaker Inversion on a base that has one. |
| `duration_hidden_dim` | `1024` | Width of the Duration Predictor. |
| `duration_layers` | `3` | Number of blocks of the Duration Predictor. |
| `duration_dropout` | `0.1` | Dropout inside the Duration Predictor. |
| `duration_token_init_frames` | `8.2` | Frames a plain text token predicts before training (the bias of the output layer). |
| `duration_bracket_init_frames` | `13.0` | Frames a `[...]` unit predicts before training. |

The 14 default `text_special_tokens` are `<whisper>`, `</whisper>`, `<emphasis>`,
`</emphasis>`, `<soft>`, `</soft>`, `<fast>`, `</fast>`, `<slow>`, `</slow>`, `<stress>`,
`</stress>`, `<forceful>`, `</forceful>`.

## Clip window sampling (`sampling`)

The top-level `sampling` section fills `SamplingConfig`. All lengths are latent frames (25
per second). It decides which part of a clip a training read generates and how much
preceding audio it is given; [architecture.md](architecture.md#training-windows) describes
the procedure. The section is stored in the checkpoint: inference reads `max_clip_frames`,
`max_prefix_frames` and `min_frames` from it, and a resumed run must use the same values.

| Key | Default | Description |
| --- | --- | --- |
| `max_clip_frames` | `1500` | Longest clip accepted in training, and therefore the longest audio generated in one pass (1500 frames are 60 s). A continuation keeps preceding audio plus target within this length. |
| `max_prefix_frames` | `1500` | Longest preceding audio the prefix encoder is given, in training and at inference. |
| `min_frames` | `25` | Shortest target. A sampled stretch of preceding audio is at least this long, unless less audio precedes the target. Clips of this length or shorter are always generated whole. |
| `full_probability` | `0.9` | Probability that a training read generates the whole clip without preceding audio. The remaining reads train continuation. |
| `start_probability` | `0.1` | Within a continuation read: probability that the target starts at frame 0 (so it has no preceding audio); otherwise the start is uniform over the rest of the clip. |
| `target_max_probability` | `0.5` | Within a continuation read: probability that the target runs to the end of the clip; otherwise its length is uniform between `min_frames` and the rest of the clip. |
| `prefix_max_probability` | `0.5` | Within a continuation read: probability that all the audio before the target (up to `max_prefix_frames`) is given; otherwise the length is uniform between `min_frames` and that maximum. |

## Training configuration (`train`) and `train.py` options

The `train` section fills `TrainConfig`. The *Option* column names the `train.py` option
that overrides the key; `-` means the key can only be set in the config file. An option that
is not given leaves the config value unchanged. Boolean options come in pairs (`--x` /
`--no-x`).

### Options that are not config keys

| Option | Default | Description |
| --- | --- | --- |
| `--config` | (required) | Required. The config file: YAML with the `model`, `train` and `sampling` sections (or the `config.json` a run wrote). |
| `--device` | `cuda` | Training device. Defaults to `cuda` when available, else `cpu`. Under `torchrun`, `cuda` gives each process its own GPU and `cpu` uses the Gloo backend. |
| `--resume` | - | Continue a run from a training checkpoint: a `.pt` file, or a LoRA checkpoint directory. Restores weights, optimizer, schedule, step and data position. |
| `--init-checkpoint` | - | Start a new run from the weights of a checkpoint (`.pt` or `.safetensors`): a v5 checkpoint, or the published v4.1 weights for RF training. Optimizer and step start fresh. |

### Run and data

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `train_mode` | `--train-mode` | `rf` | The objective: `rf` trains the flow model, `duration_only` trains the Duration Predictor on a frozen model, `meanflow_distill` distills a few-step student from a frozen RF teacher. |
| `manifest_path` | `--manifest` / `--manifest-path` | (required) | JSONL manifest written by `prepare_manifest.py`. Required, here or with `--manifest`. |
| `output_dir` | `--output-dir` | `outputs/irodori_tts` | Directory of the run: `config.json`, `initialization.json` and the checkpoints. |
| `max_steps` | `--max-steps` | `200000` | Optimizer steps of the run; also the end of the `cosine` / `wsd` schedule. |
| `seed` | `--seed` | `0` | Seed of the train/validation split, the data order, the window sampling and the model-side random draws (each DDP rank adds its rank). |
| `batch_size` | `--batch-size` | `8` | Clips per micro-batch on each process. Set it for your GPU memory. |
| `gradient_accumulation_steps` | `--gradient-accumulation-steps` | `1` | Micro-batches per optimizer step. The effective batch size is `batch_size` x this value x the number of processes. |
| `num_workers` | `--num-workers` | `2` | Data loader worker processes per training process. |
| `dataloader_persistent_workers` | - | `false` | Keep the workers alive between epochs. Ignored with `num_workers: 0`. |
| `dataloader_prefetch_factor` | - | `2` | Batches each worker prepares in advance. |
| `dataloader_cuda_prefetch` | - | `false` | Move the next batch to the GPU while the current one trains. Ignored off CUDA. |
| `length_bucket_enabled` | - | `false` | Build batches from clips of similar length to reduce padding. The epoch is still a random permutation: it is cut into windows, and only clips inside a window are sorted by length. |
| `length_bucket_window_batches` | - | `64` | Size of such a window, in batches. Larger windows pad less but make batches more uniform in length. |
| `length_repeat` | - | `null` | Extra reads of long clips per epoch: `[[750, 4]]` reads every clip longer than 750 frames four times, each read with its own window, reference, captions and tag dropout. Several rules may be given; the largest matching threshold wins. It cannot change on resume. |

### Precision, memory and compilation

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `precision` | `--precision` | `bf16` | `bf16` runs the forward pass under bfloat16 autocast; weights and optimizer state stay in FP32. Falls back to `fp32` off CUDA or on a GPU without bfloat16. |
| `allow_tf32` | `--tf32` / `--no-tf32` | `false` | Allow TF32 matmul and cuDNN kernels on CUDA (faster, slightly less precise). |
| `compile_model` | `--compile-model` / `--no-compile-model` | `false` | Wrap the training model in `torch.compile(dynamic=True)`. |
| `gradient_checkpointing` | `--gradient-checkpointing` / `--no-gradient-checkpointing` | `false` | Recompute block activations in the backward pass instead of storing them (diffusion blocks, and the text backbones in `rf` mode). Saves memory at the cost of time. |
| `gradient_checkpointing_store_every` | - | `0` | With gradient checkpointing: keep the activations of one of every N diffusion blocks, trading memory back for speed. `0` checkpoints every block. |

### Optimizer and learning-rate schedule

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `optimizer` | `--optimizer` | `muon` | `muon` (Muon for matrix weights, AdamW for embeddings, biases, norms and output projections) or `adamw`. Speaker Inversion has no matrix weight: a default `muon` becomes `adamw`, an explicit `muon` is an error. |
| `learning_rate` | `--lr` | `0.0001` | Learning rate of everything outside the pretrained backbones. |
| `pretrained_text_encoder_learning_rate` | `--pretrained-text-encoder-learning-rate` | `1e-05` | Learning rate of the text and caption backbones. The schedule multiplies it like the main rate. |
| `pretrained_text_encoder_optimizer` | `--pretrained-text-encoder-optimizer` | `adamw` | Optimizer of the backbone matrices: `adamw`, or `muon` (which requires `optimizer: muon`). Embeddings, norms and biases stay on AdamW. |
| `weight_decay` | `--weight-decay` | `0.01` | Weight decay. Biases, normalization weights, AdaLN projections and output projections are never decayed. |
| `adam_beta1` | `--adam-beta1` | `0.9` | AdamW beta1 (also of the AdamW part of `muon`). |
| `adam_beta2` | `--adam-beta2` | `0.999` | AdamW beta2. |
| `adam_eps` | `--adam-eps` | `1e-08` | AdamW epsilon. |
| `muon_momentum` | `--muon-momentum` | `0.95` | Momentum of Muon. |
| `muon_adjust_lr_fn` | - | `match_rms_adamw` | How Muon scales its learning rate by matrix shape: `match_rms_adamw` or `original`. |
| `grad_clip_norm` | - | `1.0` | Global gradient-norm clip applied before every optimizer step. |
| `lr_scheduler` | `--lr-scheduler` | `none` | `none` (constant), `cosine` (linear warmup, cosine decay to `min_lr_scale` at `max_steps`) or `wsd` (warmup, `stable_steps` at the full rate, then the same decay). |
| `warmup_steps` | `--warmup-steps` | `0` | Linear warmup steps of `cosine` and `wsd`. |
| `stable_steps` | `--stable-steps` | `0` | Steps at the full rate after the warmup (`wsd` only). |
| `min_lr_scale` | `--min-lr-scale` | `0.01` | Final learning rate as a fraction of the configured rate. |

### Text limits and control tokens

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `max_text_len` | `--max-text-len` | `1024` | Text token limit stored in the checkpoint. Longer training texts are errors. At inference the limit applies to each pass. |
| `max_voice_len` | - | `256` | Token limit of a Voice caption, including its `Voice: ` prefix. |
| `max_style_len` | - | `256` | Token limit of a Style caption, including its `Style: ` prefix. |
| `special_token_init` | - | `null` | For RF training that appends control tokens the starting weights do not have: for each new token, the existing vocabulary tokens whose embedding rows are averaged to initialize it. Tokens without an entry start at the mean of all rows. Every listed name must be a single token of the base vocabulary. |

### Conditions and dropout

These settings shape what the RF model and the MeanFlow student see. The Duration Predictor
has its own rates (next table).

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `voice_probability_with_reference` | - | `0.25` | A row that has both a Voice caption and a reference keeps exactly one as its speaker source: the caption with this probability, the reference otherwise. |
| `voice_condition_dropout` | - | `0.1` | Probability of dropping the Voice caption of a row that uses it. The MeanFlow recipe sets `1.0`: the student is distilled without Voice captions. Inference with a MeanFlow training checkpoint (`.pt`) accepts a Voice caption only when this stored value is below 1; an exported `.safetensors` does not store it. |
| `speaker_condition_dropout` | `--speaker-condition-dropout` | `0.1` | Probability of dropping the reference of a row that uses it. |
| `style_condition_dropout` | - | `0.1` | Probability of dropping the Style caption, drawn independently of the speaker source. |
| `style_condition_dropout_tagged` | - | `null` | Style dropout of rows whose text still contains a scoped tag, replacing `style_condition_dropout` for them. If your Style captions repeat what a scoped tag already says, a higher rate here makes the tag the only carrier of that information more often. `null` uses the same rate for all rows. |
| `text_condition_dropout` | `--text-condition-dropout` | `0.1` | Probability of dropping the whole text (the unconditional branch of text guidance). |
| `tag_dropout` | `--tag-dropout` | `0.1` | Probability of removing every `[...]` and `<...>` tag from a training text while keeping the spoken words (the tag-drop branch of tag guidance). Rows whose text would become empty keep their tags. |
| `ref_min_seconds` | `--ref-min-seconds` | `1.0` | A training reference is built by concatenating other clips of the same speaker until a length drawn between `ref_min_seconds` and `ref_max_seconds` is reached. |
| `ref_max_seconds` | `--ref-max-seconds` | `120.0` | Upper end of that range and hard cap of the reference. Stored in the checkpoint as the default reference cap at inference. `<= 0` turns the concatenation off (one clip of the speaker is used). |

### RF timesteps

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `timestep_logit_mean` | - | `0.0` | Mean of the logit-normal distribution of the RF training time (stratified over the batch). |
| `timestep_logit_std` | - | `1.0` | Standard deviation of that distribution. |
| `timestep_min` | - | `0.001` | Lower clamp of the sampled time. |
| `timestep_max` | - | `0.999` | Upper clamp of the sampled time. |

### Duration Predictor training

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `duration_loss_weight` | `--duration-loss-weight` | `1.0` | Weight of the duration loss when it is trained jointly with the RF loss (LoRA on a base with a Duration Predictor). In a Speaker Inversion run the predictor is frozen and the weight only changes the logged loss. |
| `duration_huber_delta` | `--duration-huber-delta` | `0.1` | Delta of the Huber loss on `log1p(frames)`. |
| `duration_speaker_dropout` | `--duration-speaker-dropout` | `0.1` | Probability that the Duration Predictor does not see the reference of a row. |
| `duration_voice_dropout` | `--duration-voice-dropout` | `0.1` | The same for the Voice caption. |
| `duration_style_dropout` | `--duration-style-dropout` | `0.1` | The same for the Style caption. |

### MeanFlow distillation

Used with `train_mode: meanflow_distill` only. A resumed run must keep every setting that
defines the target (the teacher, the interval distribution, the guidance, the loss weighting
and the condition dropout); the settings marked *free on resume* may change.

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `teacher_checkpoint` | - | `null` | The RF checkpoint (`.pt` or `.safetensors`) that is the frozen teacher and the starting weights of the student. Required. |
| `teacher_steps` | - | `40` | Euler steps of the teacher over each sampled interval. |
| `meanflow_anchor_prob` | - | `0.5` | Share of rows that use a zero-length interval, for which the target is the plain RF velocity and no teacher rollout is needed. |
| `meanflow_time_logit_mean` | - | `0.4` | Mean of the logit-normal distribution both interval ends are drawn from. |
| `meanflow_time_logit_std` | - | `1.0` | Standard deviation of that distribution. |
| `meanflow_adaptive_weight_power` | - | `0.5` | Exponent `p` of the adaptive loss weight `(loss + eps)^-p` per utterance. |
| `meanflow_adaptive_weight_eps` | - | `0.001` | The `eps` of that weight. |
| `meanflow_cfg_text_scale` | - | `3.0` | Teacher guidance scale of the text. |
| `meanflow_cfg_tag_scale` | - | `5.0` | Teacher guidance scale of the tags. |
| `meanflow_cfg_speaker_scale` | - | `5.0` | Teacher guidance scale of the reference audio. |
| `meanflow_cfg_voice_scale` | - | `3.0` | Teacher guidance scale of the Voice caption. |
| `meanflow_cfg_style_scale` | - | `5.0` | Teacher guidance scale of the Style caption. |
| `meanflow_cfg_min_t` | - | `0.5` | Text and reference are guided for flow times in `[meanflow_cfg_min_t, meanflow_cfg_max_t]` (t = 1 is noise). |
| `meanflow_cfg_max_t` | - | `1.0` | Upper end of every guidance interval. |
| `meanflow_cfg_min_t_voice` | - | `0.7` | Lower end of the Voice caption guidance interval. |
| `meanflow_cfg_min_t_style` | - | `0.7` | Lower end of the Style caption guidance interval. |
| `meanflow_cfg_min_t_tag` | - | `0.7` | Lower end of the tag guidance interval. |
| `meanflow_teacher_chunk_size` | - | `8` | Rows rolled out together on the teacher. Lower it when the teacher runs out of memory. *Free on resume.* |
| `meanflow_teacher_branch_batch_size` | - | `1` | Dropped-condition branches evaluated in one teacher forward (1 to 5). *Free on resume.* |
| `meanflow_teacher_fuse_base_branch` | - | `false` | Evaluate the conditioned branch together with the first group of dropped branches: one teacher forward less per Euler step, more memory. *Free on resume.* |
| `meanflow_compile_teacher` | - | `false` | Compile the teacher's velocity function with `torch.compile`. *Free on resume.* |
| `meanflow_teacher_device_offset` | - | `0` | `0` keeps each teacher on its student's GPU. A positive value puts the teacher of local rank `i` on `cuda:(i + offset)`; the offset must be at least the number of student processes. *Free on resume.* |

### LoRA

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `lora_enabled` | `--lora` / `--no-lora` | `false` | Train a LoRA adapter (PEFT) instead of the full model. Requires `--init-checkpoint` with a v5 RF checkpoint. |
| `lora_r` | `--lora-r` | `16` | LoRA rank. |
| `lora_alpha` | `--lora-alpha` | `32` | LoRA scaling numerator (`alpha / r` scales the update). |
| `lora_dropout` | `--lora-dropout` | `0.0` | Dropout on the LoRA input. |
| `lora_bias` | `--lora-bias` | `none` | Biases trained beside the LoRA weights: `none` or `all`. PEFT's `lora_only` is refused, because the saved adapter would not contain the biases it trained. |
| `lora_target_modules` | `--lora-target-modules` | `diffusion_attn` | Modules that receive an adapter: a preset name (see below), a regular expression over module names, or a comma-separated list (YAML: also a list) of module-name suffixes. |
| `lora_modules_to_save` | `--lora-modules-to-save` | `auto` | Modules trained in full and saved with the adapter: `auto` (the Duration Predictor, if the model has one), `none` / `null`, or a comma-separated list (YAML: also a list). |

Presets of `lora_target_modules` (defined in `irodori_tts/lora.py`). The Duration Predictor
is in no preset; `lora_modules_to_save` trains it in full instead.

| Preset | Modules that receive an adapter |
| --- | --- |
| `diffusion_attn` | Every attention projection of the diffusion blocks: query, key, value, output and gate, and the key/value projections of each condition. The default. |
| `diffusion_attn_mlp` | `diffusion_attn` plus the MLPs of the diffusion blocks. |
| `diffusion_full` | The whole diffusion transformer: timestep embedding, input and output projections, and the attention, MLP and adaptive-normalization projections of every block. |
| `adaln` | The adaptive-normalization projections of the diffusion blocks. |
| `conditioning` | Where conditions enter: the timestep embedding, the input projections of the two latent encoders, the condition projectors, and the per-condition key/value projections of the blocks. |
| `speaker_attn_mlp` | The speaker reference encoder (input projection, attention, MLPs). |
| `pretrained_backbone_attn` | The attention layers of the text and caption backbones. |
| `pretrained_backbone_attn_mlp` | The attention and MLP layers of the text and caption backbones. |
| `all_attn` | Attention of the diffusion blocks, of both latent encoders and of both backbones. |
| `all_attn_mlp` | `all_attn` plus the MLPs of those modules and the input projections of the latent encoders. |
| `all_linear` | Every Linear layer outside the Duration Predictor. |

The two `pretrained_backbone_*` presets, and the backbone part of the `all_*` presets, match
the layer names of ModernBERT-style and T5Gemma 2 backbones. Another backbone that the model
can load is not covered by them; name its modules with a regular expression instead.

When a LoRA run is resumed, the adapter settings are taken from the checkpoint. Settings
that the config file or the command line also names must agree with it.

### Speaker Inversion

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `speaker_inversion_enabled` | `--speaker-inversion` / `--no-speaker-inversion` | `false` | Train only a learned speaker embedding on a frozen model. Requires `train_mode: rf` and `--init-checkpoint` with a v5 RF checkpoint; cannot be combined with LoRA or `--resume`. |
| `speaker_inversion_tokens` | `--speaker-inversion-tokens` | `16` | Number of embedding tokens (each `speaker_dim` wide). |
| `speaker_inversion_init_std` | `--speaker-inversion-init-std` | `0.02` | Standard deviation of the random initialization. |
| `speaker_inversion_init_embedding` | `--speaker-inversion-init-embedding` | `null` | A `.speaker.safetensors` file to continue from, with the same number of tokens. |

### Logging, validation and checkpoints

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `log_every` | `--log-every` | `100` | Log the losses every N optimizer steps. |
| `progress` | `--progress` / `--no-progress` | `true` | Show a progress bar. |
| `progress_all_ranks` | `--progress-all` / `--no-progress-all` | `false` | Show a progress bar on every DDP rank instead of rank 0 only. |
| `save_every` | `--save-every` | `1000` | Save a periodic checkpoint every N steps (`0`: only the final one). |
| `checkpoint_best_n` | `--checkpoint-best-n` | `0` | `0` keeps every periodic checkpoint. `N > 0` with validation keeps the latest periodic checkpoint plus the N with the lowest validation loss; without validation it keeps the latest N + 1. |
| `valid_ratio` | `--valid-ratio` | `0.0` | Share of the manifest rows held out for validation (at least one row). `0` disables validation. |
| `valid_every` | `--valid-every` | `0` | Run validation every N steps. Must be positive when `valid_ratio` is. |
| `wandb_enabled` | `--wandb` / `--no-wandb` | `false` | Log to Weights & Biases. |
| `wandb_project` | `--wandb-project` | `Irodori-TTS` | W&B project. |
| `wandb_entity` | `--wandb-entity` | `null` | W&B entity (user or team). |
| `wandb_run_name` | `--wandb-run-name` | `null` | W&B run name. |
| `wandb_mode` | `--wandb-mode` | `online` | `online`, `offline` or `disabled`. |

### Distributed training

| Key | Option | Default | Description |
| --- | --- | --- | --- |
| `ddp_find_unused_parameters` | `--ddp-find-unused-parameters` / `--no-ddp-find-unused-parameters` | `true` | `find_unused_parameters` of DDP. Leave it on unless every trainable parameter receives a gradient in every step on every rank; turning it off then saves one graph traversal per step. |

## Inference: `RuntimeKey`, `SamplingRequest` and `infer.py` options

Inference is driven by two dataclasses, both importable from
`irodori_tts.inference_runtime`. `RuntimeKey` says what to load (checkpoint, codec, devices,
precision); `SamplingRequest` describes one utterance. Every `infer.py` option is named
after the field it sets (`--cfg-scale-text` sets `SamplingRequest.cfg_scale_text`), so the
tables below serve the command line and the Python API alike. *Option* is `-` for a field
without an option.

```python
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    save_wav,
)

runtime = InferenceRuntime.from_key(
    RuntimeKey(checkpoint="path/to/model.safetensors", model_device="cuda")
)
result = runtime.synthesize(SamplingRequest(text="こんにちは。", style_caption="明るく元気に"))
save_wav("output.wav", result.audio, result.sample_rate)
```

A request takes its speaker from at most one source: reference audio (`ref_wav`,
`ref_wavs`, `ref_latent` or `ref_latents`), a Speaker Inversion embedding (`ref_embed`), or
a Voice caption. With none of them the voice is not constrained.

The fields in the guidance table, together with `t_schedule_mode`, `sway_coeff`,
`truncation_factor`, `rescale_k` and `rescale_sigma`, apply to RF checkpoints only. A
MeanFlow checkpoint has its guidance distilled into the weights; it ignores those fields and
reports that in the result's `messages`.

### Options of `infer.py` itself

| Option | Default | Description |
| --- | --- | --- |
| `--checkpoint` | - | A local checkpoint (`.safetensors` or `.pt`). Exactly one of `--checkpoint` and `--hf-checkpoint` is required. |
| `--hf-checkpoint` | - | A Hugging Face repository (`owner/repo`) or `owner/repo/subfolder` that holds `model.safetensors`; the file and its `tokenizer/` are downloaded. |
| `--output-wav` | `output.wav` | Output file. With several candidates the files are named `<stem>_001.wav`, `<stem>_002.wav`, ... |
| `--show-timings` / `--no-show-timings` | `True` | Print the time of every stage after the model has loaded. |
| `--predict-seconds` | off | Print the length in seconds that would be generated for the inputs (`Predicted: 12.34 s`) and exit without generating audio. |

### `RuntimeKey`: what is loaded

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `checkpoint` | - | (required) | Local path of the checkpoint (`.safetensors` or `.pt`). `infer.py` fills it from `--checkpoint` or from the download of `--hf-checkpoint`. |
| `model_device` | `--model-device` | (required) | Device of the model: `cuda`, `cuda:1`, `mps`, `xpu`, `cpu`. `infer.py` defaults to the best available device. |
| `codec_repo` | `--codec-repo` | `Aratako/Semantic-DACVAE-Japanese-32dim` | The DACVAE codec: a Hugging Face repository with `weights.pth` (downloaded on first use), or a local path. `Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder` has the same encoder with a smaller decoder that writes 24 kHz audio; see [Fast decoder](inference.md#fast-decoder). |
| `model_precision` | `--model-precision` | `fp32` | `fp32`, `bf16` (CUDA and XPU) or `fp16` (CUDA). For [packed models](packed_weights.md), match the file precision, including [`mxfp8`](packed_weights.md#mxfp8). For TorchAO this sets the floating-point layers. |
| `low_vram` | `--low-vram` / `--no-low-vram` | `False` | Stage the model and codec from system RAM for their CUDA phases. Requires a CUDA model or codec. Transfers trade synthesis time for lower GPU residency. |
| `pin_memory` | `--pin-memory` / `--no-pin-memory` | `True` | Use page-locked system RAM for faster CUDA transfers of ordinary (non-quantized) weights in low-VRAM mode. Disable to reduce host memory use. Has no effect without `--low-vram`. |
| `codec_device` | `--codec-device` | `cpu` | Device of the codec. The dataclass default is `cpu`; `infer.py` defaults to the best available device. |
| `codec_precision` | `--codec-precision` | `fp32` | `fp32`, `bf16` or `fp16`, with the same device requirements as the model. The full codec also supports [`mxfp8`](packed_weights.md#mxfp8). A packed codec requires CUDA, Triton and matching precision. The fast LFM decoder always runs in `fp32`. |
| `attention_precision` | `--attention-precision` | `auto` | Attention precision for [MXFP8 models](inference.md#mxfp8-inference). Leave at `auto` to choose for your GPU, or specify `fp16`, `int8` or `mxfp8` to compare runs. |
| `model_fp16_accum` | `--model-fp16-accum` / `--no-model-fp16-accum` | `True` | Allow [FP16 accumulation](inference.md#fp16-accumulation) in fused FP16 DiT attention and projections. |
| `decoder_fp16_accum` | `--decoder-fp16-accum` / `--no-decoder-fp16-accum` | `False` | Only applies to the FP16 full DACVAE decoder. Allow FP16 accumulation in selected synthesis kernels. Keeping this disabled reduces high-frequency rounding noise. |
| `model_deterministic` | `--model-deterministic` / `--no-model-deterministic` | `True` | Keep enabled for repeatable FP16 and BF16 inference. Disabling it may improve speed but can change the output between runs with the same seed. |
| `codec_deterministic_encode` | `--codec-deterministic-encode` / `--no-codec-deterministic-encode` | `True` | Encode reference audio and the existing audio of a continuation with the deterministic path of the codec. |
| `codec_deterministic_decode` | `--codec-deterministic-decode` / `--no-codec-deterministic-decode` | `True` | Decode with the deterministic path of the codec. |
| `split_rare_tokens` | `--split-rare-tokens` / `--no-split-rare-tokens` | `False` | Split or replace the [listed words that v5 misreads](inference.md#words-that-v5-misreads) as one token. Captions and tags are not affected. No effect for a checkpoint with another tokenizer than `sbintuitions/modernbert-ja-310m`. |

### `SamplingRequest`: text, captions and adapter

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `text` | `--text` | (required) | Required. The text to speak, with optional tags. For a continuation it is only the new part. |
| `voice_caption` | `--voice-caption` | `None` | Voice caption: a description of the speaker. It is a speaker source and cannot be combined with reference audio or a Speaker Inversion embedding. An exported MeanFlow checkpoint (`.safetensors`) does not accept it; a MeanFlow training checkpoint (`.pt`) accepts it only if it was distilled with `voice_condition_dropout` below 1. |
| `style_caption` | `--style-caption` | `None` | Style caption: a description of the delivery. It can be combined with any speaker source. |
| `max_text_len` | `--max-text-len` | `None` | Text tokens per pass, including the original transcript for a continuation. Defaults to the checkpoint limit. Longer input must be split. |
| `max_voice_len` | `--max-voice-len` | `None` | Token limit of the Voice caption; `None` uses the checkpoint's. |
| `max_style_len` | `--max-style-len` | `None` | Token limit of the Style caption; `None` uses the checkpoint's. |
| `lora_adapter` | `--lora-adapter` | `None` | A LoRA adapter directory to apply at run time, without merging. `None` (or `none`, `off`, `base`, ...) runs the base model. |

### `SamplingRequest`: speaker reference

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `ref_wav` | `--ref-wav` | `None` | Reference audio file for voice cloning. |
| `ref_wavs` | `--ref-wavs` | `None` | Several reference audio files; each is encoded on its own and the latents are concatenated in the given order. |
| `ref_latent` | `--ref-latent` | `None` | A precomputed reference latent (`.pt`). |
| `ref_latents` | `--ref-latents` | `None` | Several precomputed reference latents, concatenated in the given order. |
| `ref_embed` | `--ref-embed` | `None` | A Speaker Inversion embedding (`.speaker.safetensors`), used in place of reference audio. |
| `max_ref_seconds` | `--max-ref-seconds` | `None` | Cap of the (concatenated) reference. `None` uses the cap the checkpoint was trained with (30 s if it stores none); a value `<= 0` disables the cap. |
| `ref_normalize_db` | `--ref-normalize-db` | `-16.0` | Loudness target applied to reference waveforms before encoding. `none` on the command line (`None` in Python) leaves the level alone. |
| `ref_ensure_max` | `--ref-ensure-max` / `--no-ref-ensure-max` | `True` | Without loudness normalization: scale a reference down when its peak exceeds 1.0. |

### `SamplingRequest`: continuation

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `original_text` | `--original-text` | `None` | Continuation: the transcript of the existing audio. The model is conditioned on `original_text + text`, joined without a separator. |
| `continuation_wav` | `--continuation-wav` | `None` | Continuation: the existing audio. Requires `original_text`. |
| `continuation_latent` | `--continuation-latent` | `None` | Continuation: the existing audio as a precomputed latent (`.pt`), instead of `continuation_wav`. |

### `SamplingRequest`: length

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `seconds` | `--seconds` | `None` | Length of the generated audio. `None` lets the Duration Predictor decide; a checkpoint without one requires it. |
| `duration_scale` | `--duration-scale` | `1.0` | Multiplier of the predicted length (above 1 is slower speech). Not applied to a manual `seconds`. |
| `min_seconds` | - | `0.5` | Lower bound of the generated length. It has no command-line option. |
| `max_seconds` | `--max-seconds` | `None` | An explicit bound keeps generation within one pass (up to 60 s for v5). A continuation reserves room for history (59 s by default). |
| `split_long_text` | `--split-long-text` / `--no-split-long-text` | `True` | [Split overlong transcripts](inference.md#long-text) and return one waveform per candidate. Applies to automatic length without an explicit cap or continuation. |

### `SamplingRequest`: sampling

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `num_steps` | `--num-steps` | `None` | RF defaults to 40 steps. MeanFlow defaults to 4. |
| `seed` | `--seed` | `None` | Seed of the initial noise; `None` draws a random one (reported as `used_seed`). Candidate `i` uses `seed + 100000 * i`. |
| `num_candidates` | `--num-candidates` | `1` | Number of complete recordings to generate. |
| `context_kv_cache` | `--context-kv-cache` / `--no-context-kv-cache` | `True` | Project the condition keys and values once and reuse them at every step. |
| `rf_cuda_graph` | `--rf-cuda-graph` / `--no-rf-cuda-graph` | `True` | Reuse [CUDA graphs](inference.md#cuda-graphs) for RF inference on supported NVIDIA GPUs. |
| `mf_cuda_graph` | `--mf-cuda-graph` / `--no-mf-cuda-graph` | `True` | Reuse [CUDA graphs](inference.md#cuda-graphs) for MeanFlow inference on supported NVIDIA GPUs. |
| `t_schedule_mode` | `--t-schedule-mode` | `linear` | RF uses uniform steps by default. `sway` changes their spacing. `nonuniform` uses exactly 24 steps. |
| `sway_coeff` | `--sway-coeff` | `-1.0` | Sway Sampling coefficient; negative values spend more steps near the noise end. |
| `truncation_factor` | `--truncation-factor` | `None` | Multiply the initial noise by this factor. `None` leaves it unscaled. |
| `rescale_k` | `--rescale-k` | `None` | Temporal score rescaling, parameter k. Set together with `rescale_sigma`. |
| `rescale_sigma` | `--rescale-sigma` | `None` | Temporal score rescaling, parameter sigma. |

### `SamplingRequest`: classifier-free guidance (RF checkpoints)

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `cfg_guidance_mode` | `--cfg-guidance-mode` | `independent` | `independent`: every guided condition is evaluated at every step, in one batched forward. `alternating`: one guided condition per step, in turn (two forward passes per step; three on a text turn that also evaluates the tag branch). |
| `cfg_scale_text` | `--cfg-scale-text` | `3.0` | Guidance scale of the text. `0` disables the guidance of a condition. |
| `cfg_scale_speaker` | `--cfg-scale-speaker` | `5.0` | Guidance scale of the reference audio or Speaker Inversion embedding. |
| `cfg_scale_voice` | `--cfg-scale-voice` | `3.0` | Guidance scale of the Voice caption. |
| `cfg_scale_style` | `--cfg-scale-style` | `5.0` | Guidance scale of the Style caption. |
| `cfg_scale_tag` | `--cfg-scale-tag` | `5.0` | Guidance scale of the tags in the text. |
| `cfg_min_t` | `--cfg-min-t` | `0.5` | Text and speaker are guided for flow times in `[cfg_min_t, cfg_max_t]` (t = 1 is noise). |
| `cfg_max_t` | `--cfg-max-t` | `1.0` | Upper end of every guidance interval. |
| `cfg_min_t_voice` | `--cfg-min-t-voice` | `0.7` | Lower end of the Voice caption guidance interval. |
| `cfg_min_t_style` | `--cfg-min-t-style` | `0.7` | Lower end of the Style caption guidance interval. |
| `cfg_min_t_tag` | `--cfg-min-t-tag` | `0.7` | Lower end of the tag guidance interval (never below `cfg_min_t`). |
| `speaker_kv_scale` | `--speaker-kv-scale` | `None` | Multiply the speaker keys and values in the attention by this factor to strengthen the speaker identity. `None` disables it. |
| `speaker_kv_min_t` | `--speaker-kv-min-t` | `None` | The scaling applies while `t >= speaker_kv_min_t`. `None` is 0.9 (which `infer.py` passes whenever `--speaker-kv-scale` is set). |
| `speaker_kv_max_layers` | `--speaker-kv-max-layers` | `None` | Scale only the first N diffusion blocks; `None` scales all. |
| `speaker_uncond_mode` | `--speaker-uncond-mode` | `mask` | The speaker-dropped guidance branch: `mask` removes the speaker, `noise` replaces it with Gaussian noise of the same standard deviation. `noise` requests cannot share a batch. |

### `SamplingRequest`: decoding

| Field | Option | Default | Description |
| --- | --- | --- | --- |
| `decode_mode` | `--decode-mode` | `sequential` | `sequential` decodes one candidate at a time, `batch` all at once (faster, more memory). |
| `trim_tail` | `--trim-tail` / `--no-trim-tail` | `True` | Cut each candidate where its latent goes flat, which the model produces after the end of the speech. |
| `tail_window_size` | `--tail-window-size` | `20` | Frames of the window that must be flat. |
| `tail_std_threshold` | `--tail-std-threshold` | `0.05` | The window is flat when its standard deviation is below this value ... |
| `tail_mean_threshold` | `--tail-mean-threshold` | `0.1` | ... and its mean is within this distance of zero. |

### `SamplingResult`

`InferenceRuntime.synthesize` returns one `SamplingResult`; `synthesize_batch` returns one
per request.

| Field | Meaning |
| --- | --- |
| `audio` | The first candidate: a tensor of shape `(1, samples)`. |
| `audios` | All candidates, one `(1, samples)` tensor each. |
| `sample_rate` | Sample rate of the audio in Hz: that of the codec's decoder (48000, or 24000 with the fast decoder). |
| `used_seed` | The seed that was used, also when it was drawn at random. |
| `messages` | `info:` and `warning:` notes for the user, such as a clamped length or an ignored option. |
| `stage_timings` | `(stage name, seconds)` pairs in execution order. |
| `total_to_decode` | Seconds from the end of request validation to the finished audio. |

### Batching several requests

`synthesize_batch` batches the requests that fit one pass and schedules longer readings
in separate groups of chunks. Results preserve request order. Requests can share a
batch when `batch_compatibility_key(request)` returns equal keys: they must agree on the
adapter, the step count, all guidance and sampler settings, the kind of speaker source and
on whether a Voice caption and a Style caption are present. Text, captions, reference,
length, seed and number of candidates may differ. A key of `None` (a request with
`speaker_uncond_mode="noise"`) means the request must run alone.

### Public names of `irodori_tts.inference_runtime`

`InferenceRuntime` (`from_key`, `synthesize`, `synthesize_batch`, `set_split_rare_tokens`,
`unload`), `RuntimeKey`, `SamplingRequest`, `SamplingResult`, `batch_compatibility_key`,
`get_cached_runtime`, `clear_cached_runtime`, `default_runtime_device`,
`list_available_runtime_devices`, `list_available_runtime_precisions`,
`download_hf_checkpoint` and `save_wav`.
`get_cached_runtime(key)` keeps one runtime per process and replaces it when the key
changes; a change of `split_rare_tokens` alone switches the loaded runtime instead.

## `gradio_app.py`

| Option | Default | Description |
| --- | --- | --- |
| `--checkpoint` | `Aratako/Irodori-TTS-v5-Small` | Checkpoint the page starts with: a local path or a Hugging Face repository id. |
| `--codec-repo` | `Aratako/Semantic-DACVAE-Japanese-32dim` | Initial codec repository or local weights file. |
| `--model-precision` | `fp32` | Initial model precision for the default device. |
| `--model-deterministic` / `--no-model-deterministic` | `True` | Initial value of **Deterministic model inference**. |
| `--codec-precision` | `fp32` | Initial codec precision for the default device. |
| `--output-dir` | `gradio_outputs` | Directory the generated WAV files are saved to. |
| `--server-name` | `127.0.0.1` | Address to bind. Use `0.0.0.0` to accept connections from other machines. |
| `--server-port` | `7860` | Port. |
| `--share` | `False` | Create a public Gradio share link. |
| `--debug` | `False` | Run Gradio in debug mode. |

The page exposes the `RuntimeKey` and `SamplingRequest` fields above as controls, with the
same defaults.

## `prepare_manifest.py`

### Source dataset

| Option | Default | Description |
| --- | --- | --- |
| `--dataset` | (required) | Required. Name of a Hugging Face dataset, or a loader name such as `json` or `parquet` together with `--data-files`. |
| `--config` | - | Dataset config (subset). |
| `--split` | `train` | Dataset split. |
| `--data-files` | - | `data_files` of `datasets.load_dataset`: paths or globs, or split-qualified entries such as `train=data/train.jsonl`. |
| `--streaming` | `False` | Load the dataset in streaming mode. |
| `--trust-remote-code` / `--no-trust-remote-code` | `False` | Pass `trust_remote_code` to `datasets.load_dataset`. |
| `--cache-dir` | - | Cache directory of `datasets`. |

### Columns and text

| Option | Default | Description |
| --- | --- | --- |
| `--audio-column` | (required) | Required. Column with the audio. |
| `--text-column` | (required) | Required. Column with the transcript. |
| `--text-normalize` / `--no-text-normalize` | `True` | Apply the text normalization of `irodori_tts/text_normalization.py`, keeping tags verbatim. Inference applies the same normalization. |
| `--voice-caption-column` | `None` | Column with a list of Voice captions (non-empty strings) per row; a row may hold null or an empty list. Without the option the manifest has no Voice captions. A malformed value stops the script with an error. |
| `--style-caption-column` | `None` | Column with a list of Style captions (non-empty strings) per row; a row may hold null or an empty list. Without the option the manifest has no Style captions. A malformed value stops the script with an error. |
| `--speaker-column` | - | Column(s) that identify the speaker; may be repeated or comma-separated. Rows then get a `speaker_id`, which training needs to pick reference audio. |
| `--speaker-id-prefix` | - | Namespace put in front of the speaker value. Defaults to the dataset name (and config). |

### Output and codec

| Option | Default | Description |
| --- | --- | --- |
| `--output-manifest` | (required) | Required. Path of the JSONL manifest to write. An existing file is overwritten. |
| `--latent-dir` | (required) | Required. Directory for the latent `.pt` files. Files are named by row number, so use one directory per dataset. |
| `--codec-repo` | `Aratako/Semantic-DACVAE-Japanese-32dim` | The DACVAE codec: a Hugging Face repository with `weights.pth` (downloaded on first use), or a local path. A fast-decoder codec has the same encoder and gives the same latents. |
| `--codec-deterministic-encode` / `--no-codec-deterministic-encode` | `True` | Use the deterministic encode path of the codec. |
| `--codec-deterministic-decode` / `--no-codec-deterministic-decode` | `True` | Use the deterministic decode path of the codec. |
| `--normalize-db` | `-16.0` | Loudness target applied before encoding; `none` disables it. |

### Filtering

| Option | Default | Description |
| --- | --- | --- |
| `--target-sample-rate` | - | Decode the audio column at this sample rate. |
| `--min-sample-rate` | `0` | Skip rows whose audio has a lower sample rate (`0`: keep all). |
| `--max-seconds` | - | Skip rows longer than this. Audio is never truncated. Use the clip length of the training config (60 for the provided recipe). |
| `--max-samples` | - | Stop after this many written rows (per process with `--num-gpus`). |
| `--skip-samples` | `0` | Skip the first N source rows. |

### Execution

| Option | Default | Description |
| --- | --- | --- |
| `--device` | `cuda` | Device of the codec. |
| `--num-gpus` | - | Run one process per GPU; each writes its own manifest shard. |
| `--shard-strategy` | `auto` | How rows are divided between processes. Choices: `auto`, `stride`, `contiguous`, `dataset`. |
| `--merge-output` | `False` | Merge the shards into `--output-manifest` after a `--num-gpus` run. |
| `--keep-shards` | `False` | Keep the shard files after merging. |
| `--prefetch` | `0` | Size of the queue of rows prepared on the CPU ahead of encoding (`0`: none). |
| `--prefetch-workers` | `1` | Threads that prepare rows. |
| `--flush-every` | `0` | Flush the manifest every N rows (`0`: only at the end). |
| `--progress` / `--no-progress` | `True` | Show a progress bar. |
| `--progress-all` | `False` | Show a progress bar for every process. |
| `--log-every` | `200` | Log the counters every N rows. |
| `--seed` | `0` | Random seed. |

## `convert_checkpoint_to_safetensors.py`

| Option | Default | Description |
| --- | --- | --- |
| `input_checkpoint` (positional) | (required) | A training checkpoint (`.pt`) or a LoRA adapter directory. |
| `--base-checkpoint` | - | For an adapter: the base checkpoint to merge into. Defaults to the path recorded in the adapter. |
| `--output` | - | Output path. Defaults to the input path with the `.safetensors` suffix. The tokenizer is written to `tokenizer/` in the same directory. |
| `--force` | `False` | Overwrite an existing output file. The `tokenizer/` directory beside it is rewritten with or without this option. |

## `quantize_checkpoint.py`

| Option | Default | Description |
| --- | --- | --- |
| `input_checkpoint` (positional) | Required for models | An unquantized model `.safetensors` file. Omit for a codec-only MXFP8 export. |
| `--output` | - | Path for a single file. Defaults to `<input stem>.<quantization>.safetensors`. |
| `--output-dir` | - | Write `model.safetensors` or `codec.safetensors` under `<dir>/<quantization>/`. Required for a pair. Use in place of `--output`. |
| `--quantization` | `int8-weight-only` | Select a scheme from the table below. |
| `--profile` | `core` | TorchAO only. `core` quantizes the attention and MLP weights of the text and caption backbones (ModernBERT-style and T5Gemma 2 layer layouts), the two latent encoders and the diffusion blocks. `all-linear` quantizes every Linear layer. |
| `--int4-group-size` | `128` | Group size of `int4-weight-only`. Choices: `32`, `64`, `128`, `256`. |
| `--device` | `auto` | Conversion device (`auto`, `cpu`, `cuda` or `xpu`). MXFP8 requires an SM12x CUDA GPU. |
| `--force` | `False` | Overwrite an existing output file. |

| `--quantization` | Weights | Activations |
| --- | --- | --- |
| `int8-weight-only` | 8-bit integer | floating point |
| `int8-dynamic` | 8-bit integer | 8-bit integer, quantized dynamically |
| `int4-weight-only` | 4-bit integer, in groups of `--int4-group-size` | floating point |
| `float8-weight-only` | 8-bit float | floating point |
| `float8-dynamic` | 8-bit float | 8-bit float, quantized dynamically |
| `mxfp8` | E4M3 with E8M0 block scales | E4M3 with dynamic E8M0 block scales |

TorchAO stores layers outside the selected profile in bfloat16. MXFP8 keeps
precision-sensitive layers in FP16 and requires matching calibration files.
See the [MXFP8 export guide](../irodori_tts/quantization/mx/README.md) for the
calibration steps and the final conditioning and synthesis fit.

| MXFP8 option | Description |
| --- | --- |
| `--codec-repo` | Local `weights.pth` for the full DACVAE codec. Include the positional model path to export both. |
| `--scales` | Override the model smoothing scales file. |
| `--mxfp8-backbones` | Override the text and caption backbone calibration file. |
| `--no-text-fit` | Use projection calibration alone for the initial text backbone export. |
| `--mxfp8-text-checkpoint` | Reuse a reconstructed text backbone from a compatible MXFP8 model. Mutually exclusive with `--no-text-fit`. |
| `--w8a8-codec` | Override the residual convolution calibration file for the codec. |

## `python -m irodori_tts.kernels.tuning`

See the [tuning guide](tuning.md#adding-a-gpu-profile) for the workloads and validation steps.

| Option | Default | Description |
| --- | --- | --- |
| `--export` | (required) | New JSON file for the current GPU. Parent directories are created automatically. |
| `--device` | `cuda` | CUDA device to measure or export, for example `cuda:1`. |
| `--tune` | - | Run the `quick` FP16 sweep or the `full` sweep across supported modes. Both export range rules. Omit to export existing SQLite measurements. |
| `--batch-size` | `1` | One or more positive model batch sizes before guidance expansion, e.g. `--batch-size 1 4 8`. Requires `--tune`. |
| `--generalize` | `False` | Extend cached measurements to nearby shapes when exporting without a sweep. |

## Environment variables

| Variable | Effect |
| --- | --- |
| `IRODORI_AUTOTUNE` | [Kernel selection](inference.md#tuning) during inference. Use `auto` (default), `on` or `off`. |
| `IRODORI_TUNING_CACHE` | SQLite measurement database. Defaults to `~/.cache/irodori/tuning.sqlite3`. |
| `IRODORI_TUNING_DIR` | Directory of GPU profiles to use in place of the bundled directory. |
| `IRODORI_ATTENTION_BACKEND=sdpa` | Disable FlashAttention 3 before runtime creation. Sampling graphs without fused attention can still use [PyTorch FlashAttention 2](inference.md#pytorch-flashattention-2). Use the model's graph switch to disable replay. |
| `IRODORI_SDPA_CUDNN=0` | Remove cuDNN from the attention backends tried for masked attention in the latent encoders. |
