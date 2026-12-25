# CUDA kernel selection

The [kernel package](../irodori_tts/kernels) contains the backends used by
the inference graphs. Import these modules through `irodori_tts.kernels`.
The graph code selects the attention layout before recording a request.
Kernel tuning chooses among compatible implementations for that layout.

| Module | Operations |
| --- | --- |
| `triton` | Shared RMS normalization, gated products, rotary embeddings, K/V packing, FP16 and BF16 attention, GEMM, fused SwiGLU, guidance, duration prediction and DACVAE synthesis |
| `cutedsl` | FP16 projection GEMMs, Q/K normalization with RoPE and K/V writes, Snake activation, DACVAE residual blocks, fused SwiGLU and gated attention |
| `fa2` | PyTorch variable-length attention |
| `fa3` | FlashAttention-3 capability probe, prefix attention, packed sequences and paged K/V |
| `fa4` | FlashAttention-4 variable-length and paged attention on Blackwell |
| `tuning` | GPU profiles, candidate timing and the local results database |

`f16_dispatcher.py` selects eligible kernels for the current dtype, shape and memory
layout. `blas.py` provides the cuBLAS HGEMM projection path.
Installations without CuTe DSL can run both FP16 and BF16 graphs with Triton.

### GPU eligibility

The dispatcher builds an eligible candidate list before consulting a profile,
the timing cache or the autotuner. A rule that specifies an unavailable kernel
is skipped. On SM80 and newer, the projection paths can use Triton without
tensor descriptors, or run a separate GEMM and activation or normalization.

The SM12x projection schedules live under [cutedsl/sm12x](../irodori_tts/kernels/cutedsl/sm12x)
and [triton/sm12x](../irodori_tts/kernels/triton/sm12x). Only devices with
compute capability 12.x use the CuTe dense and QKVG projections and the
CuTe and Triton TMA variants. This is a tuning policy. Hopper and datacenter
Blackwell support TMA and use the FlashAttention path for the model.

The `triton/sm12x` and `cutedsl/sm12x` modules handle packed MXFP8 and W4A8
inference on SM12x. The dense and block-scaled sweeps can run independently.
Both use synthetic inputs and require no checkpoints.

## Adding a GPU profile

Run **one** of these Bash commands from the repository root on an idle target GPU.
Both exercise the v5 Small dispatcher with synthetic tensors, so no checkpoint
or reference audio is needed. Choose a new output filename for each run.

For a quick profile using the default FP16 accumulation settings, run

```bash
python -m irodori_tts.kernels.tuning --tune quick --export ../tuning/quick/my-gpu.json
```

For full dense coverage, run

```bash
python -m irodori_tts.kernels.tuning --tune full --export ../tuning/full/my-gpu.json
```

| Workload | Quick | Full |
| --- | --- | --- |
| Model | FP16 with FP16 accumulation | Both FP16 accumulation settings, plus BF16 where supported |
| Projection GEMMs | 32-row intervals from 96 to 384, then 64-row intervals to 768 and 128-row intervals to 1536, plus 1504 and 3008 | Every distinct row count from 1–4 branches and 32-frame buckets through 1504, plus 375 rows |
| Fused QKVG and SwiGLU | 128, 192, 256, 384, 512, 576, 768, 1152, 1504 and 3008 rows | Representative short, medium and long projections for 1–4 branches |
| DiT attention | 128, 256 and 768 frames, 1 and 3 branches | 128, 256, 384, 768 and 1504 frames, 1–4 branches |
| Latent encoder and duration predictor | 128 tokens each | Multiple lengths through 1504 encoder tokens and 1024 duration tokens |
| DACVAE | 5 seconds, default decoder accumulation | 5, 10, 15, 30 and 60 seconds, both FP16 settings and supported BF16 |

The sweeps exercise shared context K/V with two key lengths to test both
32- and 64-token alignment. Hopper and datacenter Blackwell use the FlashAttention
path, so the sweeps skip the fused model kernels there and tune the codec.

When an atomic split-K kernel wins a projection, both sweeps also measure
that shape with atomics disabled. The profile uses the fastest eligible plan
by default and retains the atomic winner for `--no-model-deterministic`.

Both commands bypass installed profiles, reuse compatible SQLite measurements
and time missing candidates. An interrupted sweep can reuse completed measurements
on the next run. Only the selected workload is exported. Set
`IRODORI_TUNING_CACHE` to a new SQLite path before starting for independent
measurements. The output depends on the GPU, available libraries and timings.

### MXFP8 and W4A8 on SM12x

Install the CUDA 13 and CuTe DSL dependencies for W4A8. For a quick sweep of
both packed formats, including both Q/K precisions, run

```bash
python -m irodori_tts.kernels.tuning --tune mx-quick --export ../tuning/mx-quick/my-gpu.json
```

The quick sweep samples 15 projection lengths through 4512 rows, attention
with one and three branches at 128, 256, 384, 768 and 1504 frames, and the four
decoder stages at 1, 5, 15 and 60 seconds. For the full grid of projection rows,
attention with one to four branches and several context lengths, and additional
conditioning and decoder shapes, run

```bash
python -m irodori_tts.kernels.tuning --tune mx-full --export ../tuning/mx-full/my-gpu.json
```

The MX export includes the FP16 GEMMs that project the decoder's window
means. They share the `gemm` rule list with the model's dense projections
and use different weight shapes. To ship both sets of measurements, run
both full sweeps on the same device and stack, then combine the files in
a fresh directory.

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("../tuning")
dense, mx = (json.loads((root / d / "my-gpu.json").read_text()) for d in ("full", "mx-full"))
for field in ("device", "environment", "schema"):
    assert dense[field] == mx[field], field
for op, rules in mx["rules"].items():
    assert op == "gemm" or op not in dense["rules"]
    dense["rules"].setdefault(op, []).extend(rules)
target = root / "combined" / "my-gpu.json"
target.parent.mkdir(exist_ok=True)
with target.open("x") as f:
    json.dump(dense, f, indent=2)
    f.write("\\n")
PY
```

The projection trial streams the codes and their 128×4 E8M0 scale tiles
together for short inputs. The `mx_mlp` trial compares the complete gate/up
operation, including the calibrated rotation or smoothing and the down
projection's input packing. Split-K writes independent partials and adds
them in a fixed order. MXFP8 `torch` uses PyTorch's scaled matrix multiply.
The dispatcher checks each candidate against the actual shape.

For CuTe block-scaled GEMMs, a single parameter selects a preset by tile
width. The full list is `[M, N, warp_rows, warp_cols, stages, unroll,
n_first, split_k]`. The 32×64 projection tile covers a quarter of a
128-row scale tile and is eligible for up to 128 input rows. When tuning
the W4A8 decoder, compare the two-stage 64×64 tile with the four-stage
tile on the 192-channel pointwise layer. The two-stage kernel schedules
two persistent blocks per SM to overlap loads and computation.

The Triton `mx_decoder` parameters are `[M, N, K]` with an optional fourth
value for the warp count, which defaults to four. The seven-tap sweep
tests two warps at 192 channels and wider 128-column tiles at 384 and
768 channels. Check short and long sequences separately because a wider
tile reduces the number of blocks available to fill the GPU.

To check a packed profile with real inputs, use `profile_inference.py`
with `--packed-dir` and set both `--model-precision` and `--codec-precision`
to the format being tested. Check both `--attention-precision int8` and
`--attention-precision mxfp8`. Include a case with a reference, multiple
candidates, and a duration between the sweep points.

### Using a profile

Set `IRODORI_TUNING_DIR` to the **directory** containing the JSON before
starting a new inference process. For example, in Bash use

```bash
export IRODORI_TUNING_DIR=../tuning/full
export IRODORI_AUTOTUNE=auto
```

Use `../tuning/quick` for the quick profile. Keep one profile per GPU in
each directory. A local rule has priority over a bundled rule. If no compatible
rule matches, `auto` looks for cached timings and measures missing shapes.
`off` skips these measurements and uses the first eligible candidate on a miss.
`on` ignores both profile directories.

### How ranges are generated

Both sweeps extend the nearest measured winner to neighboring lengths.
Boundaries split the gap at the midpoint, with ties going to the shorter
sample. Adjacent intervals with the same winner merge. The first and last
intervals extend to the ends of the axis. For example, if two adjacent samples at
128 and 384 rows differ, the first covers 160 and 256 rows and the second
starts at 257. This estimates performance between measurements.

Rules keep the dtype, accumulation mode, weight dimensions and operation
layout separate. Attention prefers measured batch sizes and has a pooled
choice for other batches. When measurements at one length disagree across
contexts or batches, exact exceptions take priority. The runtime still checks
tile eligibility, determinism and alignment.
Ordered fallbacks cover unavailable optional kernels. An unmeasured precision
or operation can still need tuning.

### Exporting a custom workload

To tune the real requests you serve, set `IRODORI_AUTOTUNE=on`, choose a
database and exercise your lengths, guidance settings and references. A
fixed-duration workload skips the duration predictor. Include automatic
duration and reference requests if you need those kernels.

```bash
(
  set -e
  export IRODORI_AUTOTUNE=on
  export IRODORI_TUNING_CACHE=../tuning/run.sqlite3
  python profile_inference.py --packed-dir ../opt_weights --runs 5 --seconds 5 10 15 30 60
  python -m irodori_tts.kernels.tuning --generalize --export ../tuning/custom/my-gpu.json
)
```

The default sweep measures 5, 10, 15, 30 and 60 seconds of audio at 40 RF steps.
Each length gets three warmup requests before timing. The report includes median
time through decode, per-stage timings and peak allocated GPU memory.
Use `--seconds` to select a subset or a single duration for `--capture`.
To tune BF16, add `--model-precision bf16 --codec-precision bf16`. With
`--packed-dir`, each half-precision component loads from its own precision
subdirectory. To include both precisions in one profile, run both sweeps
with the same database before exporting. To cover the other
[decoder accumulation setting](inference.md#fp16-accumulation), repeat the
FP16 benchmark with `--decoder-fp16-accum` before exporting.
To profile the original weights, omit `--packed-dir` and set `--checkpoint` and
`--codec-repo` to the local model and codec paths.

Omit `--generalize` for an exact export of the cached shapes. The exporter selects the
current device and software stack. Pass `--device cuda:1` to select a device.
Each trial warms the kernel and measures five groups of three launches with
CUDA events. The median time selects the winner. Each rule contains
named dimensions and a launch configuration. The exporter refuses
to overwrite a file.

## Improving on the full sweep

Start with `--tune full`. It picks the fastest measured candidate for each
sampled shape. It cannot tell how often a shape runs, how much it contributes
to request latency, or where an interpolated winner changes between samples.

Define the target before editing rules. Record the GPU, driver, code revision,
exported `environment`, checkpoint paths and optional backends. Choose a mix of
durations, precisions, guidance settings, batch sizes and reference use that
reflects real requests. If the mix is unknown, report the five benchmark
durations separately for each model mode. Keep first-request latency separate
from warmed latency. Reserve some real prompts and lengths for validation.

### Find expensive shapes

Keep the full export unchanged. Run the following blocks in the same Bash
session. They use the default model and codec paths in `profile_inference.py`.
Adjust those paths consistently if your checkpoints live elsewhere.

```bash
base=../tuning/full
work=$(mktemp -d ../tuning/review.XXXXXX)
mkdir "$work/candidate"
cp "$base/my-gpu.json" "$work/candidate/"
IRODORI_TUNING_DIR="$base" IRODORI_AUTOTUNE=off \
  python profile_inference.py --runs 5 | tee "$work/baseline.log"
```

Use the stage medians to pick a representative slow request. Check the
`Fused` line before investigating DiT kernels. With Nsight Systems on
`PATH`, capture one warmed request and rank kernels by total GPU time.

```bash
IRODORI_TUNING_DIR="$base" IRODORI_AUTOTUNE=off \
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi -o "$work/trace" \
  python profile_inference.py --capture --seconds 15 --runs 1
nsys stats --report cuda_gpu_kern_sum "$work/trace.nsys-rep"
```

Inspect `sample_rf` and `decode_latent` separately. Prioritize kernels with
large cumulative cost, including repeated short launches. Use untraced runs
for latency comparisons. Match the trace to actual dispatch signatures using
the [coverage check](#test-before-shipping) below.

- For fused DiT projections, multiply the padded frame count by batch size
  and active guidance branches to get `m`. At 25 Hz, 5.8 seconds gives 145
  frames padded to 160. With three branches and batch one, that gives 480
  rows. The next bucket gives 576 rows, above the 512-row cutoff for Triton
  split-K. Check both buckets even if the nearest measured winner is the same.
- Check `qkvg` and `swiglu` before optimizing their underlying `gemm` rules.
  A fused winner bypasses the separate projection. After changing a GEMM,
  compare the whole projection plus normalization or activation against
  fusion again.
- For attention, vary batch, reference and context length to exercise both
  K/V alignments. On the FlashAttention path, focus profile edits on the codec.
  Keep decoder channel counts, dilation and accumulation settings distinct.

### Remeasure and refine

Collect exact winners for a real request in a fresh database. This example
exercises automatic duration and reference encoding. Repeat with a different
prompt or add `--seconds 5.8` to probe a length outside the benchmark grid.
Run all probes for one export inside the subshell before the export command.

```bash
(
  set -e
  export IRODORI_AUTOTUNE=on
  export IRODORI_TUNING_CACHE="$work/probe.sqlite3"
  python infer.py --checkpoint ../Irodori-TTS-v5-Small/model.safetensors \
    --codec-repo ../Semantic-DACVAE-Japanese-32dim/weights.pth \
    --model-device cuda --codec-device cuda --model-precision fp16 --codec-precision fp16 \
    --ref-wav ../Irodori-TTS-v5-Small/samples/clone_ref1.wav \
    --text '朝、窓を開けると、庭の木に小さな鳥がとまっていました。' \
    --seed 42 --num-steps 40 --output-wav "$work/sample.wav"
  python -m irodori_tts.kernels.tuning --export "$work/exact.json"
)
```

Use a new database and export filename for each independent repeat. `on`
still reuses SQLite winners. The database stores only the winning time per
candidate list. To see the margin, inspect `timings` in `autotune._choose`
during a fresh measurement. For fusion, inspect
`_qkvg_options` and `_swiglu_options` in the dispatcher. Verify that the
shipping dispatcher can actually select any new configuration.

Copy reproducible exact exceptions into `$work/candidate/my-gpu.json` ahead
of overlapping ranges. Preserve portable fallbacks. Widen
a range only after testing both sides of the proposed boundary and at least
one interior shape. Keep the simpler rule when winners fluctuate.

For a larger search, add samples to the relevant operation in
[sweep.py](../irodori_tts/kernels/tuning/sweep.py). Start between two
different winners, subdivide where the winner changes, then check for
isolated slow buckets at tile boundaries. For example, to measure fusion
at an extra `m`, include it in both `rows` and `fused` in `Sweep.projections`.
Use [generalize.py](../irodori_tts/kernels/tuning/generalize.py) to see
which dimensions share a range before making a broad change.

## Test before shipping

A bundled profile can fill gaps in a local one, even with `IRODORI_AUTOTUNE=off`.
This check temporarily isolates the candidate in one Python process, prints
the selected backend for each tunable signature and fails on any miss.
Single-option launches bypass profile lookup. Repeat for each precision
and workload you intend to cover.

```bash
IRODORI_TUNING_DIR="$work/candidate" IRODORI_AUTOTUNE=off \
  python - --seconds 5 15 60 --runs 1 <<'PY'
from unittest.mock import patch
from irodori_tts.kernels.tuning import autotune, profile
import profile_inference

local, _ = profile._profiles()
with patch.object(profile, "_profiles", return_value=(local, {})):
    profile_inference.main()
    misses = 0
    for key, choice in autotune._choices.items():
        covered = profile.lookup(*key) is not None
        print("hit" if covered else "MISS", key[1], choice)
        misses += not covered
    if misses or not autotune._choices:
        raise SystemExit(f"{misses} misses in {len(autotune._choices)} lookups")
PY
```

Compare the unmodified full export and the candidate in alternating order.
Start a new process for each run because dispatch choices are cached and
recorded in CUDA graphs. Keep the GPU idle between runs.

```bash
(
  set -eo pipefail
  for run in full-1 candidate-1 candidate-2 full-2; do
    dir="$base"
    if [[ $run == candidate-* ]]; then
      dir="$work/candidate"
    fi
    IRODORI_TUNING_DIR="$dir" IRODORI_AUTOTUNE=off \
      python profile_inference.py --runs 5 --save "$work/$run" | tee "$work/$run.log"
  done
)
python -m unittest tests.test_tuning tests.test_kernels
```

Compare `median_ms` and `peak_MiB` per duration. Repeat if the gain is within
the variation between baseline runs. For a known request mix, weight latency
changes by request frequency and check individual regressions. Compare with
the bundled profile too, if present, by unsetting `IRODORI_TUNING_DIR`.
Repeat with `--no-model-deterministic` and check fallback choices without
optional backends.

The benchmark saves raw waveforms at seed 42. Check for nonfinite samples,
clipping and new noise in quiet passages. Listen to held-out prompts with
automatic duration, reference audio and the longest supported requests.
Compare repeated baseline outputs to account for variation from atomic
reductions. Check first-request time separately in the deployment environment.

Keep the baseline, exact measurements, benchmark logs and holdout results
with the experiment. Record which shapes changed, their share of GPU time,
the end-to-end gain and the largest regression. List any untested modes.

Copy the validated JSON file to
[`irodori_tts/kernels/tuning/profiles/`](../irodori_tts/kernels/tuning/profiles).
The package includes every JSON profile in this directory. Each directory
can contain one profile per exact combination of GPU name (without the
`NVIDIA ` prefix), compute capability and multiprocessor count. A local profile
takes priority over the bundled profile. Unmatched rules fall through.

## Rule format

The following example uses a fictional GPU. Keep the `device` object from
your own export and choose rules from measurements on that GPU.

```json
{
  "schema": 1,
  "device": {"name": "Example GPU", "sm": [12, 0], "multiprocessors": 64},
  "rules": {
    "attention": [
      {"when": {"dtype": "fp16", "encoder": false, "time": [512, null]}, "backend": "cutedsl", "param": [64]},
      {"when": {"dtype": "fp16", "encoder": false, "time": [512, null]}, "backend": "cutedsl", "param": [32]},
      {"when": {"dtype": "fp16", "encoder": false}, "backend": "triton", "param": [64, 4, 3]}
    ]
  }
}
```

Each rule has three fields. `when` matches the input, `backend` names the
implementation and `param` lists its integer launch parameters in order.
Use `[]` for a backend that needs no parameters. The first matching rule
whose backend and parameters are available wins. For FP16 DiT attention
with at least 512 query frames, the example tries the first two choices in
order. The third rule also covers shorter queries. If no rule applies, the
[autotune mode](inference.md#tuning) determines what happens next.

An omitted shape field matches any value. A two-element list in `when`
specifies inclusive bounds, with `null` for an open end. Specify `dtype`
explicitly for operations that take it. Omitting it selects FP16.
For DiT projections and attention, `fp16_accum` distinguishes FP16
accumulation from FP32 accumulation. Omit it only if the rule applies to
both modes. Test both sides of each boundary before extending a measurement
to a range.

## Projection GEMMs

The `gemm` list selects the projection implementation in one pass. Each
projection multiplies an M × K activation by the transpose of an N × K
weight. Tune all three model modes using the same database before exporting.

| Model flags | Inputs | Accumulation |
| --- | --- | --- |
| `--model-precision fp16` | FP16 | FP16 allowed |
| `--model-precision fp16 --no-model-fp16-accum` | FP16 | FP32 |
| `--model-precision bf16` | BF16 | FP32 |

The `torch` backend calls PyTorch linear. The `triton` parameters are the
tile height and width. On Linux and Windows, `cublas` calls HGEMM for FP16
accumulation using PyTorch's current cuBLAS handle. Both platforms load
libraries matching PyTorch's CUDA major version. HGEMM is also the default
for FP16 accumulation when no rule matches and tuning is disabled or the
stream is capturing. One profile covers different cuBLAS versions on the
same GPU. The library chooses its own implementation for each call.

On SM12x, aligned v5 Small projections with FP16 accumulation
can also use CuTe DSL. Both variants exchange MMA fragments in shared
memory to write eight adjacent FP16 values per thread. The input tile
can cover a partial K dimension, including the 3680-wide down projection.

| Backend | Parameters in order |
| --- | --- |
| `cutedsl` | M, N and K tile sizes, pipeline stages, warp rows, warp columns |
| `cutedsl_tma` | The same six parameters, then K-loop unroll factor and a transpose flag (0 or 1) |

The first variant uses asynchronous per-thread copies. The TMA variant
prefetches all pipeline stages and refills each stage after the last
shared-memory read. A transpose flag of 1 swaps the MMA inputs and
transposes the result during the exchange. This allows additional warp
shapes without changing checkpoint layout. Keep a compatible fallback
after these rules for installations without CuTe DSL.

For short sequences, `triton_split` and `triton_atomic` partition K across
thread blocks. Both take tile height, tile width and partition count.
`triton_split` writes partial sums to scratch space and adds them in a
fixed order in FP32. `triton_atomic` clears its accumulator and adds the
partials directly. The addition order can vary across replays.

The tuner times consecutive projections per CUDA graph replay, including
any initialization and reduction. For small GEMMs it rotates through
copies of the weight to simulate consecutive DiT layers. These temporary
copies use at most 128 MiB and are skipped when free memory is low.
By default, `infer.py` and `profile_inference.py` exclude `triton_atomic`
from tuning and profile lookup. Pass `--no-model-deterministic` to allow it.
Enabling PyTorch deterministic algorithms before graph capture always
excludes it. A fixed reduction order can still produce different rounding
from an unsplit GEMM.

## DiT query, key, value and attention gate

The `qkvg` rules select a projection for v5 Small. Match on `dtype`, `m` (batch
size times padded frame count) and `fp16_accum`.

The `gemm` backend takes no parameters. It runs the selected projection
and then the selected `qk` normalization and rotary kernel.

The `triton` and `triton_tma` backends normalize each 64-channel head,
rotate the first ten heads of Q and K, and write the target K/V slots
directly. Attention reads the gate from a contiguous 1280-channel tensor.
Both variants take tile M, tile N, tile K, pipeline stages, row grouping
and column order. Order 0 walks the joined weight in storage order. Order
1 alternates Q, K, V and gate tiles. Only the TMA variant requires tensor
descriptors.

The `cutedsl` variant uses the six tile and warp parameters of the
CuTe DSL projection GEMM. It exchanges fragments in shared memory so
eight lanes can normalize and rotate one head. It writes the target
portion of the K/V cache and the compact gate directly. It requires
FP16 accumulation and SM12x.

## DiT gate and up projections

The `swiglu` rules select a complete gate/up projection and activation for
v5 Small. Match on `dtype`, `m` (batch size times padded frame count) and
`fp16_accum`. All candidates read the same joined 7360 × 1280 weight, with
the 3680 gate rows followed by the 3680 up rows. The output feeds the
separately tuned down projection.

| Backend | Parameters in order |
| --- | --- |
| `gemm` | Empty list. Use the selected `gemm` backend followed by the activation. |
| `triton` | Output tile width before activation, K tile, stages, row grouping |
| `triton_tma` | Same as `triton`, with a 3D tensor descriptor for the two weight halves |
| `cutedsl` | Tile M, tile N before activation, stages, column grouping |
| `cutedsl_tma` | The eight TMA projection GEMM parameters, with N measured before activation |

The Triton kernels use 128 rows per tile. Row grouping zero traverses all
rows of a column tile first. The `cutedsl` kernel uses a K tile of 32 and
interleaves groups of eight gate and up rows during the asynchronous copy.
Its candidates cover N widths from 64 through 224 in steps of 32. Each
tile produces N/2 output columns. For example, a width of 160 covers the
joined projection in 46 tiles with no partial column tile. At widths 192
and 224, the tuner uses 128 rows for FP16 accumulation and 64 rows for
FP32 accumulation to limit register pressure.

The `cutedsl_tma` kernel loads both halves of a gate/up tile using one
3D descriptor. It applies SiLU to the gate and multiplies by the up
projection during the vectorized output exchange. It requires FP16
accumulation and SM12x.

Profiles can list a second backend for the same shape when an optional
dependency is unavailable. With tuning disabled, unmatched shapes use
separate projection and activation launches.

## DACVAE residual convolutions

For both `conv` and `upsample`, the tuner compares Triton tiles against
`cudnn` with `param: []` when PyTorch has cuDNN enabled and available.
This includes the codec sweeps on Hopper and datacenter Blackwell.
The cuDNN path uses channels-last 2D convolutions with a singleton height.
Upsampling uses a transposed convolution with bias. The seven-tap and
pointwise convolutions use a separate kernel to apply the bias and Snake
or residual addition. The tuner includes that kernel in the timing.
Generated ranges that select cuDNN include a Triton fallback.

The `decoder_residual` rule matches `dtype`, `batch`, `time`, `c`, `dilation`
and `wide`. Both backends use `param: []`. The `conv` backend runs two
separately tuned `conv` calls. On SM90 and newer GPUs, the
[CuTe DSL kernel](../irodori_tts/kernels/cutedsl/residual.py) can process
all 96 channels of a time tile in one block. It requires channels-last
activations and 16-byte-aligned tensors.

The first Snake activation runs separately. The fused kernel keeps the
output of the seven-tap convolution and the following Snake activation
in shared memory for the pointwise convolution and residual addition.
For Triton and CuTe DSL, `wide` selects FP32 accumulation for the seven-tap
convolution or upsampling. The pointwise kernel always accumulates in FP32.
cuDNN selects its own algorithm for the input dtype. Allowing FP16
accumulation does not require cuDNN to use it.

## Trace a rule to its kernel

Check the version you plan to deploy before editing an exported rule.
The launch code determines how each backend interprets `param`.

1. Look up the operation in [profile.py](../irodori_tts/kernels/tuning/profile.py).
   `FIELDS` gives the order of the `when` fields in a runtime signature.
   `PARAM_COUNTS` gives the parameter count for each backend.
2. Search for the quoted operation name in
   [f16_dispatcher.py](../irodori_tts/kernels/f16_dispatcher.py). For example,
   search for `"attention"` to find its call to
   [dispatch](../irodori_tts/kernels/tuning/autotune.py), which inserts the
   tensor dtype after the operation name.
3. Read the candidate list and follow the selected branch in `run` to the
   backend launch. For attention these branches lead to
   [Triton](../irodori_tts/kernels/triton/attention.py) and
   [CuTe DSL](../irodori_tts/kernels/cutedsl/attention.py).
   For cuBLAS HGEMM, see [blas.py](../irodori_tts/kernels/blas.py).
