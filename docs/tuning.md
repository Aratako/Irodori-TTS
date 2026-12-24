# Tuning CUDA inference

Start with the [bundled profiles](../irodori_tts/kernels/tuning/profiles).
If your GPU has no matching profile or your requests use different batch
sizes, run a sweep on the target GPU. To tune for a specific mix of prompts,
references and durations, [measure your own requests](#exporting-a-custom-workload).

## Adding a GPU profile

Run the Bash commands from the repository root on an idle GPU with the
[kernel dependencies](inference.md#optimized-inference-kernels) you plan
to deploy. The sweeps use synthetic v5 Small inputs and require no weights.
Choose a new output path for each export.

| Sweep | When to use it | Coverage |
| --- | --- | --- |
| `quick` | Get started with default FP16 inference | Short and medium DiT sequences, one and three guidance branches, 5-second decode |
| `full` | Prepare a profile for distribution or longer clips | More lengths through 60 seconds, one to four guidance branches, both FP16 accumulation settings where supported, and BF16 on compatible GPUs |

For a quick profile, run

```bash
python -m irodori_tts.kernels.tuning --tune quick --export ../tuning/quick/my-gpu.json
```

For a full profile, run

```bash
python -m irodori_tts.kernels.tuning --tune full --export ../tuning/full/my-gpu.json
```

Both sweeps default to one candidate per prompt. To cover one, four and
eight candidates in a single profile, run

```bash
python -m irodori_tts.kernels.tuning --tune full --batch-size 1 4 8 --export ../tuning/batched/my-gpu.json
```

`--batch-size` counts candidates before classifier-free guidance. Eight
candidates with three guidance branches give 24 sequences. Pass `8` for
that workload. The decoder sweep processes one clip at a time, matching
`--decode-mode sequential`.

Use `--device cuda:1` to select another GPU. Sweeps ignore installed profiles
and reuse compatible measurements, so you can rerun an interrupted command.
For an independent measurement, set `IRODORI_TUNING_CACHE` to a new SQLite
file before starting.

### MXFP8 on SM12x

Both MX sweeps require CUDA 13 and CuTe DSL. Use `--batch-size` as above.
The quick sweep covers MXFP8 projections, the decoder and both INT8 and MXFP8 Q/K attention.

```bash
python -m irodori_tts.kernels.tuning --tune mx-quick --export ../tuning/mx-quick/my-gpu.json
```

For more projection lengths, guidance branches and decoder shapes, run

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

To check a packed profile with real inputs, use `profile_inference.py`
with `--packed-dir` and set both `--model-precision` and `--codec-precision`
to `mxfp8`. Check both `--attention-precision int8` and
`--attention-precision mxfp8`. Include a case with a reference, multiple
candidates, and a duration between the sweep points.

## Using a profile

Set the **directory** containing your JSON before starting inference.

```bash
export IRODORI_TUNING_DIR=../tuning/full
export IRODORI_AUTOTUNE=auto
```

Use `../tuning/quick` or `../tuning/batched` for the other examples. The runtime
reads only this directory. Keep one profile per GPU name, compute capability
and multiprocessor count. Unset `IRODORI_TUNING_DIR` to use the bundled profiles.

The loader warns and skips profiles with a missing or outdated
`environment.revision`. If you used an older example without an `environment`
block, [run a new sweep](#adding-a-gpu-profile) and reapply any custom rules
to the export.

| `IRODORI_AUTOTUNE` | What happens when a request arrives |
| --- | --- |
| `auto` (default) | Use matching rules, then cached measurements. Benchmark missing shapes on first use. |
| `off` | Use matching rules and fall back to the first eligible kernel. Skip timing and the timing cache. |
| `on` | Ignore profiles, reuse cached measurements and benchmark missing shapes. |

## Exporting a custom workload

Use a fresh database to isolate your workload. Run all the requests you
want to include with the same GPU, software environment and database,
then export once.

```bash
(
  set -e
  export IRODORI_AUTOTUNE=on
  export IRODORI_TUNING_CACHE=../tuning/run.sqlite3
  python profile_inference.py --packed-dir ../opt_weights --runs 5 --seconds 5 10 15 30 60
  python -m irodori_tts.kernels.tuning --generalize --export ../tuning/custom/my-gpu.json
)
```

- For original weights, replace `--packed-dir` and its argument with
  `--checkpoint PATH --codec-repo PATH`.
- For BF16, repeat the benchmark with `--model-precision bf16 --codec-precision bf16`.
  For other [FP16 accumulation modes](inference.md#fp16-accumulation), add
  `--no-model-fp16-accum` or `--decoder-fp16-accum` as appropriate.
- Fixed durations skip automatic duration prediction. To include it, run
  `infer.py` without `--seconds` in the same subshell before exporting.
  See the [reference request example](#remeasure-and-refine).

Omit `--generalize` to export only the shapes you measured. The quick and
full sweeps already extend measurements to nearby lengths where supported.
On Hopper, DiT attention rules keep the measured batch size, precision
and gate layout. They select the nearest query capacity, then key capacity
and packed token count, without crossing the 768-query boundary. SwiGLU
rules stay within the row ranges where the measured tiles are eligible.
Check coverage with the [requests you plan to serve](#test-before-shipping).

## Improving on the full sweep

Start with the full profile and keep an unchanged copy for comparison.
Select durations, batch sizes, precision settings and references that
reflect your traffic. Reserve other prompts and lengths for validation.

### Find expensive shapes

Run the following blocks in the same Bash session. They assume the
full profile is `../tuning/full/my-gpu.json` and use the default paths
in [profile_inference.py](../profile_inference.py). Adjust checkpoint
paths consistently across runs.

```bash
base=../tuning/full
work=$(mktemp -d ../tuning/review.XXXXXX)
mkdir "$work/candidate"
cp "$base/my-gpu.json" "$work/candidate/"
IRODORI_TUNING_DIR="$base" IRODORI_AUTOTUNE=off \
  python profile_inference.py --runs 5 | tee "$work/baseline.log"
```

Compare stage medians across durations. To investigate a slow stage,
capture one warmed request with Nsight Systems. Change `15` to the duration
you want to investigate.

```bash
IRODORI_TUNING_DIR="$base" IRODORI_AUTOTUNE=off \
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi -o "$work/trace" \
  python profile_inference.py --capture --seconds 15 --runs 1
nsys stats --report cuda_gpu_kern_sum "$work/trace.nsys-rep"
```

Rank kernels by total GPU time within `sample_rf` and `decode_latent`.
Use the [coverage check](#test-before-shipping) to identify the rules
that ran. Check `qkvg` and `swiglu` before editing a projection's
`gemm` rule. A fused projection bypasses that rule.

### Remeasure and refine

Collect exact measurements for a request the sweep may have missed.
This example exercises reference encoding and automatic duration. Add
`--seconds 5.8` to investigate a specific length instead.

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

Repeat with a fresh database and export filename. If the same kernel
wins consistently, copy its exact rule ahead of overlapping ranges in
`$work/candidate/my-gpu.json`. Before widening a range, test both sides
of the boundary and a length inside it. Keep the simpler rule when the
results vary between runs.

### Rule format

Keep the `device` and `environment` blocks from your export. Both are required.
This example uses a fictional GPU and shows only the required environment field.

```json
{
  "schema": 1,
  "device": {"name": "Example GPU", "sm": [12, 0], "multiprocessors": 64},
  "environment": {"revision": 24},
  "rules": {
    "paged_attention": [
      {"when": {"dtype": "fp16", "time": [512, null]}, "backend": "cutedsl", "param": [64]},
      {"when": {"dtype": "fp16", "time": [512, null]}, "backend": "cutedsl", "param": [32]},
      {"when": {"dtype": "fp16"}, "backend": "triton", "param": [64, 4, 3]}
    ]
  }
}
```

Rules are tried in order. The first matching rule with an eligible backend
and parameter list wins. For FP16 DiT attention with at least 512 query
slots per sequence, this example tries the two CuTe DSL tiles in order,
then Triton. Shorter queries go directly to Triton.

- In `when`, ranges include both endpoints. `null` leaves an end open.
  Omitted fields match any value except `dtype`, which defaults to FP16.
- Keep `fp16_accum` explicit unless both accumulation modes use the same
  choice. Keep a fallback for installations without optional kernels.
- For `upsample` and `decoder_residual`, `activated` distinguishes calls
  that also compute the next Snake activation from those that do not.
- Copy `backend` and `param` together from a measured rule. Use `[]` for
  a backend with no launch parameters.

Use `paged_attention` for DiT and `attention` for the latent encoder.
For DiT, `batch` includes guidance branches, `time` and `length` are the
query and key capacities per sequence, and `tokens` counts packed slots
across all sequences. For example, three 145-frame sequences have
`time: 160` and `tokens: 448`. The projection's `m` is also 448.

## Test before shipping

Check whether the candidate covers every tunable shape in a benchmark.
The following command prints each choice and fails on any miss. Repeat
for the precisions and workloads you plan to support.

```bash
IRODORI_TUNING_DIR="$work/candidate" IRODORI_AUTOTUNE=off \
  python - --seconds 5 15 60 --runs 1 <<'PY'
from irodori_tts.kernels.tuning import autotune, profile
import profile_inference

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

Compare the baseline and candidate without tracing. Alternate the order
and start a new process for each run.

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

Compare `median_ms` and `peak_MiB` at each duration. Repeat if the gain
is within the variation between baseline runs. The benchmark warms up
each duration three times. Measure first-request latency separately.

Check the saved waveform tensors for clipping and noise in quiet passages.
Listen to held-out prompts with automatic duration, reference audio and
long outputs. If you allow atomic reductions, repeat with
`--no-model-deterministic` and compare repeated baseline runs too.

To distribute the profile with the package, copy the validated JSON to
[`irodori_tts/kernels/tuning/profiles/`](../irodori_tts/kernels/tuning/profiles).

## Where to check the implementation

| Question | Source |
| --- | --- |
| Which workloads does a sweep measure on my GPU? | [sweep.py](../irodori_tts/kernels/tuning/sweep.py) and [mx_sweep.py](../irodori_tts/kernels/tuning/mx_sweep.py) — `run` and the sweep classes |
| Which fields and parameter counts are valid for a rule? | [profile.py](../irodori_tts/kernels/tuning/profile.py) — `FIELDS`, `PARAM_COUNTS` and `_validate` |
| Which tiles are eligible and how does the kernel use `param`? | [f16_dispatcher.py](../irodori_tts/kernels/f16_dispatcher.py) — find the operation and follow its backend call into [Triton](../irodori_tts/kernels/triton) or [CuTe DSL](../irodori_tts/kernels/cutedsl) |
| How close were the competing timings? | Inspect `timings` in [autotune.py](../irodori_tts/kernels/tuning/autotune.py) at `_choose` during a fresh run. The cache stores only the winner. |
| How do measurements become ranges and fallbacks? | [generalize.py](../irodori_tts/kernels/tuning/generalize.py) — `_generalize` and `_gemms` |
