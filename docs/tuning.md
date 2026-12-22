# CUDA kernel selection

The [kernel package](../irodori_tts/kernels) contains the backends used by
the inference graphs. Import these modules through `irodori_tts.kernels`.
The graph code selects the attention layout before recording a request.
Kernel tuning chooses among compatible implementations for that layout.

| Module | Operations |
| --- | --- |
| `triton` | Shared RMS normalization, gated products, rotary embeddings, K/V packing, FP16 and BF16 attention, GEMM, fused SwiGLU, guidance, duration prediction and DACVAE synthesis |
| `cutedsl` | Q/K normalization with RoPE and K/V writes, Snake activation, fused SwiGLU and gated attention |
| `fa2` | PyTorch variable-length attention |
| `fa3` | FlashAttention-3 capability probe, prefix attention, packed sequences and paged K/V |
| `fa4` | FlashAttention-4 variable-length and paged attention on Blackwell |
| `tuning` | GPU profiles, candidate timing and the local results database |

`f16_dispatcher.py` selects eligible kernels for the current dtype, shape and memory
layout. `blas.py` provides the cuBLAS and cuBLASLt projection paths.
Installations without CuTe DSL can run both FP16 and BF16 graphs with Triton.

## Adding a GPU profile

Run from the repository root with exported weights and the GPU to tune.
Choose a new database path for an independent run. Keep other GPU workloads
idle and exercise the lengths, guidance settings and reference inputs you use.

```bash
export IRODORI_AUTOTUNE=on
export IRODORI_TUNING_CACHE=../tuning/run.sqlite3
python profile_inference.py --packed-dir ../opt_weights --runs 5 --seconds 5 10 15 30 60
python -m irodori_tts.kernels.tuning --export ../tuning/profiles/my-gpu.json
```

The default sweep measures 5, 10, 15, 30 and 60 seconds of audio at 40 RF steps.
Each length gets three warmup requests before timing. The report includes median
time through decode, per-stage timings and peak allocated GPU memory.
Use `--seconds` to select a subset or a single duration for `--capture`.
To tune BF16, add `--model-precision bf16 --codec-precision bf16`. With
`--packed-dir`, each half-precision component loads from its own precision
subdirectory. To include both precisions in one profile, run both sweeps
with the same database before exporting.
To profile the original weights, omit `--packed-dir` and set `--checkpoint` and
`--codec-repo` to the local model and codec paths.

Choose only modes supported on the target GPU. The exporter selects the
current device and software stack. Pass `--device cuda:1` to select a device.
Each trial warms the kernel and measures five groups of three launches with
CUDA events. The median time selects the winner. Each exported rule contains
named dimensions and the actual launch configuration. The exporter refuses
to overwrite a file.

## Test before shipping

Set `IRODORI_TUNING_DIR` to the directory containing the profile, set
`IRODORI_AUTOTUNE=auto` and change `IRODORI_TUNING_CACHE` to a fresh database
path. Repeat the benchmark in a new process. A database created during this
run indicates that some shapes need measurements. Compare warmed timings,
waveforms at a fixed seed and reference encoding. Check short and long inputs.
Run `python -m unittest tests.test_tuning tests.test_kernels`.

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
  "device": {"name": "Example GPU", "sm": [9, 0], "multiprocessors": 64},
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
libraries matching PyTorch's CUDA major version.

For short sequences, `triton_split` and `triton_atomic` partition K across
thread blocks. Both take tile height, tile width and partition count.
`triton_split` writes partial sums to scratch space and adds them in a
fixed order in FP32. `triton_atomic` clears its accumulator and adds the
partials directly. The addition order can vary across replays.

With CUDA 13, `cublaslt` can select an explicit algorithm for any of the three
modes. Its first four parameters are the algorithm ID, tile ID, custom option and
stage ID. Split-K plans append the partition count and cuBLASLt reduction
scheme (1 for in-place, 2 for compute type, 4 for output type). FP32
accumulation only permits scheme 2 for split-K. Each rule must specify
`dtype`, `fp16_accum` and the exact cuBLASLt `version` in `when`.
Place these rules before broader fallbacks.

The dispatcher checks the selected algorithm against the input layout.
An unavailable library, different version, insufficient alignment or
unsupported plan lets a later compatible rule match. When tuning a new
shape, the tuner requests up to eight cuBLASLt candidates each with zero
and 16 MiB of workspace. It times unique candidates alongside the other
eligible backends. A profiled algorithm can also be used when absent from
the heuristic shortlist. Each launch allocates only the scratch space
required by its checked plan on the current stream.

The tuner times consecutive projections per CUDA graph replay, including
any initialization and reduction. For small GEMMs it rotates through
copies of the weight to simulate consecutive DiT layers. These temporary
copies use at most 128 MiB and are skipped when free memory is low.
Pass `--model-deterministic` to `infer.py` or `profile_inference.py` to exclude
`triton_atomic` and in-place cuBLASLt split-K plans from tuning and
profile lookup. Enabling PyTorch deterministic
algorithms before graph capture applies the same filter. A fixed reduction
order can still produce different rounding from an unsplit GEMM.

## DiT query, key, value and attention gate

The `qkvg` rules select a projection for v5 Small when the graph has room
for the target keys and values in its cache. Match on `dtype`, `m` (batch
size times padded frame count) and `fp16_accum`.

The `gemm` backend takes no parameters. It runs the selected projection
and then the selected `qk` normalization and rotary kernel. This path also
handles graphs that concatenate each layer's keys and values separately.

The `triton` and `triton_tma` backends normalize each 64-channel head,
rotate the first ten heads of Q and K, and write the target K/V slots
directly. Attention reads the gate from a contiguous 1280-channel tensor.
Both variants take tile M, tile N, tile K, pipeline stages, row grouping
and column order. Order 0 walks the joined weight in storage order. Order
1 alternates Q, K, V and gate tiles. Only the TMA variant requires tensor
descriptors.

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

The Triton kernels use 128 rows per tile. Row grouping zero traverses all
rows of a column tile first. The CuTe DSL kernel uses a K tile of 32 and
interleaves groups of eight gate and up rows during the asynchronous copy.
Profiles can list a second backend for the same shape when an optional
dependency is unavailable. With tuning disabled, unmatched shapes use
separate projection and activation launches.

To tune the [decoder accumulation setting](inference.md#fp16-accumulation),
repeat the sweep with `--decoder-fp16-accum` before exporting.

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
   For projection algorithms, see [blas.py](../irodori_tts/kernels/blas.py).
