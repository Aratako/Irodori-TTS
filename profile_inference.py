"""Benchmark warmed CUDA synthesis or capture a request with nsys -c cudaProfilerApi."""

import argparse
import inspect
from pathlib import Path
from statistics import median

import torch

from irodori_tts.devices import MX_PRECISIONS, QK_PRECISIONS, RUNTIME_PRECISIONS
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest
from irodori_tts.packed_weights import PACKED_DTYPES

TEXT = (
    "朝、窓を開けると、庭の木に小さな鳥がとまっていました。"
    "今日はとてもいい天気です。お弁当を持って、家族みんなで川沿いの道を歩いてみようと思います。"
)
MORE = (
    "橋を渡った先には、春になると一面に花が咲く広い公園があります。"
    "子どもたちはそこで遊ぶのが大好きで、昨日の夜から、何を持っていこうか相談していました。"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seconds", type=int, choices=(5, 10, 15, 30, 60), nargs="+", default=[5, 10, 15, 30, 60]
    )
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--checkpoint", default="../Irodori-TTS-v5-Small/model.safetensors")
    parser.add_argument("--codec-repo", default="../Semantic-DACVAE-Japanese-32dim/weights.pth")
    parser.add_argument("--model-precision", choices=RUNTIME_PRECISIONS, default="fp16")
    parser.add_argument("--codec-precision", choices=RUNTIME_PRECISIONS, default="fp16")
    parser.add_argument(
        "--packed-dir",
        type=Path,
        help="Root directory produced by pack_weights.py",
    )
    parser.add_argument(
        "--attention-precision", choices=QK_PRECISIONS, default=RuntimeKey.attention_precision
    )
    parser.add_argument("--capture", action="store_true")
    for name in ("model", "decoder"):
        parser.add_argument(
            f"--{name}-fp16-accum",
            action=argparse.BooleanOptionalAction,
            default=getattr(RuntimeKey, f"{name}_fp16_accum"),
        )
    parser.add_argument(
        "--model-deterministic",
        action=argparse.BooleanOptionalAction,
        default=RuntimeKey.model_deterministic,
        help="Exclude atomic split-K reductions from fused DiT projections.",
    )
    parser.add_argument("--ref-wav")
    parser.add_argument(
        "--save", type=Path, help="Save raw waveform tensors for regression checks."
    )
    args = parser.parse_args()
    if args.runs < 1 or (args.capture and len(args.seconds) != 1):
        parser.error("Use positive --runs and select one duration per --capture.")
    key = RuntimeKey(
        str(args.packed_dir / args.model_precision / "model.safetensors")
        if args.packed_dir and args.model_precision in (*PACKED_DTYPES, *MX_PRECISIONS)
        else args.checkpoint,
        "cuda",
        str(args.packed_dir / args.codec_precision / "codec.safetensors")
        if args.packed_dir and args.codec_precision in (*PACKED_DTYPES, *MX_PRECISIONS)
        else args.codec_repo,
        args.model_precision,
        "cuda",
        args.codec_precision,
        model_fp16_accum=args.model_fp16_accum,
        attention_precision=args.attention_precision,
        model_deterministic=args.model_deterministic,
        decoder_fp16_accum=args.decoder_fp16_accum,
    )
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        "model_fp16_accum",
        args.model_fp16_accum,
        "model_deterministic",
        args.model_deterministic,
        "decoder_fp16_accum",
        args.decoder_fp16_accum,
    )
    print("model", args.model_precision, "codec", args.codec_precision)
    rt = InferenceRuntime.from_key(key)
    print(
        "runtime",
        inspect.getfile(InferenceRuntime),
        "model",
        next(rt.model.parameters()).dtype,
        "decoder",
        next(rt.codec.model.decoder.parameters()).dtype,
    )
    for seconds in args.seconds:
        request = SamplingRequest(
            text=TEXT + (MORE if seconds >= 30 else ""),
            seconds=seconds,
            ref_wav=args.ref_wav,
            style_caption="明るく元気に話す",
            num_steps=40,
            rf_cuda_graph=True,
            seed=42,
            trim_tail=False,
        )
        for _ in range(3):
            result = rt.synthesize(request)
        graphs = rt._velocity_graphs
        print("Fused", args.model_precision, graphs is not None and graphs.fused)
        torch.cuda.reset_peak_memory_stats()
        results = [rt.synthesize(request) for _ in range(args.runs)]
        stages = [dict(r.stage_timings) for r in results]
        print(f"{seconds}s ms", [round(r.total_to_decode * 1000, 2) for r in results])
        print(
            "median_ms",
            round(median(r.total_to_decode for r in results) * 1000, 2),
            {k: round(median(s[k] for s in stages) * 1000, 2) for k in stages[0]},
            "peak_MiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        if args.capture:
            rt._generate = torch.cuda.nvtx.range("sample_rf")(rt._generate)
            rt._decode_candidates = torch.cuda.nvtx.range("decode_latent")(rt._decode_candidates)
            with torch.cuda.profiler.profile(), torch.cuda.nvtx.range(f"synthesize_{seconds}s"):
                result = rt.synthesize(request)
                torch.cuda.synchronize()
        for r in [result, *results]:
            if r.audio.shape[-1] != seconds * r.sample_rate:
                raise RuntimeError(f"Unexpected audio length {r.audio.shape} at {r.sample_rate}")
            if not torch.isfinite(r.audio).all() or r.audio.float().std() < 1e-5:
                raise RuntimeError("Invalid waveform")
        if args.save:
            args.save.mkdir(exist_ok=True, parents=True)
            torch.save(result.audio.cpu(), args.save / f"{seconds}s.pt")


if __name__ == "__main__":
    main()
