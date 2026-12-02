#!/usr/bin/env python3
"""台本テキストから、ささやき生成 → バイノーラル化 → 連結までを一括で行うスクリプト。

使い方 (Irodori-TTS フォルダの中で実行):
    uv run --no-sync python make_asmr.py script.txt
    uv run --no-sync python make_asmr.py script.txt --out my_output --gap 1.2

台本フォーマット (UTF-8テキスト):
    - 1行 = 1文。そのまま読み上げます
    - 行頭の "R:" / "L:" で耳を指定。省略した行は直前の耳を引き継ぎます (最初は R)
    - "#" で始まる行と空行は無視します
    - 文頭に 👂 が無ければ自動で1つ付けます (--no-auto-emoji で無効化)

出力 (デフォルト: <台本名>_output/ フォルダ):
    - lines/01_R.wav ...   行ごとのモノラル音声
    - final.wav             バイノーラル化して連結した完成版 (ステレオ)
    - final_mono.wav        定位なしの連結版 (確認用)
    - manifest.txt          使った設定の記録

注意:
    - バイノーラル化は疑似方式 (耳間時間差 + 音量差 + 遠い耳へのローパス) です。
      dearVR MICRO の HRTF 処理より定位感は一段落ちます。
    - モデルの読み込みは最初の1回だけ。2本目以降はそのまま生成が続きます。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# ===== 採用済みの設定 (2026-11-28 聞き比べ V1) =====
DEFAULT_CAPTION = (
    "耳元で小さくささやく若い女性の声。息は多めだが、言葉ははっきり聞き取れる。"
    "ゆっくり、静かで親密な雰囲気"
)
DEFAULT_CHECKPOINT = "Aratako/Irodori-TTS-v4.1-Small"
DEFAULT_SEED = 1234
DEFAULT_AZIMUTH = 80.0  # 度。右耳は +、左耳は -
DEFAULT_GAP = 1.0  # 文と文の間の無音 (秒)


def parse_script(path: Path) -> list[dict]:
    """台本を [{ear, text}, ...] に変換する。"""
    lines: list[dict] = []
    ear = "R"
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([RLrl])\s*[:：]\s*(.*)$", line)
        if m:
            ear = m.group(1).upper()
            line = m.group(2).strip()
        if line:
            lines.append({"ear": ear, "text": line})
    return lines


def build_runtime():
    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        default_runtime_device,
        download_hf_checkpoint,
    )

    checkpoint_path = download_hf_checkpoint(DEFAULT_CHECKPOINT)
    device = default_runtime_device()
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=checkpoint_path,
            model_device=device,
            codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
            model_precision="fp32",
            codec_device=device,
            codec_precision="fp32",
            codec_deterministic_encode=True,
            codec_deterministic_decode=True,
            compile_model=False,
            compile_dynamic=False,
            split_rare_tokens=True,
        )
    )
    return runtime


def synthesize_line(runtime, text: str, caption: str, seed: int):
    """infer.py と同じ既定値で1文を生成し、(audio, sample_rate) を返す。"""
    from irodori_tts.inference_runtime import SamplingRequest, resolve_cfg_scales

    cfg_text, cfg_caption, cfg_speaker, _ = resolve_cfg_scales(
        cfg_guidance_mode="independent",
        cfg_scale_text=3.0,
        cfg_scale_caption=3.0,
        cfg_scale_speaker=5.0,
        cfg_scale=None,
        use_caption_condition=True,
        use_speaker_condition=False,
    )
    request = SamplingRequest(
        text=text,
        caption=caption,
        ref_wav=None,
        ref_wavs=None,
        ref_latent=None,
        ref_latents=None,
        ref_embed=None,
        no_ref=True,
        ref_normalize_db=-16.0,
        ref_ensure_max=True,
        num_candidates=1,
        decode_mode="sequential",
        seconds=None,
        duration_scale=1.0,
        max_ref_seconds=None,
        max_text_len=None,
        max_caption_len=None,
        num_steps=None,
        cfg_scale_text=cfg_text,
        cfg_scale_caption=cfg_caption,
        cfg_scale_speaker=cfg_speaker,
        cfg_guidance_mode="independent",
        cfg_scale=None,
        cfg_min_t=0.5,
        cfg_max_t=1.0,
        truncation_factor=None,
        rescale_k=None,
        rescale_sigma=None,
        context_kv_cache=True,
        speaker_kv_scale=None,
        speaker_kv_min_t=None,
        speaker_kv_max_layers=None,
        speaker_uncond_mode="mask",
        seed=seed,
        t_schedule_mode="linear",
        sway_coeff=-1.0,
        trim_tail=True,
        tail_window_size=20,
        tail_std_threshold=0.05,
        tail_mean_threshold=0.1,
        lora_adapter=None,
    )
    result = runtime.synthesize(request, log_fn=None)
    return result.audio, result.sample_rate


def apply_binaural(mono, sample_rate: int, azimuth_deg: float):
    """疑似バイノーラル: 耳間時間差 + 音量差 + 遠い耳へのローパス。

    azimuth_deg: 右が正、左が負。0 で中央 (無加工に近い)。
    戻り値: shape (2, N) の float32 numpy 配列 [L, R]。
    """
    import numpy as np

    x = np.asarray(mono, dtype=np.float32).reshape(-1)
    theta = np.deg2rad(azimuth_deg)
    # 耳間時間差: 最大 約0.65ms (頭の大きさ由来)
    itd_sec = 0.00065 * np.sin(theta)
    delay = int(round(abs(itd_sec) * sample_rate))
    # 音量差: 遠い耳は最大で約半分
    far_gain = 1.0 - 0.55 * abs(np.sin(theta))
    # 遠い耳のローパス (1次IIR): 高音は頭に遮られる
    fc = 3200.0
    alpha = 1.0 - np.exp(-2.0 * np.pi * fc / sample_rate)

    def lowpass(sig: np.ndarray) -> np.ndarray:
        y = np.empty_like(sig)
        acc = 0.0
        for i, v in enumerate(sig):
            acc += alpha * (float(v) - acc)
            y[i] = acc
        return y

    near = x.copy()
    far = lowpass(x) * far_gain
    if delay > 0:
        far = np.concatenate([np.zeros(delay, dtype=np.float32), far])

    n = max(len(near), len(far))
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    if azimuth_deg >= 0:  # 右耳が近い
        right[: len(near)] = near
        left[: len(far)] = far
    else:  # 左耳が近い
        left[: len(near)] = near
        right[: len(far)] = far
    return np.stack([left, right])


def main() -> None:
    parser = argparse.ArgumentParser(description="台本からASMR音声を一括生成")
    parser.add_argument("script", help="台本テキストファイル")
    parser.add_argument("--out", default=None, help="出力フォルダ (既定: <台本名>_output)")
    parser.add_argument("--caption", default=DEFAULT_CAPTION, help="Caption (声の指定)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed (全行で固定)")
    parser.add_argument("--azimuth", type=float, default=DEFAULT_AZIMUTH, help="耳の角度 (度)")
    parser.add_argument("--gap", type=float, default=DEFAULT_GAP, help="文間の無音 (秒)")
    parser.add_argument(
        "--no-auto-emoji",
        action="store_true",
        help="文頭への 👂 の自動追加をしない",
    )
    args = parser.parse_args()

    script_path = Path(args.script)
    if not script_path.is_file():
        print(f"台本が見つかりません: {script_path}", file=sys.stderr)
        raise SystemExit(1)

    entries = parse_script(script_path)
    if not entries:
        print("台本に読み上げる行がありません。", file=sys.stderr)
        raise SystemExit(1)

    out_dir = Path(args.out) if args.out else script_path.with_name(script_path.stem + "_output")
    lines_dir = out_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)

    print(f"台本: {script_path} ({len(entries)}行)")
    print("モデルを読み込んでいます (初回のみ)…")
    runtime = build_runtime()

    import numpy as np
    import torch
    import torchaudio
    from irodori_tts.inference_runtime import save_wav

    stereo_chunks: list[np.ndarray] = []
    mono_chunks: list[np.ndarray] = []
    sample_rate: int | None = None

    for i, entry in enumerate(entries, start=1):
        text = entry["text"]
        if not args.no_auto_emoji and not text.startswith("👂"):
            text = "👂 " + text
        label = f"{i:02d}_{entry['ear']}"
        print(f"[{label}] {text}")
        audio, sr = synthesize_line(runtime, text, args.caption, args.seed)
        sample_rate = sr
        line_path = lines_dir / f"{label}.wav"
        save_wav(str(line_path), audio, sr)

        # 生成したWAVを読み直してバイノーラル化
        wav, sr2 = torchaudio.load(str(line_path))
        mono = wav.mean(dim=0).numpy().astype(np.float32)
        az = args.azimuth if entry["ear"] == "R" else -args.azimuth
        stereo_chunks.append(apply_binaural(mono, sr2, az))
        mono_chunks.append(mono)

    assert sample_rate is not None
    gap = np.zeros(int(args.gap * sample_rate), dtype=np.float32)
    gap_stereo = np.stack([gap, gap])

    stereo_seq: list[np.ndarray] = []
    mono_seq: list[np.ndarray] = []
    for i, (st, mo) in enumerate(zip(stereo_chunks, mono_chunks)):
        if i > 0:
            stereo_seq.append(gap_stereo)
            mono_seq.append(gap)
        stereo_seq.append(st)
        mono_seq.append(mo)

    final_stereo = np.concatenate(stereo_seq, axis=1)
    final_mono = np.concatenate(mono_seq)

    # ピーク正規化 (音割れ防止): -1dB を上限にする
    peak = float(np.max(np.abs(final_stereo))) if final_stereo.size else 0.0
    if peak > 0.89:
        final_stereo = final_stereo * (0.89 / peak)
    peak_m = float(np.max(np.abs(final_mono))) if final_mono.size else 0.0
    if peak_m > 0.89:
        final_mono = final_mono * (0.89 / peak_m)

    torchaudio.save(
        str(out_dir / "final.wav"),
        torch.from_numpy(final_stereo),
        sample_rate,
    )
    torchaudio.save(
        str(out_dir / "final_mono.wav"),
        torch.from_numpy(final_mono).unsqueeze(0),
        sample_rate,
    )

    manifest = {
        "script": str(script_path),
        "caption": args.caption,
        "seed": args.seed,
        "checkpoint": DEFAULT_CHECKPOINT,
        "azimuth_deg": args.azimuth,
        "gap_sec": args.gap,
        "binaural": "pseudo (ITD + ILD + far-ear lowpass)",
        "lines": [
            {"file": f"lines/{i:02d}_{e['ear']}.wav", "ear": e["ear"], "text": e["text"]}
            for i, e in enumerate(entries, start=1)
        ],
    }
    (out_dir / "manifest.txt").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"完了: {out_dir / 'final.wav'}")


if __name__ == "__main__":
    main()
