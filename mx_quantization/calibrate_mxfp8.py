"""Fit and evaluate low-bit diffusion projections with FP16 calibration activations."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import save_file

from irodori_tts.inference_runtime import SamplingRequest

from .calibration import calibration_output, calibration_runtime, fingerprint


def mx(x):
    blocks = x.reshape(-1, 32)
    # Scale before dividing to preserve subnormal weight blocks.
    peak = blocks.abs().amax(1, True).clamp_min(2**-14)
    scale = (peak.log2() - 8.807354922).ceil().exp2()
    return ((blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).half() * scale).reshape_as(x)


def projections(model):
    for i, block in enumerate(model.blocks):
        a, m = block.attention, block.mlp
        for j, parts in enumerate(((a.wq, a.wk, a.wv, a.gate), (a.wo,), (m.w1, m.w3), (m.w2,))):
            w = torch.cat([p.weight for p in parts]) if len(parts) > 1 else parts[0].weight
            yield f"{i}.{j}", parts[0], w


def collect(rt, requests):
    samples = {}

    def observer(key):
        def observe(module, args):
            x = args[0].flatten(0, 1)
            indices = torch.arange(48, device=x.device) * len(x) // 48
            samples.setdefault(key, []).append(x[indices])

        return observe

    with ExitStack() as hooks:
        for key, layer, _ in projections(rt.model):
            hooks.enter_context(layer.register_forward_pre_hook(observer(key)))
        for req in requests:
            rt.synthesize(req)
    return {key: torch.cat(rows) for key, rows in samples.items()}


def smooth_mx(w, x):
    # E8M0 block scales can only shift the exponent. A fractional channel
    # scale changes which mantissas are rounded on both sides of the dot product.
    scores = []
    for i in range(12):
        scale = 2 ** (i / 12)
        err_w = (mx(w * scale) / scale - w).norm(dim=0) / w.norm(dim=0).clamp_min(1.0e-5)
        err_x = (mx(x / scale) * scale - x).norm(dim=0) / x.norm(dim=0).clamp_min(1.0e-5)
        scores.append(err_w.square() + err_x.square())
    smooth = (torch.stack(scores).argmin(0).half() / 12).exp2()
    return w * smooth, smooth


def prompts(texts, seed):
    return [
        SamplingRequest(
            text=t,
            seed=seed + i,
            seconds=5,
            style_caption="明るく元気に話す" if i % 2 == 0 else None,
            num_steps=40,
            trim_tail=False,
            rf_cuda_graph=False,
        )
        for i, t in enumerate(texts)
    ]


def error(actual, expected):
    return (actual - expected).norm() / expected.norm().clamp_min(0.001)


def calibration_setup(description, *, allow_decoder=False, recipes=()):
    parser = argparse.ArgumentParser(description=description)
    if recipes:
        parser.add_argument(
            "--recipe",
            choices=("auto", *recipes),
            default="auto",
            help="Force one input transform for ablation or let validation choose per layer.",
        )
    if allow_decoder:
        parser.add_argument(
            "--decoder",
            action="store_true",
            help="Fit only the DACVAE decoder residual convolutions.",
        )
    parser.add_argument("--checkpoint", default="../Irodori-TTS-v5-Small/model.safetensors")
    parser.add_argument("--codec-repo", default="../Semantic-DACVAE-Japanese-32dim/weights.pth")
    parser.add_argument("--output", type=Path, help="Destination for the calibration file")
    parser.add_argument("--ref-wav", help="Condition half the calibration prompts on this audio.")
    args = parser.parse_args()
    torch.manual_seed(322)
    rt = calibration_runtime(args.checkpoint, args.codec_repo)
    requests = prompts(
        [
            "朝、カーテンを開けると、白い雪が静かに降り続いていました。",
            "[playful, teasing]あれ、もう忘れちゃったの？[pause]昨日話したばっかりだよ。",
            "駅を出て右に曲がり、二つ目の信号を渡ってください。",
            "[gentle, reassuring]大丈夫だよ。[soft inhalation]ちょっと休んでから、また始めよう。",
            "九月二十五日の午後三時に、会議室でお会いしましょう。",
            "[excited]すごい！こんなにきれいな景色、初めて見た！",
            "静かな図書館の窓から、小さな公園が見えました。そこには誰もいません。",
            "[soft, tired]今日はちょっと疲れたから、早めに寝ようかな。",
            "こちらのボタンを押すと、画面が切り替わります。",
            "ねえ、週末はどこに行こうか？水族館もいいよね。",
            "緑の丘を越えた先に、小さな港町がありました。",
            "もうすぐ春ですね。桜の花が咲くのを、楽しみにしています。",
        ],
        301,
    )
    for i, req in enumerate(requests):
        requests[i] = replace(
            req, ref_wav=args.ref_wav if i % 4 in (1, 2) else None, seconds=(5, 4, 9, 6)[i % 4]
        )
    return args, rt, (requests[:8], requests[8:10], requests[10:])


@torch.inference_mode()
def main():
    args, rt, splits = calibration_setup(__doc__)
    train = collect(rt, splits[0])
    scales = {key: smooth_mx(w, train[key])[1].cpu() for key, _, w in projections(rt.model)}
    path = calibration_output("model", "mxfp8", args.output)
    save_file(scales, path, metadata={"checkpoint": fingerprint(args.checkpoint)})
    print("Saved", path)


if __name__ == "__main__":
    main()
