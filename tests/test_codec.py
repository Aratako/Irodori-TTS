"""The codec: DACVAE weights and fast-decoder weights load as the same kind of object."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from irodori_tts.codec import FAST_DECODER_FORMAT, DACVAECodec
from irodori_tts.devices import supports_triton_kernels
from irodori_tts.lfm_decoder import LFMDecoder

try:
    from dacvae import DACVAE
except ImportError:  # pragma: no cover
    DACVAE = None

# 800 Hz audio, 8 samples per frame; the decoder writes 400 Hz audio, 4 samples per frame.
DACVAE_KWARGS = {
    "encoder_dim": 4,
    "encoder_rates": [2, 4],
    "latent_dim": 16,
    "decoder_dim": 16,
    "decoder_rates": [4, 2],
    "n_codebooks": 2,
    "codebook_size": 8,
    "codebook_dim": 8,
    "sample_rate": 800,
}
DECODER_CONFIG = {
    "latent_dim": 8,
    "dim": 16,
    "num_layers": 3,
    "attention_layers": [1],
    "num_heads": 2,
    "num_kv_heads": 1,
    "window": 2,
    "kernel_size": 3,
    "upsample": 2,
    "n_fft": 8,
    "hop_length": 2,
    "sample_rate": 400,
    "output_gain": 0.5,
}


def tiny_decoder(**changes):
    torch.manual_seed(0)
    decoder = LFMDecoder(**{**DECODER_CONFIG, **changes}).eval()
    for parameter in decoder.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    return decoder


class LFMDecoderTests(unittest.TestCase):
    @torch.no_grad()
    def test_right_padding_cannot_change_attention_convolutions_or_last_samples(self):
        decoder = tiny_decoder().double()
        lengths = torch.tensor([1, 7, 19, 4])
        latent = torch.randn(4, 8, 19, dtype=torch.float64)
        # Nonzero padding makes leakage into a short row's last window visible.
        padded = decoder.decode_frames(latent, lengths=lengths)
        self.assertTrue(torch.isfinite(padded).all())
        for row, length in enumerate(lengths.tolist()):
            expected = decoder(latent[row : row + 1, :, :length])
            samples = length * decoder.samples_per_frame
            torch.testing.assert_close(
                padded[row : row + 1, :, :samples], expected, atol=1e-10, rtol=0
            )

    @torch.no_grad()
    def test_chunked_decoding_equals_one_pass(self):
        decoder = tiny_decoder().double()
        latent = torch.randn(2, 8, 41, dtype=torch.float64)
        whole = decoder.decode_frames(latent)
        self.assertEqual(whole.shape, (2, 1, 41 * decoder.samples_per_frame))
        for chunk_frames in (5, 16, 40):
            with self.subTest(chunk_frames=chunk_frames):
                torch.testing.assert_close(decoder(latent, chunk_frames), whole, atol=1e-10, rtol=0)
        torch.testing.assert_close(decoder(latent, 41), whole, atol=0, rtol=0)

    @torch.no_grad()
    def test_output_is_local_and_scaled_by_the_gain(self):
        decoder, unit = tiny_decoder().double(), tiny_decoder(output_gain=1.0).double()
        latent = torch.randn(1, 8, 30, dtype=torch.float64)
        torch.testing.assert_close(decoder(latent), 0.5 * unit(latent))
        # A frame changes the audio only within the receptive field around it.
        changed = latent.clone()
        changed[..., 15] += 1.0
        differs = (decoder(latent) != decoder(changed))[0, 0].nonzero().flatten()
        reach = decoder.receptive_field * decoder.samples_per_frame
        self.assertGreaterEqual(int(differs.min()), 15 * decoder.samples_per_frame - reach)
        self.assertLess(int(differs.max()), 16 * decoder.samples_per_frame + reach)

    @torch.no_grad()
    def test_reduced_precision_layers_give_float32_audio(self):
        decoder = tiny_decoder().to(torch.bfloat16)
        audio = decoder(torch.randn(1, 8, 6, dtype=torch.bfloat16))
        self.assertEqual((audio.dtype, audio.shape), (torch.float32, (1, 1, 24)))
        self.assertTrue(torch.isfinite(audio).all())


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda
    and torch.cuda.get_device_capability()[0] == 10
    and importlib.util.find_spec("cutlass")
    and importlib.util.find_spec("tvm_ffi"),
    "requires SM10x and CuTe DSL",
)
class BlackwellCodecTests(unittest.TestCase):
    @unittest.skipIf(DACVAE is None, "dacvae is not installed")
    @torch.inference_mode()
    def test_decoder_stage_replay_with_dense_and_mx_residuals(self):
        from dacvae.model.dacvae import DecoderBlock

        from irodori_tts.dacvae_f16 import Snake, prepare_codec
        from irodori_tts.devices import has_mx_cute
        from tests.test_kernels import capture

        cases = [(torch.float16, False), (torch.bfloat16, False)]
        if has_mx_cute():
            cases.append((torch.float16, True))
        for dtype, mx in cases:
            with self.subTest(dtype=dtype, mx=mx), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(31)
                model = torch.nn.Module()
                model.decoder = torch.nn.Sequential(
                    DecoderBlock(384, 192, 8), DecoderBlock(192, 96, 2)
                )
                prepare_codec(model)
                for layer in model.modules():
                    if isinstance(layer, Snake):
                        layer.alpha.uniform_(0.1, 2.0)
                model.to(dtype=dtype)
                if mx:
                    # Packed residuals retain dense upsamplers in both stages.
                    from irodori_tts.kernels.tuning.mx_sweep import MXSweep
                    from irodori_tts.mx_weights import decoder_layers, load_decoder
                    from irodori_tts.packed_weights import PREFIX

                    sweep = MXSweep("cpu", dtype, False)
                    state = {}
                    for name, layer in decoder_layers(model.decoder):
                        p = sweep.layer(layer.channels, layer.taps, layer.kwargs["dilation"][1])
                        key = PREFIX + name + "."
                        state[key + "smooth"] = p.smooth
                        state[key + "codes"] = p.mx_data.view(torch.uint8)
                        state[key + "scales"] = p.mx_scale
                        state[key + "mean"] = p.mean_weight
                    load_decoder(model, state)
                stages = model.decoder.cuda()
                # Shorter than Hopper's 192-channel cutoff; partial final tiles
                # in both stages and a silent neighbor after capture.
                x = torch.randn(2, 257, 384, dtype=dtype).cuda().transpose(1, 2)
                graph, actual = capture(stages, (x,), torch.cuda.Stream())
                x[0].neg_()
                x[1].zero_()
                original = x.clone()
                graph.replay()
                first = actual.clone()
                graph.replay()
                self.assertTrue(torch.equal(first, actual))
                self.assertTrue(torch.equal(x, original))

                expected = original
                for stage in stages:
                    for index in (0, 1, 4, 5, 8):
                        expected = stage.block[index](expected)
                tol = 2 * torch.finfo(dtype).eps
                torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
                del graph, actual

    @torch.inference_mode()
    def test_decoder_halo_and_residual_graph_replay(self):
        from irodori_tts.kernels.cutedsl.sm10x.codec import conv

        rng = torch.Generator(device="cuda").manual_seed(91)
        cases = (
            (384, 3, torch.float16),
            (192, 9, torch.float16),
            (192, 3, torch.bfloat16),
            (96, 1, torch.bfloat16),
        )
        for c, d, dtype in cases:
            with self.subTest(channels=c, dilation=d, dtype=dtype):
                opts = {"device": "cuda", "dtype": dtype, "generator": rng}
                x = torch.randn(2, 257, c, **opts).transpose(1, 2)
                w = torch.randn(c, 1, 7, c, **opts).permute(0, 3, 1, 2) * 0.01
                bias = torch.randn(c, **opts) * 0.1
                alpha = torch.rand(c, **opts) + 0.5
                tile = (256, 96, 96) if c == 96 else (256, 192, 64)
                y = torch.empty_like(x.transpose(1, 2))
                args = (x, w, bias, alpha, d, y, tile)
                if c != 384:
                    proj = torch.randn(c, c, 1, 1, **opts) * 0.03
                    pbias = torch.randn(c, **opts) * 0.1
                    shortcut = torch.randn(2, 257, c, **opts).transpose(1, 2)
                    skip = shortcut.clone()
                    post = torch.rand(c, **opts) + 0.5 if d != 9 else None
                    args += (proj, pbias, skip, post)

                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    conv(*args)
                    with torch.cuda.graph(graph, stream=stream):
                        conv(*args)
                torch.cuda.current_stream().wait_stream(stream)

                # A single valid sample in the final cluster and a silent
                # neighbouring clip expose leaks through either halo edge.
                x[1].zero_()
                for iteration in range(2):
                    if c != 384:
                        skip.copy_(shortcut)
                    y.fill_(torch.nan)
                    graph.replay()
                    if iteration == 0:
                        first = y.clone()
                    else:
                        self.assertTrue(torch.equal(first, y))

                h = torch.nn.functional.conv2d(
                    x.unsqueeze(2), w, padding=(0, 3 * d), dilation=(1, d)
                ).squeeze(2)
                v = (h + bias[:, None]).float()
                a = alpha[:, None].float()
                ref = (v + (a * v).sin().square() / a).to(dtype)
                tol = 2 * torch.finfo(dtype).eps
                if c == 384:
                    torch.testing.assert_close(y.transpose(1, 2), ref, rtol=tol, atol=tol)
                    # Two output panels read different halves of the shortcut.
                    proj = torch.randn(c, c, 1, 1, **opts) * 0.03
                    skip = torch.randn(2, 257, c, **opts).transpose(1, 2)
                    conv(x, proj, bias, None, 1, y, tile, skip=skip)
                    h = torch.nn.functional.conv2d(x.unsqueeze(2), proj).squeeze(2)
                    ref = h + bias[:, None] + skip
                else:
                    h = torch.nn.functional.conv2d(ref.unsqueeze(2), proj).squeeze(2)
                    ref = h + pbias[:, None] + shortcut
                    if post is not None:
                        torch.testing.assert_close(skip, ref, rtol=tol, atol=tol)
                        v, a = ref.float(), post[:, None].float()
                        ref = (v + (a * v).sin().square() / a).to(dtype)
                    else:
                        self.assertTrue(torch.equal(shortcut, skip))
                torch.testing.assert_close(y.transpose(1, 2), ref, rtol=tol, atol=tol)


@unittest.skipIf(DACVAE is None, "dacvae is not installed")
class FastDecoderCodecTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dacvae = DACVAE(**DACVAE_KWARGS).eval()
        self.decoder = tiny_decoder()
        encoder_state = {
            name: value
            for name, value in self.dacvae.state_dict().items()
            if name.startswith(("encoder.", "quantizer.in_proj."))
        }
        self.payload = {
            "format": FAST_DECODER_FORMAT,
            "version": 1,
            "encoder": {"kwargs": DACVAE_KWARGS, "state_dict": encoder_state},
            "decoder": {
                "type": "lfm",
                "config": DECODER_CONFIG,
                "state_dict": self.decoder.state_dict(),
            },
        }

    def load(self, payload, **options):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pth"
            torch.save(payload, path)
            return DACVAECodec.load(str(path), device="cpu", **options)

    @torch.no_grad()
    def test_fast_decoder_file_keeps_the_encoder_and_decodes_at_its_own_rate(self):
        codec = self.load(self.payload, normalize_db=None)
        self.assertEqual((codec.sample_rate, codec.model.hop_length), (800, 8))
        self.assertEqual((codec.decode_sample_rate, codec.decode_hop_length), (400, 4))
        self.assertEqual(codec.latent_dim, 8)
        wav = torch.randn(1, 1, 80)
        latent = codec.encode_waveform(wav, sample_rate=800)
        self.dacvae.quantizer.eval()
        mean = self.dacvae.quantizer.in_proj(self.dacvae.encoder(wav)).chunk(2, dim=1)[0]
        torch.testing.assert_close(latent, mean.transpose(1, 2))
        audio = codec.decode_latent(latent)
        self.assertEqual(audio.shape, (1, 1, 40))
        torch.testing.assert_close(audio, self.decoder(latent.transpose(1, 2)))
        # No weights of the DACVAE decoder are kept.
        self.assertIsInstance(codec.model.decoder, LFMDecoder)
        self.assertIsInstance(codec.model.quantizer.out_proj, torch.nn.Identity)

    @torch.no_grad()
    def test_fast_decoder_stays_in_float32_in_a_reduced_precision_codec(self):
        codec = self.load(self.payload, dtype=torch.bfloat16)
        self.assertEqual(codec.dtype, torch.bfloat16)
        self.assertEqual(next(codec.model.encoder.parameters()).dtype, torch.bfloat16)
        self.assertEqual({p.dtype for p in codec.model.decoder.parameters()}, {torch.float32})
        latent = torch.randn(1, 6, 8)
        torch.testing.assert_close(
            codec.decode_latent(latent), self.decoder(latent.transpose(1, 2))
        )

    @torch.no_grad()
    def test_packed_dacvae_roundtrip(self):
        from pack_weights import export_codec

        device = torch.device("cuda")
        if not torch.cuda.is_available() or not supports_triton_kernels(device):
            self.skipTest("Packed DACVAE requires CUDA and Triton")
        current = torch.cuda.current_device()
        for index in range(torch.cuda.device_count()):
            other = torch.device("cuda", index)
            if index != current and supports_triton_kernels(other):
                device = other
                break
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "weights.pth"
            metadata = {"kwargs": DACVAE_KWARGS}
            torch.save({"state_dict": self.dacvae.state_dict(), "metadata": metadata}, source)
            for precision, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
                with self.subTest(precision=precision):
                    path = Path(tmp) / f"{precision}.safetensors"
                    export_codec(source, path, precision, device)
                    original = DACVAECodec.load(str(source), device=str(device), dtype=dtype)
                    packed = DACVAECodec.load(str(path), device=str(device), dtype=dtype)
                    self.assertEqual(torch.cuda.current_device(), current)
                    self.assertEqual(packed.dtype, dtype)
                    torch.testing.assert_close(
                        packed.model.state_dict(), original.model.state_dict(), rtol=0, atol=0
                    )
                    with self.assertRaisesRegex(ValueError, f"--codec-precision {precision}"):
                        DACVAECodec.load(str(path), device=str(device), dtype=torch.float32)

    @torch.no_grad()
    def test_dacvae_file_loads_as_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pth"
            metadata = {"kwargs": DACVAE_KWARGS}
            torch.save({"state_dict": self.dacvae.state_dict(), "metadata": metadata}, path)
            codec = DACVAECodec.load(str(path), device="cpu")
        self.assertEqual((codec.sample_rate, codec.decode_sample_rate), (800, 800))
        self.assertEqual((codec.model.hop_length, codec.decode_hop_length), (8, 8))
        self.assertEqual(codec.decode_latent(torch.randn(1, 5, 8)).shape, (1, 1, 40))

    def test_files_this_version_cannot_read_are_refused(self):
        for change in ({"version": 2}, {"decoder": {**self.payload["decoder"], "type": "other"}}):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "update Irodori-TTS"):
                self.load({**self.payload, **change})
        state = dict(self.payload["encoder"]["state_dict"])
        state.pop(next(iter(state)))
        broken = {**self.payload, "encoder": {"kwargs": DACVAE_KWARGS, "state_dict": state}}
        with self.assertRaisesRegex(ValueError, "does not match its encoder"):
            self.load(broken)
        # The decoder must keep the encoder's frame rate.
        fast = {**self.payload["decoder"], "config": {**DECODER_CONFIG, "sample_rate": 800}}
        with self.assertRaisesRegex(ValueError, "frame rate"):
            self.load({**self.payload, "decoder": fast})

    def test_codec_built_without_decode_fields_uses_the_encoder_values(self):
        codec = DACVAECodec(
            model=self.dacvae,
            sample_rate=800,
            latent_dim=8,
            device=torch.device("cpu"),
            dtype=torch.float32,
            deterministic_encode=True,
            deterministic_decode=True,
            normalize_db=None,
        )
        self.assertEqual((codec.decode_sample_rate, codec.decode_hop_length), (800, 8))


if __name__ == "__main__":
    unittest.main()
