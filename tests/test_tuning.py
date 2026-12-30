"""GPU matching, profile portability and CUDA Graph tuning policy."""

import importlib.util
import json
import os
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.kernels.tuning import profile
from irodori_tts.kernels.tuning.generalize import generalize

TORCH = ("torch", ())
CUBLAS = ("cublas", ())
TRITON = ("triton", (64, 4, 3))
CUTE32 = ("cutedsl", (32,))
CUTE64 = ("cutedsl", (64,))
DESKTOP = profile.Device("GeForce RTX 5080", (12, 0), 84)
ENVIRONMENT = {"revision": profile.MIN_PROFILE_REVISION}


class ProfileTests(unittest.TestCase):
    def test_projection_order_depends_on_activation_footprint(self):
        from irodori_tts.kernels.tuning import projection_orders

        props = SimpleNamespace(L2_cache_size=48 << 20)
        with patch.object(torch.cuda, "get_device_properties", return_value=props):
            x = torch.empty(25, 1024, 1024, device="meta", dtype=torch.half)
            self.assertEqual(projection_orders(x[:7], 1280), (0,))
            self.assertEqual(projection_orders(x[:8], 1280), (0, 1))
            self.assertEqual(projection_orders(x[:24], 1280), (1, 0))
            self.assertEqual(projection_orders(x.to(torch.bfloat16), 1280), (1,))
            self.assertEqual(projection_orders(x, 32768), (0,))

    def tearDown(self):
        profile.lookup.cache_clear()
        profile._profiles.cache_clear()

    @contextmanager
    def generated_profile(self, entries, gpu=DESKTOP):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.json"
            doc = generalize(profile.document(gpu, ENVIRONMENT, entries))
            path.write_text(json.dumps(doc))
            profiles = profile.registry(path.parent)
        with (
            patch.object(profile, "identify", return_value=gpu),
            patch.object(profile, "_profiles", return_value=profiles),
        ):
            yield

    def test_projection_ranges_and_compatibility(self):
        def sig(m, half=True):
            return ("gemm", "fp16", m, 1280, 3680, half)

        atomic = ("triton_atomic", (64, 64, 8))
        tile = ("triton", (128, 128))
        with self.generated_profile([(sig(128), atomic), (sig(384), tile), (sig(768), tile)]):
            self.assertEqual(profile.lookup(0, sig(256)), atomic)
            self.assertEqual(profile.lookup(0, sig(257)), tile)
            self.assertEqual(profile.lookup(0, sig(1504)), tile)
            self.assertEqual(profile.lookup(0, sig(160), (TORCH, CUBLAS)), CUBLAS)
            self.assertEqual(profile.lookup(0, sig(640), (TORCH,)), TORCH)
            self.assertIsNone(profile.lookup(0, sig(640, half=False)))
            self.assertIsNone(profile.lookup(0, ("gemm", "fp16", 640, 1280, 1280, True)))

    def test_projection_order_survives_profile_export_and_cache_boundaries(self):
        sig = ("gemm", "fp16", 8192, 1280, 3680, True)
        tile = ("triton", (128, 128))
        row = ("triton", (128, 128, 0))
        column = ("triton", (128, 128, 1))

        def options(orders):
            return profile.projection_options("gemm", (CUBLAS, tile), orders)

        self.assertEqual(options((1, 0)), (CUBLAS, column, row))
        with self.generated_profile([(sig, row)]):
            self.assertEqual(profile.lookup(0, sig, options((1, 0))), row)
            self.assertEqual(profile.lookup(0, sig, options((1,))), column)
            self.assertEqual(profile.lookup(0, sig, options((0,))), tile)
        profile.lookup.cache_clear()
        with self.generated_profile([(sig, tile)]):
            self.assertEqual(profile.lookup(0, sig, options((1, 0))), column)

    def test_mx_ranges_filter_illegal_split(self):
        split = ("cutedsl", (64, 64, 2, 2, 4, 2, 1, 4))

        def sig(m):
            return ("mxfp8", "mxfp8", m, 1280, 3680)

        with self.generated_profile([(sig(64), split), (sig(192), TORCH)]):
            self.assertEqual(profile.lookup(0, sig(48), (split, CUTE64)), split)
            # 96 is closer to 64, but the four-way split is ineligible there.
            self.assertEqual(profile.lookup(0, sig(96), (TORCH, CUTE64)), CUTE64)
            self.assertEqual(profile.lookup(0, sig(320), (TORCH, CUTE64)), TORCH)

    def test_sm10x_profile_falls_back_when_winners_are_unavailable(self):
        gpu = profile.Device("B200", (10, 0), 148)
        mx = ("mxfp8", "mxfp8", 128, 1280, 3680)
        stage3 = ("cutedsl", (3,))
        with self.generated_profile([(mx, TORCH)], gpu):
            self.assertEqual(profile.lookup(0, mx, (stage3,)), stage3)

    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
    def test_sm10x_projection_ranges_respect_launch_boundaries(self):
        from irodori_tts.kernels.f16_dispatcher import _sm10x_options

        gpu = profile.Device("B300 SXM6 AC", (10, 3), 148)
        entries = []
        for op, rows in (("swiglu", (256, 288, 384, 416)), ("qkvg", (384, 416, 640, 672))):
            for m in rows:
                entries.append(((op, "fp16", m, False), _sm10x_options(m, op == "swiglu")[0]))
            entries.append(((op, "fp16", 1280, False), ("sm10x_cute", (256, 6))))

        with self.generated_profile(entries, gpu):
            for op in ("swiglu", "qkvg"):
                # A new bracket must use its own winner, not the previous tile
                # or the cluster fallback, even just one row past the cutoff.
                for m in (128, 129, 256, 257, 384, 385, 640, 641, 896, 897, 1279, 1280):
                    sig = (op, "fp16", m, False)
                    options = _sm10x_options(m, op == "swiglu")
                    expected = options[-1] if m == 1280 else options[0]
                    self.assertEqual(profile.lookup(0, sig, options), expected, sig)
                    self.assertEqual(profile.lookup(0, sig, options[-1:]), options[-1], sig)
            self.assertIsNone(profile.lookup(0, ("qkvg", "bf16", 385, False)))

        profile.lookup.cache_clear()
        with patch.object(profile, "identify", return_value=gpu):
            for op in ("swiglu", "qkvg"):
                for dtype in ("fp16", "bf16"):
                    for m in (128, 257, 272, 385, 400, 641, 656, 897, 1279, 1280):
                        sig = (op, dtype, m, False)
                        options = _sm10x_options(m, op == "swiglu")
                        self.assertIn(profile.lookup(0, sig), options, sig)

    def test_atomic_and_deterministic_gemm_ranges_share_boundaries(self):
        def sig(m):
            return ("gemm", "fp16", m, 1280, 3680, True)

        split = ("triton_split", (64, 64, 4))
        atomic = ("triton_atomic", (64, 64, 8))
        entries = [(sig(128), split), (sig(128), atomic), (sig(384), CUBLAS)]
        with self.generated_profile(entries):
            self.assertEqual(profile.lookup(0, sig(256), (split, CUBLAS)), split)
            self.assertEqual(profile.lookup(0, sig(256), (atomic, split, CUBLAS)), atomic)
            self.assertEqual(profile.lookup(0, sig(257), (atomic, split, CUBLAS)), CUBLAS)

    def test_paged_attention_ranges_preserve_context_batch_and_capacity_exceptions(self):
        def sig(batch, t, length, tokens=None):
            return ("paged_attention", "fp16", batch, t, length, tokens or batch * t, True, True)

        inputs = [
            (sig(1, 128, 192), CUTE64),
            (sig(1, 128, 224), CUTE32),
            (sig(3, 128, 192), TRITON),
            (sig(3, 128, 192, 320), CUTE32),
        ]
        with self.generated_profile(inputs):
            for signature, winner in inputs:
                self.assertEqual(profile.lookup(0, signature), winner)
            self.assertEqual(profile.lookup(0, sig(1, 160, 288), (CUTE32, TRITON)), CUTE32)
            self.assertEqual(profile.lookup(0, sig(3, 160, 256)), TRITON)
            self.assertEqual(profile.lookup(0, sig(2, 160, 256), (TRITON,)), TRITON)
            self.assertIsNone(profile.lookup(0, ("attention", "fp16", 1, 160, 160, 12)))
            self.assertIsNone(profile.lookup(0, (*sig(1, 128, 192)[:-1], False)))

    def test_packed_rms_and_attention_keep_distinct_launches(self):
        rms = ("modulated_rms", "bf16", 384, 1280, True, True)
        attention = ("paged_attention", "bf16", 3, 128, 224, 384, True, False)
        gpu = profile.Device("H200", (9, 0), 132)
        with self.generated_profile([(rms, ("cutedsl", (5,))), (attention, CUTE64)], gpu):
            self.assertEqual(
                profile.lookup(0, ("modulated_rms", "bf16", 512, 1280, True, True)),
                ("cutedsl", (5,)),
            )
            self.assertIsNone(profile.lookup(0, (*rms[:-2], False, False)))
            self.assertEqual(profile.lookup(0, attention), CUTE64)
            self.assertEqual(profile.lookup(0, (*attention[:-3], 320, True, False)), CUTE64)
            self.assertIsNone(profile.lookup(0, (*attention[:-2], False, False)))
            long_clip = (*attention[:3], 768, 864, 2304, True, False)
            self.assertIsNone(profile.lookup(0, long_clip))

    def test_hopper_paged_ranges_keep_capacity_winners_and_launch_groups(self):
        def sig(t, length, tokens):
            return ("paged_attention", "fp16", 8, t, length, tokens, True, False)

        n96, n112, n128 = (("cutedsl", (n,)) for n in (96, 112, 128))
        entries = [
            (sig(128, 192, 1024), n96),
            (sig(128, 224, 1024), n112),
            (sig(384, 480, 3072), n128),
            (sig(768, 864, 6016), n96),
            (sig(768, 864, 6144), CUTE64),
        ]
        with self.generated_profile(entries, profile.Device("H200", (9, 0), 132)):
            for signature, winner in entries:
                self.assertEqual(profile.lookup(0, signature), winner)
            self.assertEqual(profile.lookup(0, sig(96, 128, 768)), n96)
            self.assertEqual(profile.lookup(0, sig(160, 225, 1280)), n112)
            self.assertEqual(profile.lookup(0, sig(736, 832, 5888)), n128)
            self.assertEqual(profile.lookup(0, sig(768, 865, 6080)), n96)
            self.assertEqual(profile.lookup(0, sig(800, 896, 6400)), CUTE64)
            layout = sig(128, 192, 1024)
            self.assertIsNone(profile.lookup(0, (*layout[:2], 4, *layout[3:])))
            self.assertIsNone(profile.lookup(0, (*layout[:-1], True)))
            self.assertIsNone(profile.lookup(0, layout, (TRITON, CUTE32)))

    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
    def test_hopper_swiglu_ranges_follow_eligible_tiles(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        def sig(m):
            return ("swiglu", "bf16", m, False)

        def native(m):
            (tile,) = f16._hopper_glu_shapes(m, True, 0)
            return ("sm90_cute", (*tile, 0))

        gemm = ("gemm", ())
        entries = [(sig(m), native(m)) for m in (128, 192, 256, 288, 384, 512, 640, 768)]
        entries.append((sig(352), gemm))
        with self.generated_profile(entries, profile.Device("H200", (9, 0), 132)):
            for m in (128, 129, 192, 193, 256, 257, 384, 390, 512, 513, 640, 641, 768):
                with self.subTest(m=m):
                    self.assertEqual(profile.lookup(0, sig(m), (native(m), gemm)), native(m))
            self.assertEqual(profile.lookup(0, sig(352), (native(352), gemm)), gemm)
            self.assertIsNone(profile.lookup(0, sig(800)))

    def test_decoder_generalizes_lengths_and_keeps_arithmetic_and_layout(self):
        tile = ("triton", (128, 64, 32))
        with self.generated_profile(
            [
                (("conv", "fp16", 1, 120000, 192, 3, False, False), tile),
                (("decoder_residual", "fp16", 1, 240000, 96, 9, True, True), ("cutedsl", ())),
                (("snake", "fp16", 1500, 768, True), ("cutedsl", (64,))),
            ]
        ):
            self.assertEqual(
                profile.lookup(0, ("conv", "fp16", 2, 139200, 192, 3, False, False)), tile
            )
            for channels, dilation, pointwise, wide in (
                (96, 3, False, False),
                (192, 1, False, False),
                (192, 3, True, False),
                (192, 3, False, True),
            ):
                self.assertIsNone(
                    profile.lookup(
                        0, ("conv", "fp16", 1, 139200, channels, dilation, pointwise, wide)
                    )
                )
            self.assertEqual(
                profile.lookup(0, ("snake", "fp16", 1740, 768, True), (("triton", ()),)),
                ("triton", ()),
            )
            self.assertIsNone(profile.lookup(0, ("snake", "bf16", 1740, 768, True)))
            sig = ("decoder_residual", "fp16", 2, 480000, 96, 9, True, True)
            self.assertEqual(profile.lookup(0, sig), ("cutedsl", ()))
            self.assertEqual(profile.lookup(0, sig, (("conv", ()),)), ("conv", ()))
            self.assertIsNone(profile.lookup(0, (*sig[:-2], False, True)))
            self.assertIsNone(profile.lookup(0, (*sig[:-1], False)))

    def test_cudnn_profile_retains_portable_tiles(self):
        cudnn = ("cudnn", ())
        cases = [
            (("upsample", "bf16", 1, 125, 768, 12, True, False), ("triton", (64, 64))),
            (("conv", "fp16", 1, 240000, 96, 9, False, True), ("triton", (64, 32, 32))),
        ]
        with self.generated_profile([(sig, cudnn) for sig, _ in cases]):
            for sig, tile in cases:
                self.assertEqual(profile.lookup(0, sig, (tile, cudnn)), cudnn)
                self.assertEqual(profile.lookup(0, sig, (tile,)), tile)

    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
    def test_projection_candidates_and_profile_fallback_by_architecture(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        sig = ("qkvg", "fp16", 384, True)
        tma = ("triton_tma", (64, 64, 32, 3, 1, 0))
        with (
            self.generated_profile([(sig, tma)]),
            patch.object(f16, "_cute", return_value=object()),
            patch.object(f16, "find_spec", return_value=object()),
        ):
            for sm in ((8, 0), (8, 9), (9, 0), (10, 0), (11, 0), (12, 0), (12, 1)):
                with (
                    self.subTest(sm=sm),
                    patch.object(torch.cuda, "get_device_capability", return_value=sm),
                ):
                    # Bypass the caches so simulated devices never affect actual launches.
                    dense = f16._cute_gemm_options.__wrapped__(0, 1280, 3680)
                    qkvg = f16._qkvg_options.__wrapped__(0, True)
                    swiglu = f16._swiglu_options.__wrapped__(0, True)
                    specialized = sm[0] == 12
                    self.assertEqual(bool(dense), specialized)
                    self.assertEqual("cutedsl" in dict(qkvg), specialized)
                    for choices in (qkvg, swiglu):
                        self.assertIn(("gemm", ()), choices)
                        self.assertIn("triton", dict(choices))
                        self.assertEqual("triton_tma" in dict(choices), specialized)
                    self.assertEqual("cutedsl_tma" in dict(swiglu), specialized)
                    self.assertEqual(
                        profile.lookup(0, sig, qkvg), tma if specialized else ("gemm", ())
                    )

    def test_device_matching(self):
        sig = ("paged_attention", "fp16", 1, 96, 160, 96, True, True)
        for gpu in (
            DESKTOP,
            profile.Device("GeForce RTX 5080 Laptop GPU", (12, 0), 84),
            profile.Device(DESKTOP.name, (12, 1), 84),
            profile.Device(DESKTOP.name, DESKTOP.sm, 80),
        ):
            with self.subTest(gpu=gpu), patch.object(profile, "identify", return_value=gpu):
                self.assertEqual(profile.lookup(gpu, sig) is not None, gpu == DESKTOP)
                self.assertIsNone(profile.lookup(gpu, sig, (("triton", (128, 8, 3)),)))

    def test_example_profile(self):
        guide = Path(__file__).resolve().parents[1] / "docs" / "tuning.md"
        example = guide.read_text(encoding="utf8").split("```json\n", 1)[1].split("```", 1)[0]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.json"
            path.write_text(example, encoding="utf8")
            gpu, rules = profile.read_profile(path)
        with (
            patch.object(profile, "identify", return_value=gpu),
            patch.object(profile, "_profiles", return_value={gpu: rules}),
        ):
            sig = ("paged_attention", "fp16", 1, 512, 576, 512, True, False)
            self.assertEqual(profile.lookup(0, sig, (TRITON, CUTE32, CUTE64)), CUTE64)
            self.assertEqual(profile.lookup(0, sig, (TRITON, CUTE32)), CUTE32)
            self.assertEqual(profile.lookup(0, sig, (TRITON,)), TRITON)

    def test_unversioned_profile_is_skipped_before_checking_obsolete_rules(self):
        rule = {"when": {"encoder": False}, "backend": "cutedsl", "param": [64]}
        doc = {
            "schema": profile.SCHEMA,
            "device": asdict(DESKTOP),
            "rules": {"attention": [rule]},
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manual.json"
            for extra in ({}, {"environment": {}}):
                path.write_text(json.dumps(doc | extra))
                with self.subTest(extra=extra), self.assertLogs(profile.__name__) as log:
                    self.assertEqual(profile.registry(path.parent), {})
                self.assertIn("missing environment.revision", log.output[0])
                self.assertIn("--tune quick", log.output[0])

    def test_bundled_projection_fallbacks(self):
        for gpu, rules in profile._profiles().items():
            with patch.object(profile, "identify", return_value=gpu):
                profile.lookup.cache_clear()
                for rule in rules.get("gemm", ()):
                    when = rule["when"]
                    m = when.get("m", 128)
                    if isinstance(m, list):
                        m = m[0] or 32
                    sig = ("gemm", when["dtype"], m, when["n"], when["k"], when["fp16_accum"])
                    with self.subTest(gpu=gpu, shape=sig):
                        options = (TORCH, ("triton", (64, 64)))
                        self.assertIn(profile.lookup(0, sig, options), options)

    def test_bundled_profile_without_cute(self):
        with patch.object(profile, "identify", return_value=DESKTOP):
            triton = (("triton", ()),)
            tiles = (("triton", (32, 2, 2)), ("triton", (64, 4, 2)), TRITON)
            for dtype, half in (("fp16", True), ("fp16", False), ("bf16", False)):
                for rows in (64, 128, 384, 768, 1504, 4512):
                    with self.subTest(dtype=dtype, half=half, rows=rows):
                        sig = ("qk", dtype, rows)
                        self.assertIn(profile.lookup(0, sig, triton), triton)
                        attn = ("paged_attention", dtype, 3, rows, rows + 96, 3 * rows, True, half)
                        self.assertIn(profile.lookup(0, attn, tiles), tiles)
                encoder = ("attention", dtype, 1, 192, 192, 12)
                self.assertIn(profile.lookup(0, encoder, tiles), tiles)

    def test_invalid_backend_and_parameters(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            sig = ("gemm", "fp16", 1, 2, 3, True)
            for change in (
                {"use": "blas"},
                {"backend": "cutedsl"},
                {"backend": "triton", "param": [64]},
                {"backend": "triton", "param": [64, False]},
                {"backend": "triton", "param": [64, 64, 2]},
                {"backend": "triton_split", "param": [64, 64, 1]},
                {"param": None},
                {"when": {"fp16_accum": 1}},
            ):
                doc = profile.document(DESKTOP, ENVIRONMENT, [(sig, TORCH)])
                doc["rules"]["gemm"][0].update(change)
                path.write_text(json.dumps(doc))
                with (
                    self.subTest(change=change),
                    self.assertRaisesRegex(ValueError, "Invalid profile"),
                ):
                    profile.read_profile(path)

    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
    def test_hopper_projection_orders_follow_device_l2(self):
        from irodori_tts.kernels import f16_dispatcher as f16

        small, large = torch.device("cuda:98"), torch.device("cuda:99")
        props = {
            small: SimpleNamespace(L2_cache_size=30 << 20),
            large: SimpleNamespace(L2_cache_size=60 << 20),
        }
        for fn in (f16._hopper_orders, f16._hopper_glu_tiles, f16._hopper_qkvg_options):
            fn.cache_clear()
            self.addCleanup(fn.cache_clear)
        with patch.object(torch.cuda, "get_device_properties", side_effect=props.__getitem__):
            for device, rows, orders in (
                (large, 768, (0,)),
                (large, 8191, (0, 1)),
                (small, 8191, (1, 0)),
                (large, 8192, (1, 0)),
                (small, 12288, (1,)),
                (large, 12288, (1, 0)),
                (large, 24575, (1, 0)),
                (large, 24576, (1,)),
            ):
                with self.subTest(device=device, rows=rows):
                    glu = f16._hopper_glu_tiles(device, rows)
                    options = f16._hopper_qkvg_options(device, rows)
                    qkvg = [tile for backend, tile in options if backend == "sm90_cute"]
                    for tiles in (glu, qkvg):
                        self.assertEqual(tuple(dict.fromkeys(t[-1] for t in tiles)), orders)
                    self.assertIn(("gemm", ()), options)

    def test_hopper_projection_traversal_is_part_of_the_winner(self):
        for op in ("qkvg", "swiglu"):
            sig = (op, "bf16", 36032, False)
            row = ("sm90_cute", (128, 128, 3, 0))
            column = ("sm90_cute", (128, 128, 3, 1))
            with self.subTest(op=op), self.generated_profile([(sig, column)]):
                self.assertEqual(profile.lookup(0, sig, (row, column)), column)
                self.assertIsNone(profile.lookup(0, sig, (row,)))
                with self.assertRaisesRegex(ValueError, "column order"):
                    profile.document(DESKTOP, ENVIRONMENT, [(sig, ("sm90_cute", (128, 128, 3, 2)))])

    def test_invalid_and_duplicate_profiles(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            doc = profile.document(
                DESKTOP, ENVIRONMENT, [(("gemm", "fp16", 1, 2, 3, True), CUBLAS)]
            )
            path.write_text(json.dumps(doc))
            (path.parent / "b.json").write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                profile.registry(path.parent)
            for when in ({"typo": 1}, {"m": [2, 1]}, {"m": "100"}, {"dtype": "fp32"}):
                doc["rules"]["gemm"][0]["when"] = when
                path.write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "Invalid profile"):
                    profile.read_profile(path)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.cuda and importlib.util.find_spec("triton"),
    "requires CUDA and Triton",
)
class ProjectionTimingTests(unittest.TestCase):
    def test_projection_and_decoder_timing_reuse_graph_pool(self):
        from irodori_tts.kernels.tuning import autotune

        x = torch.ones(64, 1280, device="cuda")
        make_graph = torch.cuda.CUDAGraph
        graphs = []

        def record_graph():
            graph = make_graph()
            graphs.append(graph)
            return graph

        # Keep captures alive so a released pool cannot be recycled between trials.
        with patch.object(torch.cuda, "CUDAGraph", record_graph):
            for rows, launches in ((64, 8), (8192, 1)):
                calls = []

                def run(n, calls=calls):
                    calls.append(n)
                    return x + n

                autotune._measure(run, 1, rows=rows)
                self.assertEqual(len(calls), 1 + launches)
            autotune._measure(lambda n: x + n, 1, repeats=3)
        self.assertGreaterEqual(len(graphs), 3)
        self.assertEqual(len({graph.pool() for graph in graphs}), 1)

    def test_projection_trial_rotates_weights_when_memory_allows(self):
        from irodori_tts.kernels.tuning.autotune import ProjectionTrial

        weight = torch.randn(128, 1280, device="cuda", dtype=torch.float16)
        trial = ProjectionTrial(lambda _, w: w, weight, 64)
        props = SimpleNamespace(L2_cache_size=weight.nbytes * 2)
        with (
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            patch.object(torch.cuda, "mem_get_info", return_value=(1 << 30, 1 << 30)),
        ):
            first = trial(None)
            copies = [first] + [trial(None) for _ in range(trial.repeats - 1)]
            self.assertGreater(
                len({w.data_ptr() for w in copies}) * weight.nbytes, props.L2_cache_size
            )
            self.assertTrue(all(torch.equal(w, weight) for w in copies))
            self.assertEqual(trial(None).data_ptr(), first.data_ptr())
            scales = torch.arange(512, device="cuda").byte().view(torch.float8_e8m0fnu)
            packed = ProjectionTrial(lambda _, w: w, (weight, scales), 64)
            first = packed(None)
            second = packed(None)
            for orig, a, b in zip((weight, scales), first, second, strict=True):
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
                self.assertEqual(a.dtype, orig.dtype)
                self.assertTrue(torch.equal(orig.view(torch.uint8), b.view(torch.uint8)))
        with patch.object(torch.cuda, "mem_get_info", return_value=(0, 1 << 30)):
            low = ProjectionTrial(lambda _, w: w, weight, 64)
            self.assertIs(low(None), weight)


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton")
class TuningTests(unittest.TestCase):
    def setUp(self):
        from irodori_tts.kernels.tuning import autotune as tuning

        self.tuning = tuning
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                IRODORI_AUTOTUNE="auto",
                IRODORI_TUNING_CACHE=str(self.folder / "db.sqlite3"),
                IRODORI_TUNING_DIR=str(self.folder),
            )
        )
        self.enterContext(patch.object(torch.cuda, "device", return_value=nullcontext()))
        self.capturing = self.enterContext(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        self.measure = self.enterContext(patch.object(tuning, "_measure", side_effect=[4.0, 1.0]))
        self.x = SimpleNamespace(device=torch.device("cuda:99"), dtype=torch.float16)
        props = SimpleNamespace(
            name="NVIDIA Example GPU", major=8, minor=9, multi_processor_count=65
        )
        self.enterContext(patch.object(torch.cuda, "get_device_properties", return_value=props))
        self.signature = ("gemm", 32, 128, 128, True)
        self.reset()
        self.addCleanup(self.reset)

    def reset(self):
        self.tuning._choices.clear()
        for fn in (
            profile.lookup,
            profile._profiles,
            profile.identify,
            self.tuning._mode,
            self.tuning._results,
        ):
            fn.cache_clear()

    def run_kernel(self, options=(TORCH, CUBLAS)):
        return self.tuning.dispatch(self.x, self.signature, options, lambda choice: choice)

    def test_batched_sweep_covers_live_and_padded_cfg_layouts(self):
        from irodori_tts.kernels.tuning.sweep import Sweep

        sweep = Sweep(self.x.device, self.x.dtype, True, (1, 8))
        layouts = list(sweep.paged_layouts())
        # 8 requests at 25 Hz, not 8 independently padded latent sequences.
        self.assertIn((8, 24, 1504, 1500, 36032), layouts)
        self.assertIn((8, 24, 1504, 1504, 36096), layouts)
        self.assertIn((8, 16, 1504, 1500, 24000), layouts)
        self.assertIn((8, 8, 1504, 1500, 12032), layouts)
        self.assertIn((1, 1, 1504, 1500, 1504), layouts)
        self.assertIn((8, 32, 128, 125, 4032), layouts)
        rows = sweep.packed_rows()
        # Each larger output would reserve another block in the graph pool.
        self.assertEqual(rows, sorted(set(rows), reverse=True))
        self.assertIn(8 * 128, rows)
        self.assertTrue({tokens for *_, tokens in layouts}.issubset(sweep.fused_rows()))
        self.assertTrue(sweep.fused_rows().issubset(rows))
        self.assertEqual(len(layouts), len({(b, t, n) for _, b, t, _, n in layouts}))

    def test_invalid_batch_sizes_are_not_exported(self):
        path = self.folder / "invalid.json"
        for args in (
            ["--tune", "quick", "--batch-size", "8", "0"],
            ["--tune", "full", "--batch-size", "-1"],
            ["--batch-size", "8"],
        ):
            with (
                self.subTest(args=args),
                patch("sys.argv", ["tuning", *args, "--export", str(path)]),
                patch("sys.stderr") as stderr,
                self.assertRaises(SystemExit) as error,
            ):
                self.tuning.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("error: --batch-size", stderr.write.call_args.args[0])
            self.assertFalse(path.exists())

    def test_quick_sweep_exports_only_its_workload_even_on_cache_hits(self):
        from irodori_tts.kernels.tuning import mx_sweep, sweep

        # A shared database can hold both measurements from an unrelated model
        # and some results from an interrupted sweep.
        self.run_kernel()
        for mode, module, n, k in (
            ("quick", sweep, 1280, 3680),
            ("mx-quick", mx_sweep, 5376, 768),
        ):
            self.signature = ("gemm", 128, n, k, True)
            self.measure.side_effect = [2.0, 1.0]
            self.run_kernel()
            self.measure.reset_mock()
            os.environ["IRODORI_AUTOTUNE"] = "off"
            path = self.folder / f"{mode}.json"
            with (
                patch.object(
                    module, "run", side_effect=lambda device, full, batches: self.run_kernel()
                ) as run,
                patch.object(torch.version, "cuda", "13.4"),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch(
                    "sys.argv",
                    ["tuning", "--device", "cuda:99", "--tune", mode, "--export", str(path)],
                ),
                patch("builtins.print"),
            ):
                self.tuning.main()
            run.assert_called_once_with(self.x.device, False, (1,))
            self.measure.assert_not_called()
            _, rules = profile.read_profile(path)
            self.assertEqual({r["when"]["n"] for r in rules["gemm"]}, {n})
            self.assertNotIn("m", rules["gemm"][0]["when"])
            self.assertEqual(rules["gemm"][0]["backend"], "cublas")

    def test_cudnn_workspace_exhaustion_keeps_measured_tile(self):
        self.signature = ("conv", 1, 2880000, 96, 9, False, True)
        tile = ("triton", (64, 32, 32))
        self.measure.side_effect = [1.0, torch.cuda.OutOfMemoryError()]
        self.assertEqual(self.run_kernel((tile, ("cudnn", ()))), tile)

    def test_launch_uses_tensor_device_even_on_cache_hits(self):
        stack = [torch.device("cuda:0")]

        @contextmanager
        def select(device):
            stack.append(device)
            try:
                yield
            finally:
                stack.pop()

        with patch.object(torch.cuda, "device", select):
            for options in ((TORCH,), (TORCH, CUBLAS), (TORCH, CUBLAS)):
                launched_on = self.tuning.dispatch(
                    self.x, self.signature, options, lambda _: stack[-1]
                )
                self.assertEqual(launched_on, self.x.device)
                self.assertEqual(stack, [torch.device("cuda:0")])

    def test_cache_capture_and_export(self):
        self.capturing.return_value = True
        self.assertEqual(self.run_kernel(), TORCH)
        self.measure.assert_not_called()
        self.capturing.return_value = False
        self.assertEqual(self.run_kernel(), CUBLAS)
        self.reset()
        self.assertEqual(self.run_kernel(), CUBLAS)
        doc = self.tuning.Results(self.x.device).export()
        self.assertEqual(doc["device"]["name"], "Example GPU")
        (self.folder / "gpu.json").write_text(json.dumps(doc))
        self.reset()
        os.environ["IRODORI_TUNING_CACHE"] = str(self.folder / "new.sqlite3")
        self.assertEqual(self.run_kernel(), CUBLAS)
        self.assertFalse((self.folder / "new.sqlite3").exists())
        self.assertEqual(self.measure.call_count, 2)

    def test_accumulator_and_backend_are_part_of_the_cached_choice(self):
        triton = ("triton", (64, 64))
        self.assertEqual(self.run_kernel((TORCH, triton)), triton)
        self.signature = (*self.signature[:-1], False)
        self.measure.side_effect = [1.0, 2.0]
        self.assertEqual(self.run_kernel((TORCH, triton)), TORCH)
        rules = self.tuning.Results(self.x.device).export()["rules"]["gemm"]
        self.assertEqual(len(rules), 2)
        selected = {r["when"]["fp16_accum"]: (r["backend"], tuple(r["param"])) for r in rules}
        self.assertEqual(selected, {True: triton, False: TORCH})

    def test_dtype_separates_tuning_cache_and_profile_rules(self):
        self.assertEqual(self.run_kernel(), CUBLAS)
        self.x.dtype = torch.bfloat16
        self.measure.side_effect = [1.0, 2.0]
        self.assertEqual(self.run_kernel(), TORCH)
        doc = self.tuning.Results(self.x.device).export()
        (self.folder / "gpu.json").write_text(json.dumps(doc))
        self.reset()
        os.environ["IRODORI_AUTOTUNE"] = "off"
        self.assertEqual(self.run_kernel(), TORCH)
        self.x.dtype = torch.float16
        self.assertEqual(self.run_kernel(), CUBLAS)
        self.assertEqual(self.measure.call_count, 4)

    def test_inplace_tuning_uses_scratch_only_for_trials(self):
        calls = []

        def measure(fn, option):
            fn(option)
            return 1 if option == CUTE64 else 2

        self.measure.side_effect = measure
        for _ in range(2):
            self.tuning.dispatch(
                self.x,
                ("qk", 1125),
                (("triton", ()), CUTE64),
                lambda option: calls.append(("live", option)),
                trial=lambda option: calls.append(("scratch", option)),
            )
        self.assertEqual(
            calls,
            [("scratch", ("triton", ())), ("scratch", CUTE64), ("live", CUTE64), ("live", CUTE64)],
        )

    def test_stale_profile_falls_back_to_autotune_without_affecting_other_gpus(self):
        sig = ("paged_attention", "fp16", 1, 128, 192, 128, True, True)
        self.signature = (sig[0], *sig[2:])
        options = (TRITON, CUTE32, CUTE64)
        other = profile.identify(self.x.device)
        floor = profile.MIN_PROFILE_REVISION
        path = self.folder / "local.json"
        doc = profile.document(DESKTOP, {"revision": floor - 1}, [(sig, TRITON)])
        doc["rules"] = {"obsolete": []}
        path.write_text(json.dumps(doc))
        current = profile.document(other, {"revision": floor}, [(sig, CUTE32)])
        (self.folder / "other.json").write_text(json.dumps(current))

        self.measure.side_effect = [1.0, 2.0, 3.0]
        with (
            patch.object(profile, "identify", return_value=DESKTOP),
            self.assertLogs(profile.__name__, level="WARNING") as log,
        ):
            self.assertEqual(set(profile._profiles()), {other})
            self.assertEqual(self.run_kernel(options), TRITON)
            self.assertEqual(self.measure.call_count, len(options))
            self.assertIsNone(profile.lookup(self.x.device, sig))
        self.assertEqual(profile.lookup(0, sig), CUTE32)
        self.assertEqual(len(log.output), 1)
        self.assertIn(path.name, log.output[0])
        self.assertIn("--tune quick", log.output[0])

    def test_modes_and_candidate_invalidation(self):
        os.environ["IRODORI_AUTOTUNE"] = "off"
        self.assertEqual(self.run_kernel(), TORCH)
        self.measure.assert_not_called()
        self.reset()
        os.environ["IRODORI_AUTOTUNE"] = "on"
        self.assertEqual(self.run_kernel(), CUBLAS)
        self.measure.side_effect = [1.0, 2.0]
        self.assertEqual(self.run_kernel((TORCH, ("triton", (128, 128)))), TORCH)
        self.assertEqual(self.measure.call_count, 4)
