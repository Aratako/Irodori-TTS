"""GPU matching, profile portability and CUDA Graph tuning policy."""

import importlib.util
import json
import os
import unittest
from contextlib import contextmanager, nullcontext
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


class ProfileTests(unittest.TestCase):
    def tearDown(self):
        profile.lookup.cache_clear()
        profile._profiles.cache_clear()

    @contextmanager
    def generated_profile(self, entries):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.json"
            doc = generalize(profile.document(DESKTOP, {}, entries))
            path.write_text(json.dumps(doc))
            profiles = profile.registry(path.parent)
        with (
            patch.object(profile, "identify", return_value=DESKTOP),
            patch.object(profile, "_profiles", return_value=(profiles, {})),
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

    def test_mx_ranges_filter_illegal_split(self):
        split = ("cutedsl", (64, 64, 2, 2, 4, 2, 1, 4))

        def sig(m):
            return ("mxfp8", "mxfp8", m, 1280, 3680)

        with self.generated_profile([(sig(64), split), (sig(192), TORCH)]):
            self.assertEqual(profile.lookup(0, sig(48), (split, CUTE64)), split)
            # 96 is closer to 64, but the four-way split is ineligible there.
            self.assertEqual(profile.lookup(0, sig(96), (TORCH, CUTE64)), CUTE64)
            self.assertEqual(profile.lookup(0, sig(320), (TORCH, CUTE64)), TORCH)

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

    def test_attention_ranges_preserve_context_and_batch_exceptions(self):
        def sig(batch, t, length):
            return ("attention", "fp16", batch, t, length, 20, False, True)

        inputs = [
            (sig(1, 128, 192), CUTE64),
            (sig(1, 128, 224), CUTE32),
            (sig(3, 128, 192), TRITON),
        ]
        with self.generated_profile(inputs):
            for signature, winner in inputs:
                self.assertEqual(profile.lookup(0, signature), winner)
            self.assertEqual(profile.lookup(0, sig(1, 160, 288), (CUTE32, TRITON)), CUTE32)
            self.assertEqual(profile.lookup(0, sig(3, 160, 256)), TRITON)
            self.assertEqual(profile.lookup(0, sig(2, 160, 256), (TRITON,)), TRITON)
            self.assertIsNone(
                profile.lookup(0, ("attention", "fp16", 1, 160, 160, 12, True, False))
            )

    def test_decoder_generalizes_lengths_and_keeps_arithmetic_and_layout(self):
        tile = ("triton", (128, 64, 32))
        with self.generated_profile(
            [
                (("conv", "fp16", 1, 120000, 192, 3, False, False), tile),
                (("decoder_residual", "fp16", 1, 240000, 96, 9, True), ("cutedsl", ())),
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
            sig = ("decoder_residual", "fp16", 2, 480000, 96, 9, True)
            self.assertEqual(profile.lookup(0, sig), ("cutedsl", ()))
            self.assertEqual(profile.lookup(0, sig, (("conv", ()),)), ("conv", ()))
            self.assertIsNone(profile.lookup(0, (*sig[:-1], False)))

    def test_cudnn_profile_retains_portable_tiles(self):
        cudnn = ("cudnn", ())
        cases = [
            (("upsample", "bf16", 1, 125, 768, 12, True), ("triton", (64, 64))),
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
        sig = ("attention", "fp16", 1, 75, 75, 20, False, True)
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
            patch.object(profile, "_profiles", return_value=({gpu: rules}, {})),
        ):
            sig = ("attention", "fp16", 1, 512, 576, 20, False, False)
            self.assertEqual(profile.lookup(0, sig, (TRITON, CUTE32, CUTE64)), CUTE64)
            self.assertEqual(profile.lookup(0, sig, (TRITON, CUTE32)), CUTE32)
            self.assertEqual(profile.lookup(0, sig, (TRITON,)), TRITON)

    def test_bundled_projection_fallbacks(self):
        _, bundled = profile._profiles()
        for gpu, rules in bundled.items():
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
                        attn = ("attention", dtype, 3, rows, rows + 96, 20, False, half)
                        self.assertIn(profile.lookup(0, attn, tiles), tiles)
                encoder = ("attention", dtype, 1, 192, 192, 12, True, False)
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
                {"backend": "triton_split", "param": [64, 64, 1]},
                {"param": None},
                {"when": {"fp16_accum": 1}},
            ):
                doc = profile.document(DESKTOP, {}, [(sig, TORCH)])
                doc["rules"]["gemm"][0].update(change)
                path.write_text(json.dumps(doc))
                with (
                    self.subTest(change=change),
                    self.assertRaisesRegex(ValueError, "Invalid profile"),
                ):
                    profile.read_profile(path)

    def test_invalid_and_duplicate_profiles(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            doc = profile.document(DESKTOP, {}, [(("gemm", "fp16", 1, 2, 3, True), CUBLAS)])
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
    def test_projection_timing_reuses_graph_pool(self):
        from irodori_tts.kernels.tuning import autotune

        x = torch.ones(64, 1280, device="cuda")
        make_graph = torch.cuda.CUDAGraph
        graphs = []

        def record_graph():
            graph = make_graph()
            graphs.append(graph)
            return graph

        # Keep both captures alive so a released pool cannot be recycled between trials.
        with patch.object(torch.cuda, "CUDAGraph", record_graph):
            for option in (1, 2):
                autotune._measure(lambda n: x + n, option, projection=True)
        self.assertGreaterEqual(len(graphs), 2)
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
                    module, "run", side_effect=lambda device, full: self.run_kernel()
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
            run.assert_called_once_with(self.x.device, False)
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
