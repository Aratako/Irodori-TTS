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
        def sig(m, version=130800, half=True):
            return ("gemm", "fp16", m, 1280, 3680, version, half)

        atomic = ("triton_atomic", (64, 64, 8))
        lt = ("cublaslt", (67, 13, 18, 36))
        with self.generated_profile([(sig(128), atomic), (sig(384), lt), (sig(768), lt)]):
            self.assertEqual(profile.lookup(0, sig(256)), atomic)
            self.assertEqual(profile.lookup(0, sig(257)), lt)
            self.assertEqual(profile.lookup(0, sig(1504)), lt)
            self.assertEqual(profile.lookup(0, sig(160), (TORCH, CUBLAS)), CUBLAS)
            self.assertEqual(profile.lookup(0, sig(640, version=130900)), CUBLAS)
            self.assertEqual(profile.lookup(0, sig(640), (TORCH,)), TORCH)
            self.assertIsNone(profile.lookup(0, sig(640, half=False)))
            self.assertIsNone(profile.lookup(0, ("gemm", "fp16", 640, 1280, 1280, 130800, True)))

    def test_atomic_and_deterministic_gemm_ranges_share_boundaries(self):
        def sig(m):
            return ("gemm", "fp16", m, 1280, 3680, 130401, True)

        split = ("triton_split", (64, 64, 4))
        for atomic in (("triton_atomic", (64, 64, 8)), ("cublaslt", (67, 13, 18, 36, 4, 1))):
            profile.lookup.cache_clear()
            entries = [(sig(128), split), (sig(128), atomic), (sig(384), CUBLAS)]
            with self.subTest(atomic=atomic), self.generated_profile(entries):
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

    def test_bundled_blas_plans_have_portable_fallbacks(self):
        _, bundled = profile._profiles()
        rules = bundled[DESKTOP]["gemm"]
        plans = [rule for rule in rules if rule["backend"] == "cublaslt"]
        self.assertTrue(plans)
        with patch.object(profile, "identify", return_value=DESKTOP):
            for plan in plans:
                when = plan["when"]
                m = when.get("m", 128)
                if isinstance(m, list):
                    m = m[0] or 32
                sig = ("gemm", when["dtype"], m, when["n"], when["k"], 0, when["fp16_accum"])
                options = (TORCH, ("triton", (64, 64)))
                if when["fp16_accum"]:
                    options += (CUBLAS,)
                with self.subTest(shape=sig):
                    algo = ("cublaslt", tuple(plan["param"]))
                    pinned = (*sig[:-2], when["version"], sig[-1])
                    self.assertEqual(profile.lookup(0, pinned, (algo,)), algo)
                    self.assertIsNone(profile.lookup(0, sig, (algo,)))
                    self.assertIn(profile.lookup(0, sig, options), options)

    def test_split_k_profile_compatibility(self):
        sig = ("gemm", "fp16", 128, 1280, 3680, 130800, True)
        atomic = ("triton_atomic", (64, 128, 8))
        fixed = ("triton_split", (128, 128, 8))
        lt = ("cublaslt", (67, 28, 23, 35, 6, 2))
        doc = profile.document(DESKTOP, {}, [(sig, c) for c in (atomic, fixed, lt)])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "split.json"
            path.write_text(json.dumps(doc), encoding="utf8")
            gpu, rules = profile.read_profile(path)
        with (
            patch.object(profile, "identify", return_value=gpu),
            patch.object(profile, "_profiles", return_value=({gpu: rules}, {})),
        ):
            self.assertEqual(profile.lookup(0, sig, (fixed, atomic, lt)), lt)
            self.assertEqual(profile.lookup(0, sig, (fixed, atomic)), atomic)
            self.assertEqual(profile.lookup(0, sig, (fixed,)), fixed)
        for params in ((67, 28, 23, 35, 1, 2), (67, 28, 23, 35, 4, 0)):
            with self.assertRaises(ValueError):
                profile.document(DESKTOP, {}, [(sig, ("cublaslt", params))])

    def test_export_places_version_specific_plan_before_fallback(self):
        sig = ("gemm", "fp16", 1152, 7360, 1280)
        algo = ("cublaslt", (67, 202, 128, 35))
        doc = profile.document(
            DESKTOP, {}, [((*sig, 0, True), CUBLAS), ((*sig, 130800, True), algo)]
        )
        plan, fallback = doc["rules"]["gemm"]
        self.assertEqual(plan["when"]["version"], 130800)
        self.assertNotIn("version", fallback["when"])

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
            sig = ("gemm", "fp16", 1, 2, 3, 0, True)
            for change in (
                {"use": "blas"},
                {"backend": "cutedsl"},
                {"backend": "triton", "param": [64]},
                {"backend": "triton", "param": [64, False]},
                {"backend": "cublaslt", "param": [67, 202, 128, 35]},
                {"backend": "cublaslt", "param": [1, 2, 3, 4], "when": {"version": 130800}},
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
            doc = profile.document(DESKTOP, {}, [(("gemm", "fp16", 1, 2, 3, 0, True), CUBLAS)])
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
        self.signature = ("gemm", 32, 128, 128, 130800, True)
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
        from irodori_tts.kernels.tuning import sweep

        # A shared database can hold both measurements from an unrelated model
        # and some results from an interrupted sweep.
        self.run_kernel()
        self.signature = ("gemm", 128, 1280, 3680, 130800, True)
        self.measure.side_effect = [2.0, 1.0]
        self.run_kernel()
        self.measure.reset_mock()
        os.environ["IRODORI_AUTOTUNE"] = "off"
        path = self.folder / "sweep.json"
        with (
            patch.object(sweep, "run", side_effect=lambda device, full: self.run_kernel()) as run,
            patch.object(torch.version, "cuda", "13.4"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch(
                "sys.argv",
                ["tuning", "--device", "cuda:99", "--tune", "quick", "--export", str(path)],
            ),
            patch("builtins.print"),
        ):
            self.tuning.main()
        run.assert_called_once_with(self.x.device, False)
        self.measure.assert_not_called()
        _, rules = profile.read_profile(path)
        self.assertEqual({r["when"]["n"] for r in rules["gemm"]}, {1280})
        self.assertNotIn("m", rules["gemm"][0]["when"])
        self.assertEqual(rules["gemm"][0]["backend"], "cublas")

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
        self.assertTrue(all("version" not in r["when"] for r in rules))

    def test_dynamic_gemm_candidates_roundtrip_and_fallback(self):
        from unittest.mock import Mock

        algo = ("cublaslt", (67, 202, 128, 35))
        dynamic = Mock()
        dynamic.candidates.return_value = (algo,)
        dynamic.supports.side_effect = lambda choice: choice == algo

        def run():
            return self.tuning.dispatch(
                self.x, self.signature, (TORCH, CUBLAS), lambda c: c, dynamic=dynamic
            )

        self.capturing.return_value = True
        self.assertEqual(run(), TORCH)
        dynamic.candidates.assert_not_called()
        self.capturing.return_value = False
        self.measure.side_effect = [4.0, 2.0, 1.0]
        self.assertEqual(run(), algo)
        doc = self.tuning.Results(self.x.device).export()
        self.assertEqual(set(doc["rules"]), {"gemm"})
        self.assertEqual(doc["rules"]["gemm"][0]["when"]["version"], 130800)
        (self.folder / "gpu.json").write_text(json.dumps(doc))
        self.reset()
        os.environ["IRODORI_AUTOTUNE"] = "off"
        self.assertEqual(run(), algo)
        self.reset()
        dynamic.supports.side_effect = lambda choice: False
        self.assertEqual(run(), TORCH)
        dynamic.candidates.assert_called_once()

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
