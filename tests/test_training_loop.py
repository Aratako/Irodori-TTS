"""The training loop: train/eval modes of frozen modules and the loader position stored in
checkpoints.
"""

import unittest

import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from irodori_tts.config import TrainConfig
from irodori_tts.lora import apply_lora
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.data import CudaPrefetchLoader, collect_dataloader_state
from irodori_tts.training.freezing import apply_train_mode_freeze
from irodori_tts.training.step import StepContext
from irodori_tts.training.validation import run_validation
from tests.support import batch, tiny_config, tiny_model


class TrainModeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_frozen_modules_stay_in_eval_mode_through_training_and_validation(self):
        def modes(model):
            return {name: module.training for name, module in model.named_children()}

        dit = {"cond_module", "delta_cond_module", "in_proj", "blocks", "out_norm", "out_proj"}
        teacher = TextToLatentRFDiT(tiny_config()).eval()
        for train_mode, model, trained in (
            ("duration_only", tiny_model(use_duration_predictor=True), {"duration_predictor"}),
            (
                "meanflow_distill",
                TextToLatentRFDiT(tiny_config(flow_parameterization="meanflow")),
                dit,
            ),
        ):
            with self.subTest(train_mode=train_mode):
                cfg = TrainConfig(
                    train_mode=train_mode, teacher_steps=1, meanflow_cfg_tag_scale=3.0
                )
                apply_train_mode_freeze(model, cfg)
                model.train()
                expected = {name: name in trained for name in modes(model)}
                self.assertEqual(modes(model), expected)
                self.assertTrue(any(expected.values()) and not all(expected.values()))
                run_validation(
                    model,
                    [batch()],
                    StepContext(
                        train_cfg=cfg,
                        device=torch.device("cpu"),
                        use_bf16=False,
                        use_duration_predictor=train_mode == "duration_only",
                        teacher=teacher if train_mode == "meanflow_distill" else None,
                    ),
                    distributed=False,
                )
                # Validation returns the model to training mode, frozen modules excluded.
                self.assertTrue(model.training)
                self.assertEqual(modes(model), expected)
        # Plain RF training, and Speaker Inversion on top of it, keep every module in
        # training mode.
        model = tiny_model()
        self.assertIsNone(apply_train_mode_freeze(model, TrainConfig()))
        self.assertTrue(all(modes(model.train()).values()))
        # The mode reaches the model through a PEFT wrapper.
        wrapped = apply_lora(tiny_model(), TrainConfig(lora_enabled=True, lora_r=2))
        wrapped.set_train_mode("duration_only")
        self.assertEqual(wrapped.base_model.model._train_mode, "duration_only")
        self.assertNotIn("_train_mode", vars(wrapped))


class LoaderStateTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_prefetch_loader_state_resumes_at_the_next_untrained_batch(self):
        rows = [{"id": torch.tensor(i)} for i in range(9)]

        def make_loader(workers):
            return StatefulDataLoader(
                rows,
                batch_size=2,
                shuffle=True,
                num_workers=workers,
                generator=torch.Generator().manual_seed(42),
                persistent_workers=workers > 0,
            )

        for workers in (0, 2):
            batches = CudaPrefetchLoader(make_loader(workers), torch.device("cuda"))
            sequence = []
            checkpoints = []
            for prefetched in batches:
                sequence.append(prefetched["id"].tolist())
                state = collect_dataloader_state(batches, distributed=False, rank=0, world_size=1)
                checkpoints.append(state["rank_states"][0])
            for consumed in (1, len(sequence) - 1, len(sequence)):
                with self.subTest(workers=workers, consumed=consumed):
                    resumed = make_loader(workers)
                    resumed.load_state_dict(checkpoints[consumed - 1])
                    remaining = [
                        b["id"].tolist() for b in CudaPrefetchLoader(resumed, torch.device("cuda"))
                    ]
                    self.assertEqual(remaining, sequence[consumed:])
