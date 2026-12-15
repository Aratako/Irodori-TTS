"""MeanFlow distillation: the guided teacher target, the student's loss, voice caption support."""

import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.checkpoint import meanflow_supports_voice_caption
from irodori_tts.config import TrainConfig
from irodori_tts.guidance import CfgGuidance
from irodori_tts.initialization import initialize
from irodori_tts.meanflow import compute_teacher_meanflow_target
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.training.checkpoint_init import load_run_base
from irodori_tts.training.cli import RunConfig
from irodori_tts.training.freezing import freeze_for_duration_only, freeze_for_meanflow
from irodori_tts.training.losses import compute_meanflow_distillation_loss
from irodori_tts.training.step import StepContext
from irodori_tts.training.validation import run_validation
from tests.support import (
    batch,
    make_nonzero,
    save_base,
    save_v41_checkpoint,
    tiny_config,
    tiny_model,
)


class MeanFlowTeacherTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_teacher_target_preserves_small_euler_updates(self):
        teacher = tiny_model().eval().requires_grad_(False)
        b = batch()
        conditions = teacher.encode_conditions(b)
        mask = b["latent_mask"]
        t = torch.tensor([0.8, 0.5])
        r = t - torch.tensor([1e-6, 0.2])
        velocity = torch.tensor([1.0, -2.0, 0.25, -0.5])
        guidance = CfgGuidance(
            scale_text=0, scale_speaker=0, scale_voice=0, scale_style=0, scale_tag=0
        )

        def constant_velocity(x, *args, **kwargs):
            self.assertFalse(torch.is_autocast_enabled("cpu"))
            return velocity.expand_as(x)

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            x = torch.ones_like(b["latent"], dtype=dtype, requires_grad=True)
            original = x.detach().clone()
            for steps in (1, 40):
                for autocast in (False, True):
                    with (
                        self.subTest(dtype=dtype, steps=steps, autocast=autocast),
                        torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast),
                        patch.object(teacher, "velocity", side_effect=constant_velocity) as forward,
                    ):
                        result = compute_teacher_meanflow_target(
                            teacher=teacher,
                            x_t=x,
                            t=t,
                            r=r,
                            conditions=conditions,
                            latent_mask=mask,
                            guidance=guidance,
                            untagged_tokens=None,
                            teacher_steps=steps,
                        )
                        expected = velocity.expand_as(result) * mask[..., None]
                        torch.testing.assert_close(result, expected, rtol=2e-6, atol=2e-6)
                        self.assertEqual(result.dtype, torch.float32)
                        self.assertFalse(result.requires_grad)
                        self.assertEqual(forward.call_count, steps)
                        torch.testing.assert_close(x, original, rtol=0, atol=0)

    def test_teacher_target_matches_time_varying_euler_average(self):
        teacher = tiny_model().eval().requires_grad_(False)
        b = batch()
        conditions = teacher.encode_conditions(b)
        t = torch.tensor([0.8, 0.6])
        r = t - torch.tensor([1e-6, 0.5])
        guidance = CfgGuidance(
            scale_text=0, scale_speaker=0, scale_voice=0, scale_style=0, scale_tag=0
        )

        def time_velocity(x, tau, *args, **kwargs):
            return tau[:, None, None].expand_as(x)

        for steps in (1, 7, 40):
            with (
                self.subTest(steps=steps),
                patch.object(teacher, "velocity", side_effect=time_velocity),
            ):
                result = compute_teacher_meanflow_target(
                    teacher=teacher,
                    x_t=torch.ones_like(b["latent"]),
                    t=t,
                    r=r,
                    conditions=conditions,
                    latent_mask=b["latent_mask"],
                    guidance=guidance,
                    untagged_tokens=None,
                    teacher_steps=steps,
                )
                average = t - (t - r) * (steps - 1) / (2 * steps)
                expected = average[:, None, None] * b["latent_mask"][..., None]
                torch.testing.assert_close(result, expected.expand_as(result), rtol=2e-6, atol=2e-6)

    @torch.no_grad()
    def test_teacher_per_condition_cfg_intervals(self):
        teacher = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(teacher)
        b = batch()
        c = teacher.encode_conditions(b)
        x, mask = b["latent"], b["latent_mask"]
        t = torch.tensor([0.6, 0.9])  # row 0: text interval only; row 1: every interval
        ids = torch.randint(1, 30, (2, 8))
        plain_mask = torch.ones_like(ids, dtype=torch.bool)
        plain = replace(c, text=teacher.encode_text(ids, plain_mask), text_mask=plain_mask)

        def velocity(conditions):
            return teacher.velocity(x, t, conditions, mask)

        full, null, untagged = velocity(c), velocity(c.drop("text")), velocity(plain)
        diff = {name: full - velocity(c.drop(name)) for name in ("speaker", "voice", "style")}
        text = 3.0
        late = torch.tensor([0.0, 1.0])[:, None, None]
        # A tag scale equal to the text scale: tags follow text inside their interval.
        for tag, weak_start in ((5.0, 0.7), (text, 0.7), (5.0, 0.5)):
            tag_value = tag
            weak = late if weak_start == 0.7 else torch.ones_like(late)
            expected = (
                full
                + text * (full - null)
                + 5 * diff["speaker"]
                + weak * (3 * diff["voice"] + 5 * diff["style"])
                + (weak * tag_value - text) * (full - untagged)
            ) * mask[..., None]
            for chunk, branches, fuse in ((1, 1, False), (2, 5, True), (2, 5, False)):
                with self.subTest(tag=tag, start=weak_start, chunk=chunk, fuse=fuse):
                    result = compute_teacher_meanflow_target(
                        teacher=teacher,
                        x_t=x,
                        t=t,
                        r=t - 0.05,
                        conditions=c,
                        latent_mask=mask,
                        teacher_steps=1,
                        untagged_tokens=(ids, plain_mask),
                        sample_chunk_size=chunk,
                        branch_batch_size=branches,
                        fuse_base_branch=fuse,
                        guidance=CfgGuidance(
                            scale_text=text,
                            scale_tag=tag,
                            min_t_voice=weak_start,
                            min_t_style=weak_start,
                            min_t_tag=weak_start,
                        ),
                    )
                    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)

    def test_teacher_tag_guidance_matches_separate_velocities(self):
        teacher = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(teacher)
        b = batch()
        c = teacher.encode_conditions(b)
        x, mask = b["latent"], b["latent_mask"]
        t = torch.tensor([0.8, 0.9])
        args = {
            "teacher": teacher,
            "x_t": x,
            "t": t,
            "r": t - 0.5,
            "conditions": c,
            "latent_mask": mask,
            "teacher_steps": 1,
        }
        ids = torch.randint(1, 30, (2, 8))  # Stripping can increase token count.
        plain_mask = torch.ones_like(ids, dtype=torch.bool)
        plain_mask[0] = False
        plain = replace(c, text=teacher.encode_text(ids, plain_mask), text_mask=plain_mask)
        full = teacher.velocity(x, t, c, mask)
        null = teacher.velocity(x, t, c.drop("text"), mask)
        untagged = teacher.velocity(x, t, plain, mask)
        untagged[0] = full[0]
        other_cfg = sum(
            scale * (full - teacher.velocity(x, t, c.drop(name), mask))
            for name, scale in (("speaker", 5), ("voice", 3), ("style", 5))
        )
        for text, tag in ((3, 5), (3, 0), (0, 5)):
            expected = (
                full + other_cfg + text * (untagged - null) + tag * (full - untagged)
            ) * mask[..., None]
            for chunk, branches, fuse in ((1, 1, False), (2, 4, True), (2, 5, True), (2, 5, False)):
                with self.subTest(text=text, tag=tag, chunk=chunk, branches=branches, fuse=fuse):
                    result = compute_teacher_meanflow_target(
                        **args,
                        untagged_tokens=(ids, plain_mask),
                        sample_chunk_size=chunk,
                        branch_batch_size=branches,
                        fuse_base_branch=fuse,
                        guidance=CfgGuidance(scale_text=text, scale_tag=tag),
                    )
                    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)

        # No tag branch when the tag scale equals the text scale (3) or text CFG is off.
        for tag, conditions, min_t in (
            (3, c, 0.5),
            (5, c.drop("text"), 0.5),
            (5, c, 1.0),
        ):
            with (
                self.subTest(tag=tag, min_t=min_t),
                patch.object(teacher, "encode_untagged_text") as encode,
            ):
                options = {**args, "conditions": conditions}
                baseline = compute_teacher_meanflow_target(
                    **options,
                    untagged_tokens=None,
                    guidance=CfgGuidance(scale_tag=3, min_t=min_t),
                )
                result = compute_teacher_meanflow_target(
                    **options,
                    untagged_tokens=(ids, plain_mask),
                    guidance=CfgGuidance(scale_tag=tag, min_t=min_t),
                )
                encode.assert_not_called()
                torch.testing.assert_close(result, baseline, rtol=0, atol=0)

    @torch.no_grad()
    def test_teacher_reuses_base_and_tag_kv_storage_with_separate_scales(self):
        teacher = TextToLatentRFDiT(tiny_config()).eval()
        b = batch()
        c = teacher.encode_conditions(b)
        plain_mask = b["text_mask"].clone()
        plain_mask[0] = False
        with patch.object(
            teacher,
            "velocity",
            wraps=teacher.velocity,
        ) as forward:
            compute_teacher_meanflow_target(
                teacher=teacher,
                x_t=b["latent"],
                conditions=c,
                t=torch.full((2,), 0.9),
                r=torch.full((2,), 0.6),
                teacher_steps=2,
                latent_mask=b["latent_mask"],
                untagged_tokens=(b["text_ids"], plain_mask),
                branch_batch_size=1,
                fuse_base_branch=False,
                guidance=CfgGuidance(scale_tag=5),
            )
            caches = [call.kwargs["context_kv"] for call in forward.call_args_list]
        self.assertEqual(len(caches), 12)  # base, text, speaker, voice, style, tag per step
        for base in caches[0:5] + caches[6:11]:
            self.assertIs(base, caches[0])
        self.assertIs(caches[5], caches[11])
        for base_layer, tag_layer in zip(caches[0], caches[5], strict=True):
            for base, tag in zip(base_layer, tag_layer, strict=True):
                self.assertEqual(
                    tag.untyped_storage().data_ptr(), base.untyped_storage().data_ptr()
                )
                self.assertEqual(tag.storage_offset(), base.storage_offset() + 2 * base.stride(0))
                self.assertEqual(tag.shape[0], 1)

    def test_teacher_packing_preserves_four_conditions_and_history(self):
        model = TextToLatentRFDiT(tiny_config()).eval().requires_grad_(False)
        make_nonzero(model)
        b = batch()
        c = model.encode_conditions(b).drop("voice", torch.tensor([True, False]))
        args = {
            "teacher": model,
            "x_t": b["latent"],
            "t": torch.tensor([0.9, 0.8]),
            "r": torch.tensor([0.2, 0.1]),
            "conditions": c,
            "latent_mask": b["latent_mask"],
            "teacher_steps": 3,
            "sample_chunk_size": 2,
            # The tag scale is the text scale: no untagged transcripts needed.
            "guidance": CfgGuidance(scale_tag=3.0),
            "untagged_tokens": None,
        }
        expected = compute_teacher_meanflow_target(**args, branch_batch_size=1)
        for size in (2, 4):
            for fused in (False, True):
                actual = compute_teacher_meanflow_target(
                    **args, branch_batch_size=size, fuse_base_branch=fused
                )
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


class MeanFlowTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_duration_only_and_meanflow_losses_reach_only_trainable_weights(self):
        model = tiny_model(use_duration_predictor=True)
        make_nonzero(model)
        model.set_train_mode("duration_only")
        freeze_for_duration_only(model)
        model.train()
        loss = model(batch=batch(), duration_only=True).sum()
        loss.backward()
        for name, p in model.named_parameters():
            if not name.startswith("duration_predictor."):
                self.assertIsNone(p.grad, name)
        teacher = TextToLatentRFDiT(tiny_config()).eval()
        make_nonzero(teacher)
        teacher.requires_grad_(False)
        student = TextToLatentRFDiT(tiny_config(flow_parameterization="meanflow"))
        initialize(
            student,
            {"model": teacher.state_dict(), "model_config": asdict(teacher.cfg)},
            reset_duration=False,
        )
        student.set_train_mode("meanflow_distill")
        freeze_for_meanflow(student)
        student.train()
        tc = TrainConfig(
            teacher_steps=2,
            meanflow_teacher_chunk_size=1,
            meanflow_anchor_prob=0,
            meanflow_cfg_tag_scale=3.0,
        )
        b = batch()
        loss = compute_meanflow_distillation_loss(
            model=student,
            teacher=teacher,
            train_cfg=tc,
            batch=b,
            x0=b["latent"],
            latent_mask=b["latent_mask"],
            use_bf16=False,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(student.blocks[0].attention.wk_latent.weight.grad)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_meanflow_validation_shares_condition_dropout_with_student(self):
        teacher = TextToLatentRFDiT(tiny_config()).eval()
        student = TextToLatentRFDiT(tiny_config(flow_parameterization="meanflow")).eval()
        inputs = batch()
        inputs["voice_mask"][1] = False
        inputs["ref_mask"][0] = False
        with torch.no_grad():
            baseline = teacher.encode_conditions(inputs)
        names = ("text", "speaker", "voice", "style")
        for dropped in ((), ("text",), ("speaker",), ("voice",), ("style",), names):
            cfg = TrainConfig(
                train_mode="meanflow_distill",
                teacher_steps=1,
                meanflow_anchor_prob=0,
                meanflow_cfg_tag_scale=3.0,
                **{name + "_condition_dropout": float(name in dropped) for name in names},
            )
            with (
                self.subTest(dropped=dropped),
                patch(
                    "irodori_tts.training.losses.compute_teacher_meanflow_target",
                    wraps=compute_teacher_meanflow_target,
                ) as rollout,
                patch.object(student, "forward", wraps=student.forward) as forward,
            ):
                run_validation(
                    student,
                    [inputs],
                    StepContext(
                        train_cfg=cfg,
                        device=torch.device("cpu"),
                        use_bf16=False,
                        use_duration_predictor=False,
                        teacher=teacher,
                    ),
                    distributed=False,
                )
                for conditions in (
                    rollout.call_args.kwargs["conditions"],
                    forward.call_args.kwargs["conditions"],
                ):
                    for name in (*names, "prefix"):
                        mask = getattr(baseline, name + "_mask")
                        expected = torch.zeros_like(mask) if name in dropped else mask
                        torch.testing.assert_close(getattr(conditions, name + "_mask"), expected)


class MeanFlowTeacherCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_meanflow_distillation_refuses_a_teacher_of_v41_weights(self):
        def start(teacher):
            run = RunConfig(
                model_cfg=tiny_config(text_special_tokens=[]),
                train_cfg=TrainConfig(
                    train_mode="meanflow_distill", teacher_checkpoint=str(self.root / teacher)
                ),
                init_checkpoint=str(self.root / teacher),
                resume=None,
                optimizer_explicit=False,
            )
            return load_run_base(run)

        save_base(self.root / "rf.pt", tiny_model(text_special_tokens=[]))
        save_v41_checkpoint(self.root / "v41.safetensors")
        # A resumed distillation reloads its teacher as a v5 model.
        with self.assertRaisesRegex(ValueError, "needs a v5 teacher checkpoint"):
            start("v41.safetensors")
        self.assertEqual(start("rf.pt").path, self.root / "rf.pt")


class MeanFlowVoiceCaptionTests(unittest.TestCase):
    def test_rf_models_keep_voice_captions(self):
        cfg = SimpleNamespace(flow_parameterization="rf_velocity")
        self.assertTrue(meanflow_supports_voice_caption(cfg, None))
        self.assertTrue(meanflow_supports_voice_caption(cfg, {"voice_condition_dropout": 1.0}))

    def test_meanflow_follows_the_distillation_config(self):
        cfg = SimpleNamespace(flow_parameterization="meanflow")
        self.assertFalse(meanflow_supports_voice_caption(cfg, {"voice_condition_dropout": 1.0}))
        self.assertTrue(meanflow_supports_voice_caption(cfg, {"voice_condition_dropout": 0.1}))
        self.assertFalse(meanflow_supports_voice_caption(cfg, None))
        self.assertFalse(meanflow_supports_voice_caption(cfg, {}))
