"""The Duration Predictor: token units with pooled bracket spans and scope-tag rates, and its
conditions.
"""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from irodori_tts.duration_units import (
    BRACKET_CLOSE_FIRST,
    BRACKET_INSIDE_AFTER,
    BRACKET_OPEN,
    BRACKET_SELF_CLOSED,
    bracket_code,
    build_duration_token_layout,
    scope_token_pairs,
)
from irodori_tts.initialization import initialize
from irodori_tts.layers import masked_mean
from irodori_tts.model import TextToLatentRFDiT
from tests.support import (
    TINY_SPECIAL_TOKENS,
    TINY_VOCAB,
    batch,
    roundtrip_checkpoint,
    tiny_bracket_codes,
    tiny_config,
    tiny_model,
)

SPECIAL = TINY_SPECIAL_TOKENS  # IDs 32..35, after the base vocabulary.


ID = {token: index for index, token in enumerate(TINY_VOCAB + SPECIAL)}


def encode(rows):
    width = max(len(row) for row in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for r, row in enumerate(rows):
        ids[r, : len(row)] = torch.tensor([ID[t] for t in row])
        mask[r, : len(row)] = True
    return ids, mask


def codes():
    return tiny_bracket_codes()


def pairs():
    return scope_token_pairs(SPECIAL, 32)


def layout(rows, *, brackets=True, scopes=True):
    ids, mask = encode(rows)
    p = pairs()
    return build_duration_token_layout(
        ids,
        mask,
        bracket_codes=codes() if brackets else None,
        scope_open_ids=torch.tensor([o for o, _ in p]) if scopes else None,
        scope_close_ids=torch.tensor([c for _, c in p]) if scopes else None,
    )


def unit_model(**changes):
    return tiny_model(use_duration_predictor=True, **changes).eval()


def duration_batch(rows):
    b = batch()
    if len(rows) != 2:
        raise ValueError("The shared test batch has two rows")
    ids, mask = encode(rows)
    b["text_ids"], b["text_mask"] = ids, mask
    return b


def token_frames(model, b):
    """(log1p(frames) per row, frames per token) for a batch."""
    c = model.encode_conditions(b, include_prefix=False)
    frames = model.duration_predictor.token_frames(
        c.text,
        text_mask=c.text_mask,
        text_ids=b["text_ids"],
        speaker_state=c.speaker,
        has_speaker=c.speaker_mask.any(1),
        voice_vec=masked_mean(c.voice, c.voice_mask),
        style_vec=masked_mean(c.style, c.style_mask),
    )
    return model.duration_log_frames(c, b["text_ids"]), frames.float()


class BracketCodeTests(unittest.TestCase):
    def test_codes_of_token_strings(self):
        self.assertEqual(bracket_code("abc"), 0)
        self.assertEqual(bracket_code("["), BRACKET_OPEN | BRACKET_INSIDE_AFTER)
        self.assertEqual(bracket_code("▁["), BRACKET_OPEN | BRACKET_INSIDE_AFTER)
        self.assertEqual(bracket_code("]"), BRACKET_CLOSE_FIRST)
        self.assertEqual(bracket_code("]("), BRACKET_CLOSE_FIRST)
        self.assertEqual(
            bracket_code("]["), BRACKET_OPEN | BRACKET_CLOSE_FIRST | BRACKET_INSIDE_AFTER
        )
        self.assertEqual(bracket_code("[]"), BRACKET_OPEN | BRACKET_SELF_CLOSED)

    def test_scope_pairs_match_open_and_close_tokens(self):
        self.assertEqual(pairs(), [(32, 33), (34, 35)])
        self.assertEqual(scope_token_pairs(["<a>", "</b>", "<c>"], 10), [])


class LayoutTests(unittest.TestCase):
    def test_independent_scopes_in_padded_rows(self):
        out = layout([["<soft>", "a", "</soft>"], ["<slow>", "<soft>", "b", "</soft>", "c"]])
        self.assertEqual(out.scope_source[1].tolist(), [-1, 0])
        self.assertEqual(out.scope_source[5].tolist(), [3, 4])
        self.assertEqual(out.scope_source[7].tolist(), [3, -1])

    def test_bracket_span_is_one_unit_and_scope_tags_are_silent(self):
        row = ["<bos>", "a", "[", "x", "x", "]", "b", "<slow>", "a", "b", "</slow>", "c"]
        out = layout([row])
        self.assertEqual(out.unit.tolist(), [-1, -1, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1])
        silent = [False, False, True, True, True, True, False, True, False, False, True, False]
        self.assertEqual(out.silent.tolist(), silent)
        # Column 0 is <slow>; tokens 8 and 9 take the rate of the opening tag at index 7.
        self.assertEqual(out.scope_source[:, 0].tolist(), [-1] * 8 + [7, 7] + [-1, -1])
        self.assertTrue(bool((out.scope_source[:, 1] == -1).all()))

    def test_unmatched_close_and_nested_same_kind_scopes(self):
        # A stray close must not disable later scopes of the same kind.
        out = layout([["<bos>", "a", "</slow>", "b", "<slow>", "c", "</slow>"]], brackets=False)
        self.assertEqual(out.scope_source[:, 0].tolist(), [-1] * 5 + [4, -1])
        out = layout([["<slow>", "a", "</slow>", "</slow>", "<slow>", "b", "</slow>"]])
        self.assertEqual(out.scope_source[:, 0].tolist(), [-1, 0, -1, -1, -1, 4, -1])
        # After an inner scope closes, tokens return to the outer opening tag.
        row = ["<slow>", "a", "<slow>", "b", "</slow>", "c", "</slow>", "x"]
        out = layout([row])
        self.assertEqual(out.scope_source[:, 0].tolist(), [-1, 0, -1, 2, -1, 0, -1, -1])

    def test_unclosed_bracket_stays_plain_text(self):
        out = layout([["<bos>", "a", "[", "x", "b"]])
        self.assertTrue(bool((out.unit == -1).all()))
        self.assertFalse(bool(out.silent.any()))

    def test_merged_bracket_tokens_and_rows(self):
        rows = [
            ["<bos>", "[", "x", "][", "y", "]", "a"],
            ["<bos>", "![", "y", "]", "[]", "<soft>", "a", "<slow>", "b", "</slow>", "</soft>"],
        ]
        out = layout(rows)
        units = out.unit.tolist()
        self.assertEqual(units[:7], [-1, 0, 0, 1, 1, 1, -1])
        # Row 2 starts at flat index 7: "![" opens unit 2, "[]" is a closed unit of its own.
        self.assertEqual(units[7:], [-1, 2, 2, 2, 3, -1, -1, -1, -1, -1, -1])
        soft, slow = out.scope_source[:, 1].tolist(), out.scope_source[:, 0].tolist()
        # Tags of the inner scope are inside <soft> too, but silent.
        self.assertEqual(soft[7:], [-1] * 6 + [12, 12, 12, 12, -1])
        self.assertEqual(slow[7:], [-1] * 8 + [14, -1, -1])

    def test_padding_is_excluded_and_padded_to_adds_inert_tokens(self):
        out = layout([["<bos>", "a"], ["<bos>", "[", "x", "]"]])
        self.assertEqual(out.unit.tolist(), [-1, -1, -1, 0, 0, 0])
        padded = out.padded_to(8)
        self.assertEqual(padded.unit.tolist()[-2:], [-1, -1])
        self.assertTrue(bool(padded.silent[-2:].all()))
        self.assertEqual(tuple(padded.scope_source.shape), (8, 2))


class PredictorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)

    def test_unit_frames_and_silent_tags_at_initialization(self):
        model = unit_model(duration_bracket_init_frames=12.0)
        row = ["<bos>", "a", "[", "x", "y", "x", "]", "<slow>", "b", "c", "</slow>"]
        b = duration_batch([row, row[:2]])
        log_frames, frames = token_frames(model, b)
        torch.testing.assert_close(log_frames, torch.log1p(frames.sum(1)))
        # Zero-initialized heads: each unit adds its init frames, split over its tokens.
        torch.testing.assert_close(frames[0, 2:7].sum(), torch.tensor(12.0))
        torch.testing.assert_close(frames[0, 2:7], torch.full((5,), 12.0 / 5))
        self.assertEqual(frames[0, 7].item(), 0.0)
        self.assertEqual(frames[0, 10].item(), 0.0)
        self.assertEqual(frames[1, 2:].abs().sum().item(), 0.0)

    def test_scope_rate_scales_enclosed_tokens(self):
        model = unit_model()
        predictor = model.duration_predictor
        row = ["<bos>", "a", "<slow>", "b", "c", "</slow>", "a"]
        b = duration_batch([row, row])
        _, before = token_frames(model, b)
        with torch.no_grad():
            predictor.scope_rate_out_proj.bias.fill_(0.5)
        log_frames, after = token_frames(model, b)
        torch.testing.assert_close(after[:, 3:5], before[:, 3:5] * torch.exp(torch.tensor(0.5)))
        torch.testing.assert_close(after[:, [0, 1, 6]], before[:, [0, 1, 6]])
        torch.testing.assert_close(log_frames, torch.log1p(after.sum(1)))
        log_frames.sum().backward()
        self.assertGreater(predictor.scope_rate_out_proj.bias.grad.abs().item(), 0)

    def test_duration_forward_and_unit_gradients(self):
        model = unit_model().train()
        b = duration_batch([["<bos>", "a", "[", "x", "]", "b"], ["<bos>", "c"]])
        out = model(batch=b, duration_only=True)
        self.assertEqual(tuple(out.shape), (2,))
        out.sum().backward()
        self.assertGreater(model.duration_predictor.unit_out_proj.bias.grad.abs().item(), 0)

    def test_empty_bracket_table_is_rejected(self):
        model = TextToLatentRFDiT(tiny_config(use_duration_predictor=True))
        with self.assertRaisesRegex(RuntimeError, "set_bracket_codes"):
            model(batch=duration_batch([["<bos>", "a"]] * 2), duration_only=True)

    def test_scope_rate_requires_scope_tokens(self):
        for tokens in ([], ["<slow>", "</soft>"]):
            with self.subTest(tokens=tokens), self.assertRaisesRegex(ValueError, "pairs"):
                TextToLatentRFDiT(
                    tiny_config(use_duration_predictor=True, text_special_tokens=tokens)
                )

    def test_table_survives_duration_only_initialization_and_export(self):
        source = TextToLatentRFDiT(tiny_config(use_duration_predictor=False))
        model = unit_model()
        audit = initialize(
            model,
            {"model": source.state_dict(), "model_config": vars(source.cfg)},
            reset_duration=True,
        )
        self.assertIn("duration_predictor.bracket_codes", audit["fresh"])
        torch.testing.assert_close(model.duration_predictor.bracket_codes, codes())
        b = duration_batch([["<bos>", "a", "[", "x", "]", "<slow>", "b", "</slow>"], ["<bos>"]])
        with tempfile.TemporaryDirectory() as tmp:
            restored = roundtrip_checkpoint(model, Path(tmp) / "model.safetensors").eval()
        torch.testing.assert_close(restored.duration_predictor.bracket_codes, codes())
        torch.testing.assert_close(
            restored(batch=b, duration_only=True), model(batch=b, duration_only=True)
        )


class DurationConditionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_duration_pools_and_modulates_voice_and_style_independently(self):
        model = tiny_model(use_duration_predictor=True).eval()
        b = batch()
        c = model.encode_conditions(b)
        head = model.duration_predictor
        block = head.token_blocks[0]
        for projection in (block.voice_modulation, block.style_modulation):
            self.assertEqual(torch.count_nonzero(projection.weight).item(), 0)
            self.assertIsNone(projection.bias)
            torch.nn.init.normal_(projection.weight, std=0.1)
        torch.nn.init.normal_(head.token_out_proj.weight, std=0.1)

        def predict(conditions):
            return model.duration_log_frames(conditions, b["text_ids"])

        def head_output(conditions):
            # The predictor itself, which unlike the model lets gradients reach its inputs.
            return head(
                conditions.text,
                text_mask=conditions.text_mask,
                text_ids=b["text_ids"],
                speaker_state=conditions.speaker,
                has_speaker=conditions.speaker_mask.any(1),
                voice_vec=masked_mean(conditions.voice, conditions.voice_mask),
                style_vec=masked_mean(conditions.style, conditions.style_mask),
            )

        # The model pools each caption with its own mask and hands it to its own input.
        torch.testing.assert_close(predict(c), head_output(c), rtol=0, atol=0)
        swapped = replace(
            c, voice=c.style, voice_mask=c.style_mask, style=c.voice, style_mask=c.voice_mask
        )
        self.assertTrue((predict(c) != predict(swapped)).all())
        for name in ("voice", "style"):
            state = getattr(c, name)
            mask = getattr(c, name + "_mask")
            # Doubling only one encoded sequence must not dilute the other one.
            doubled = replace(c, **{name: state.repeat(1, 2, 1), name + "_mask": mask.repeat(1, 2)})
            torch.testing.assert_close(predict(c), predict(doubled))
            # A dropped row is predicted as without the caption, the other row as with it.
            mixed = c.drop(name, torch.tensor([True, False]))
            dropped = predict(c.drop(name))
            self.assertTrue((predict(c) != dropped).all())
            torch.testing.assert_close(predict(mixed)[0], dropped[0], rtol=0, atol=0)
            torch.testing.assert_close(predict(mixed)[1], predict(c)[1], rtol=0, atol=0)
            (grad,) = torch.autograd.grad(head_output(mixed).sum(), state)
            self.assertEqual(grad[0].abs().max().item(), 0)
            self.assertGreater(grad[1].abs().max().item(), 0)
        self.assertTrue(predict(c.drop("voice").drop("style")).isfinite().all())

    def test_duration_speaker_presence_matches_speaker_dropout(self):
        model = tiny_model(use_duration_predictor=True)
        b = batch()
        b["speaker_drop"] = torch.tensor([True, False])
        seen = {}

        def duration(conditions, text_ids):
            seen["has_speaker"] = conditions.speaker_mask.any(1)
            return torch.zeros(2)

        model.duration_log_frames = duration
        model(batch=b, duration_only=True)
        self.assertEqual(seen["has_speaker"].tolist(), [False, True])
