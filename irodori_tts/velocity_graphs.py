"""CUDA graphs for conditioning, sampling and fast decoding in one inference runtime."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields

import torch
import torch.nn.functional as F

from .conditions import CONDITION_NAMES, Conditions
from .duration_units import DurationTokenLayout, build_duration_token_layout
from .layers import half_rotary, masked_mean
from .lfm_decoder import DECODER_BLOCK, LFMDecoder
from .model import TextToLatentRFDiT

_CACHE_ENTRIES = 16
_RF_CACHE_ENTRIES = 32


def _width(size: int) -> int:
    # Keep masked placeholders small, and limit padding of longer sequences.
    if size <= 2:
        return size
    return (size + 31) // 32 * 32


def _buffer(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 1:
        return torch.empty_like(value)
    return value.new_zeros(value.shape[0], _width(value.shape[1]), *value.shape[2:])


def _load(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.shape == src.shape:
        dst.copy_(src)
    else:
        dst[:, : src.shape[1]].copy_(src)
        dst[:, src.shape[1] :].zero_()


def _capture(graph: torch.cuda.CUDAGraph, pool, fn, *args):
    # Avoid synchronizing the whole device and emptying the allocator on each miss.
    graph.capture_begin(pool=pool, capture_error_mode="thread_local")
    try:
        return fn(*args)
    finally:
        graph.capture_end()


class _PackedFrames:
    """Pack valid queries and their joint keys, keeping graph tensor sizes constant."""

    def __init__(self, mask, valid, tokens, context_rows):
        rows, width = mask.shape
        context = valid.shape[1] - width
        device = mask.device
        self.take = torch.nonzero_static(mask.flatten(), size=tokens, fill_value=0).flatten()
        self.restore = mask.flatten().long().cumsum(0).view_as(mask) - 1
        # Every mask-only CFG branch indexes the same projected condition rows.
        context_ids = torch.arange(context_rows * context, device=device).view(
            context_rows, context
        )
        context_ids = context_ids.repeat(rows // context_rows, 1) + tokens
        source = torch.cat((self.restore, context_ids), 1).flatten()
        keys = tokens + rows * context
        take_keys = torch.nonzero_static(valid.flatten(), size=keys, fill_value=0).flatten()
        self.kv = source[take_keys]
        # Put unused slots in a final, independent sequence. They cannot affect a real row.
        self.cu_q = F.pad(mask.sum(1).cumsum(0, dtype=torch.int32), (1, 1))
        self.cu_k = F.pad(valid.sum(1).cumsum(0, dtype=torch.int32), (1, 1))
        self.cu_q[-1].fill_(tokens)
        self.cu_k[-1].fill_(keys)
        self.max_q = max(width, 64)
        self.max_k = max(valid.shape[1], 64 + rows * context)

    def attend(self, q, k, v, key, value):
        from torch.nn.attention.varlen import varlen_attn

        def join(frames, state):
            return torch.cat((frames[0], state.flatten(0, 1)), 0).index_select(0, self.kv)

        return varlen_attn(
            q[0], join(k, key), join(v, value), self.cu_q, self.cu_k, self.max_q, self.max_k
        )


class _Velocity:
    """Fixed input addresses. Only the current CFG phase may use these buffers."""

    def __init__(self, model: TextToLatentRFDiT, conditions: Conditions, mask: torch.Tensor):
        self.conditions = Conditions(
            **{f.name: _buffer(getattr(conditions, f.name)) for f in fields(conditions)}
        )
        self.mask = _buffer(mask)
        self.x = torch.zeros(
            *self.mask.shape, model.cfg.latent_dim, dtype=model.dtype, device=mask.device
        )
        self.modulation = self.x.new_zeros(len(model.blocks), 6, 1, model.cfg.model_dim)
        self.project = torch.cuda.CUDAGraph()
        self.step = torch.cuda.CUDAGraph()

    def load(self, conditions: Conditions, mask: torch.Tensor) -> None:
        for f in fields(conditions):
            _load(getattr(self.conditions, f.name), getattr(conditions, f.name))
        _load(self.mask, mask)
        self.x[:, mask.shape[1] :].zero_()

    def capture(
        self,
        model: TextToLatentRFDiT,
        pool,
        *,
        tokens: int,
        context_rows: int,
        project_context,
        warmup: bool,
    ) -> None:
        from .cuda_norm import modulated_rms, norm_rope

        def project():
            c = self.conditions
            masks = [
                self.mask,
                c.text_mask,
                c.speaker_mask,
                c.voice_mask,
                c.style_mask,
                c.prefix_mask,
            ]
            valid = torch.cat(masks, 1)
            head_dim = model.cfg.model_dim // model.cfg.num_heads
            pos = c.target_start[:, None] + torch.arange(
                self.mask.shape[1], device=self.mask.device
            )
            if tokens:
                layout = _PackedFrames(self.mask, valid, tokens, context_rows)
                pos = pos.flatten()[layout.take][None]
            else:
                layout = self.x.new_zeros(valid.shape).masked_fill_(~valid, -torch.inf)[
                    :, None, None, :
                ]
            inv = 10000.0 ** (-torch.arange(0, head_dim, 2, device=pos.device).float() / head_dim)
            angle = pos.float()[:, :, None] * inv
            pairs = project_context(c, context_rows)
            return pairs, layout, angle.cos(), angle.sin()

        def velocity(kv):
            pairs, layout, cos, sin = kv
            x = self.x.flatten(0, 1)[layout.take][None] if tokens else self.x
            x = model.in_proj(x)
            for i, block in enumerate(model.blocks):
                shift, scale, gate, ff_shift, ff_scale, ff_gate = self.modulation[i].unbind()
                h = modulated_rms(x, shift, scale, block.attention_adaln.eps)
                attn = block.attention
                shape = (*x.shape[:2], attn.heads, attn.head_dim)
                q, k = attn.wq(h), attn.wk(h)
                norm_rope(q, k, attn, cos, sin)
                key, value = pairs[i]
                q, k, v = q.view(shape), k.view(shape), attn.wv(h).view(shape)
                if tokens:
                    y = layout.attend(q, k, v, key, value)
                else:
                    y = F.scaled_dot_product_attention(
                        q.transpose(1, 2),
                        torch.cat((k, key), 1).transpose(1, 2),
                        torch.cat((v, value), 1).transpose(1, 2),
                        attn_mask=layout,
                    ).transpose(1, 2)
                y = y.reshape_as(x) * torch.sigmoid(attn.gate(h))
                x = x + gate * attn.wo(y)
                h = modulated_rms(x, ff_shift, ff_scale, block.mlp_adaln.eps)
                x = x + ff_gate * block.mlp(h)
            out = model.out_proj(model.out_norm(x))
            if tokens:
                out = out[0][layout.restore]
            return out * self.mask[:, :, None]

        if warmup:
            velocity(project())
        # Always replay the projection before its steps. Its KV storage can then be
        # reused by the next phase without retaining a copy for every cached shape.
        kv = _capture(self.project, pool, project)
        self.output = _capture(self.step, pool, velocity, kv)

    def __call__(self, x: torch.Tensor, modulation: torch.Tensor):
        self.x[:, : x.shape[1]].copy_(x)
        self.modulation.copy_(modulation)
        self.step.replay()
        return self.output[:, : x.shape[1]].clone()


class VelocityGraphs:
    """Owned by a locked InferenceRuntime with resident, fixed weights.

    Only one phase runs at a time. The graphs share temporary storage and every result
    is copied out before the next replay.
    """

    def __init__(self, model: TextToLatentRFDiT):
        self.model = model
        self.stream = torch.cuda.Stream(device=model.device)
        self.pool = torch.cuda.graph_pool_handle()
        # Encoded conditions must survive until the last CFG phase, while step
        # scratch space is overwritten at every phase change.
        self.encoder_pool = torch.cuda.graph_pool_handle()
        self.entries: OrderedDict[tuple[int, ...], _Velocity] = OrderedDict()
        self.schedule = None
        self.encoders = OrderedDict()
        self.decoders = OrderedDict()
        self.tag_tables = None
        layers = [b.attention for b in model.blocks]
        self.context_norm = torch.stack([a.k_norm.weight for a in layers])
        self.context_weights = {
            name: tuple(
                torch.cat([getattr(a, prefix + name).weight for a in layers])
                for prefix in ("wk_", "wv_")
            )
            for name in (*CONDITION_NAMES, "latent")
        }

    def _project_context(self, c: Conditions, rows: int):
        """Project a condition for all layers together and use it for every CFG mask."""
        keys, values = [], []
        layers, heads, dim = self.context_norm.shape
        eps = self.model.cfg.norm_eps
        for name, (wk, wv) in self.context_weights.items():
            state = (c.prefix if name == "latent" else getattr(c, name))[:rows]
            shape = (rows, state.shape[1], layers, heads, dim)
            k = F.linear(state, wk).view(shape).float()
            k = (F.rms_norm(k, (dim,), eps=eps) * self.context_norm).to(state.dtype)
            if name == "latent":
                pos = c.prefix_positions[:rows, None].expand(-1, layers, -1)
                k = half_rotary(k.transpose(1, 2).flatten(0, 1), pos.flatten(0, 1))
                k = k.view(rows, layers, -1, heads, dim).transpose(1, 2)
            keys.append(k)
            values.append(F.linear(state, wv).view(shape))
        return list(zip(torch.cat(keys, 1).unbind(2), torch.cat(values, 1).unbind(2), strict=True))

    def _duration_layout(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor | None:
        """Build compact tag indices on the host while token IDs still reside there."""
        if self.tag_tables is None:
            predictor = self.model.duration_predictor
            codes = predictor.bracket_codes.cpu()
            if not codes.any():
                raise RuntimeError(
                    "Duration bracket code table is empty; set it with set_bracket_codes()."
                )
            opens = predictor.scope_open_ids.cpu()
            closes = predictor.scope_close_ids.cpu()
            special = codes != 0
            if opens.numel():
                special[opens] = True
                special[closes] = True
            self.tag_tables = codes, opens, closes, special
        codes, opens, closes, special = self.tag_tables
        if not special[ids].any():
            return None
        layout = build_duration_token_layout(
            ids, mask, bracket_codes=codes, scope_open_ids=opens, scope_close_ids=closes
        )
        # Each valid token addresses the padded encoder output. The extra entries
        # are silent and have no bracket unit or enclosing scope.
        rows, cols = mask.nonzero(as_tuple=True)
        width = _width(ids.shape[1])
        size = len(ids) * width
        indices = F.pad(rows * width + cols, (0, size - len(rows)))
        layout = layout.padded_to(size)
        return torch.cat(
            (indices[:, None], layout.silent[:, None], layout.unit[:, None], layout.scope_source), 1
        )

    def _duration(self, c: Conditions, meta: torch.Tensor | None) -> torch.Tensor:
        predictor = self.model.duration_predictor
        h = predictor.token_states(
            c.text,
            c.speaker,
            c.speaker_mask.any(1),
            masked_mean(c.voice, c.voice_mask),
            masked_mean(c.style, c.style_mask),
        )
        if meta is None:
            logits = predictor.token_out_proj(predictor.token_out_norm(h)).squeeze(-1)
            frames = F.softplus(logits.float()).masked_fill(~c.text_mask, 0).sum(1)
        else:
            layout = DurationTokenLayout(meta[:, 1].bool(), meta[:, 2], meta[:, 3:])
            index = meta[:, 0]
            frames, _ = predictor.sum_token_frames(
                h.flatten(0, 1)[index], index // h.shape[1], len(h), layout
            )
        return torch.log1p(frames.clamp_min(0))

    def decode(
        self, decoder: LFMDecoder, clips: torch.Tensor, lengths: list[int]
    ) -> list[torch.Tensor]:
        """Replay the fast decoder after sampling and copy the waveforms out before reuse."""
        gap = decoder.gap_frames
        total = sum(lengths) + (len(lengths) - 1) * gap
        key = ((total + DECODER_BLOCK - 1) // DECODER_BLOCK) * DECODER_BLOCK
        cached = self.decoders.get(key)
        if cached is None:
            if len(self.decoders) == _CACHE_ENTRIES:
                self.decoders.popitem(last=False)
            inputs = clips.new_zeros(1, key, clips.shape[-1])
            positions = torch.empty(key, dtype=torch.long, device=clips.device)
        else:
            self.decoders.move_to_end(key)
            inputs, positions, graph, output = cached
        indices = torch.full((key,), -1, dtype=torch.long)
        starts = []
        start = 0
        for clip, length in zip(clips, lengths, strict=True):
            starts.append(start)
            inputs[0, start : start + length].copy_(clip[:length])
            indices[start : start + length] = torch.arange(length)
            start += length + gap
        positions.copy_(indices, non_blocking=True)
        if cached is None:

            def run():
                return decoder.decode_frames(inputs.transpose(1, 2), positions=positions)

            graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream(clips.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                run()
                output = _capture(graph, self.pool, run)
            current.wait_stream(self.stream)
            self.decoders[key] = inputs, positions, graph, output
        graph.replay()
        hop = decoder.samples_per_frame
        audio = output[0, :, : total * hop].cpu()
        return [audio[:, i * hop : (i + n) * hop] for i, n in zip(starts, lengths, strict=True)]

    def encode(
        self,
        batch: dict[str, torch.Tensor],
        *,
        has_reference: bool,
        has_voice: bool,
        has_style: bool,
        duration_text: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[Conditions, torch.Tensor | None]:
        """Encode on padded inputs and return states valid until the next encoding."""
        keys = (
            "text_ids",
            "text_mask",
            "voice_ids",
            "voice_mask",
            "style_ids",
            "style_mask",
            "ref_latent",
            "ref_mask",
            "target_start",
        )
        meta = self._duration_layout(*duration_text) if duration_text is not None else None
        key = (
            duration_text is not None,
            meta is not None,
            has_reference,
            has_voice,
            has_style,
            len(batch["text_ids"]),
            *(
                _width(batch[k].shape[1])
                for k in ("text_ids", "voice_ids", "style_ids", "ref_mask")
            ),
        )
        cached = self.encoders.get(key)
        if cached is None:
            if len(self.encoders) == _CACHE_ENTRIES:
                self.encoders.popitem(last=False)
            inputs = {k: _buffer(batch[k]) for k in keys}
            if meta is not None:
                inputs["layout"] = torch.empty_like(meta, device=self.model.device)
        else:
            self.encoders.move_to_end(key)
            inputs, graph, output, _ = cached
        for name in keys:
            _load(inputs[name], batch[name])
        if meta is not None:
            inputs["layout"].copy_(meta, non_blocking=True)
        if cached is None:
            # Prefix audio is encoded separately after the target lengths are known.
            inputs["prefix_mask"] = batch["prefix_mask"].new_zeros(len(batch["text_ids"]), 1)

            def run():
                states = self.model.encode_conditions(
                    inputs,
                    include_prefix=False,
                    has_reference=has_reference,
                    has_voice=has_voice,
                    has_style=has_style,
                )
                frames = (
                    self._duration(states, inputs.get("layout"))
                    if duration_text is not None
                    else None
                )
                return states, frames

            graph = torch.cuda.CUDAGraph()
            current = torch.cuda.current_stream(self.model.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                run()
                output = _capture(graph, self.encoder_pool, run)
            current.wait_stream(self.stream)
            # A longer reference can replace the encoder's rotary buffer. Keep the
            # original storage alive while a graph can still read it.
            self.encoders[key] = inputs, graph, output, self.model.speaker_encoder._freqs_cis_cache
        graph.replay()
        output, log_frames = output
        return Conditions(
            output.text[:, : batch["text_ids"].shape[1]],
            batch["text_mask"],
            output.speaker,
            output.speaker_mask,
            output.voice[:, : batch["voice_ids"].shape[1]],
            batch["voice_mask"],
            output.style[:, : batch["style_ids"].shape[1]],
            batch["style_mask"],
            output.prefix,
            output.prefix_mask,
            output.prefix_positions,
            output.target_start,
        ), log_frames

    def modulations(self, times: torch.Tensor, schedule: tuple) -> torch.Tensor:
        """Time, shift, scale and gate are shared by all rows of every CFG phase."""
        if self.schedule != schedule:
            delta = None
            if self.model.cfg.flow_parameterization == "meanflow":
                delta = times[:-1] - times[1:]
            else:
                times = times.to(self.model.dtype)
            cond = self.model._timestep_condition(times[:-1], delta, self.model.dtype)
            self.table = torch.stack(
                [
                    torch.stack(
                        (*b.attention_adaln.modulation(cond), *b.mlp_adaln.modulation(cond)), 1
                    )
                    for b in self.model.blocks
                ],
                1,
            )
            self.schedule = schedule
        return self.table

    def bind(
        self, conditions: Conditions, mask: torch.Tensor, *, shared_rows: int | None = None
    ) -> _Velocity:
        tokens = 0
        if (
            self.model.dtype == torch.bfloat16
            and mask.shape[0] > 1
            and torch.backends.cuda.is_flash_attention_available()
        ):
            tokens = (int(mask.sum()) + 63) // 64 * 64
        context_rows = shared_rows if tokens and shared_rows else mask.shape[0]
        key = (mask.shape[0], _width(mask.shape[1]), tokens, context_rows) + tuple(
            _width(getattr(conditions, f.name).shape[1])
            for f in fields(conditions)
            if f.name.endswith("_mask")
        )
        entry = self.entries.get(key)
        if entry is None:
            limit = (
                _CACHE_ENTRIES
                if self.model.cfg.flow_parameterization == "meanflow"
                else _RF_CACHE_ENTRIES
            )
            if len(self.entries) == limit:
                self.entries.popitem(last=False)
            entry = _Velocity(self.model, conditions, mask)
            entry.load(conditions, mask)
            current = torch.cuda.current_stream(mask.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                entry.capture(
                    self.model,
                    self.pool,
                    tokens=tokens,
                    context_rows=context_rows,
                    project_context=self._project_context,
                    warmup=not self.entries,
                )
            current.wait_stream(self.stream)
            self.entries[key] = entry
        else:
            self.entries.move_to_end(key)
            entry.load(conditions, mask)
        entry.project.replay()
        return entry
