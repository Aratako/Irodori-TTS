"""CUDA graphs for conditioning, sampling and decoding in one inference runtime."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields

import torch
import torch.nn.functional as F

from .conditions import CONDITION_NAMES, Conditions
from .duration_units import DurationTokenLayout, build_duration_token_layout
from .kernels import fa2, fa3, fa4
from .kernels.flash import is_blackwell, is_hopper, prefer_flash_attention
from .kernels.workspace import empty_workspace
from .layers import half_rotary, masked_mean
from .lfm_decoder import DECODER_BLOCK, LFMDecoder
from .model import TextToLatentRFDiT
from .velocity_ops import FusedOps, TorchOps, supports_fused_f16, velocity

_CACHE_ENTRIES = 16
_SAMPLER_CACHE_ENTRIES = 32
# On H200, extra attention sequences cost more than they save for short rows or small batches.
_BERT_SHORT_ROW_TOKENS = 128
_BERT_PADDING_THRESHOLD = 2048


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


def _bert_attention(backbone, device, width, paged):
    cfg = backbone.config
    if paged and is_blackwell(device):
        from .kernels.f16_dispatcher import sm10x_cute

        if cfg.hidden_size == 64 * cfg.num_attention_heads and sm10x_cute(device):
            from .kernels.cutedsl.sm10x.attention import modernbert

            return modernbert
    elif paged and not is_hopper(device):
        return fa3.varlen
    if (
        torch.backends.cuda.is_flash_attention_available()
        and torch.backends.cuda.flash_sdp_enabled()
    ):
        attend = fa2.modernbert(device, width, cfg.sliding_window)
        if attend is not None:
            return attend
    if paged:
        flash = fa4 if is_blackwell(device) else fa3
        if flash.usable(device, backbone.dtype):
            return flash.varlen
    return None


def _modernbert(backbone, ids, mask, *, paged, dense=False):
    """Evaluate the resident ModernBERT layers over right-padded inference rows."""
    from .kernels.triton.shared.norm import bert_rope

    rows, width = mask.shape
    attend = (
        F.scaled_dot_product_attention
        if dense
        else _bert_attention(backbone, ids.device, width, paged)
    )
    if attend is None:
        hidden = backbone(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        return hidden.masked_fill(~mask[..., None], 0)
    if dense:
        positions = torch.arange(width, device=ids.device)[None]
        distance = (positions.T - positions).abs()
        allowed = mask[:, None, None, :]
        masks = {
            "full_attention": allowed,
            "sliding_attention": allowed & (distance <= backbone.config.sliding_window),
        }
        x = backbone.embeddings(input_ids=ids).flatten(0, 1)
    else:
        tokens = rows * width
        take = torch.nonzero_static(mask.flatten(), size=tokens, fill_value=0).flatten()
        restore = mask.flatten().long().cumsum(0) - 1
        x = backbone.embeddings(input_ids=ids.flatten()[take][None])[0]
        lengths = mask.sum(1)
        if width > _BERT_SHORT_ROW_TOKENS and tokens - width > _BERT_PADDING_THRESHOLD:
            # Isolate each row's unused slots so full attention never sees a batch-long tail.
            lengths = torch.cat((lengths, width - lengths))
            offsets = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
            max_length = width
        else:
            offsets = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 1))
            offsets[-1].fill_(tokens)
            max_length = tokens
        positions = (take % width)[None]
    rotary = {
        kind: backbone.rotary_emb(x, positions, kind) for kind in set(backbone.config.layer_types)
    }
    for layer in backbone.layers:
        attn = layer.attn
        qkv = attn.Wqkv(layer.attn_norm(x)).view(len(x), 3, -1, attn.head_dim)
        bert_rope(qkv, *rotary[layer.attention_type])
        if dense:
            q, k, v = qkv.view(rows, width, 3, -1, attn.head_dim).transpose(1, 3).unbind(2)
            y = attend(q, k, v, attn_mask=masks[layer.attention_type]).transpose(1, 2).flatten(0, 1)
        else:
            window = (
                backbone.config.sliding_window
                if layer.attention_type == "sliding_attention"
                else -1
            )
            options = {"window_size": (window, window)} if 0 <= window < width - 1 else {}
            y = attend(*qkv.unbind(1), offsets, offsets, max_length, max_length, **options)
        x = x + attn.Wo(y.flatten(1))
        x = x + layer.mlp(layer.mlp_norm(x))
    x = backbone.final_norm(x)
    if not dense:
        x = x[restore]
    return x.view(rows, width, -1).masked_fill_(~mask[..., None], 0)


class _PackedFrames:
    """Pack valid queries and their joint keys, keeping graph tensor sizes constant."""

    def __init__(self, mask, valid, tokens, context_rows, *, paged_layers=0, tag_rows=0):
        rows, width = mask.shape
        context = valid.shape[1] - width
        device = mask.device
        self.take = torch.nonzero_static(mask.flatten(), size=tokens, fill_value=0).flatten()
        self.restore = mask.flatten().long().cumsum(0).view_as(mask) - 1
        # Every mask-only CFG branch indexes the same projected condition rows.
        context_ids = torch.arange(context_rows * context, device=device).view(
            context_rows, context
        )
        context_ids = context_ids.repeat((rows - tag_rows) // context_rows, 1)
        if tag_rows:
            extra = torch.arange(
                context_rows * context, (context_rows + tag_rows) * context, device=device
            )
            context_ids = torch.cat((context_ids, extra.view(tag_rows, context)))
        context_ids += tokens
        # Put unused slots in a final, independent sequence. They cannot affect a real row.
        self.cu_q = F.pad(mask.sum(1).cumsum(0, dtype=torch.int32), (1, 1))
        self.cu_q[-1].fill_(tokens)
        self.max_q = max(width, 64)
        source = torch.cat((self.restore, context_ids), 1)
        if paged_layers:
            # Frames share one scratch region. Each condition token owns one
            # consecutive page per layer, shared by its mask-only CFG branches.
            order = (~valid).int().argsort(dim=1, stable=True)
            pages = source.gather(1, order).int()
            pages = F.pad(pages, (0, 0, 0, 1))
            layer = torch.arange(paged_layers, device=device, dtype=torch.int32)[:, None, None]
            self.pages = torch.where(
                pages < tokens, pages, tokens + (pages - tokens) * paged_layers + layer
            )
            self.counts = F.pad(valid.sum(1, dtype=torch.int32), (0, 1), value=1)
            return
        keys = tokens + rows * context
        take_keys = torch.nonzero_static(valid.flatten(), size=keys, fill_value=0).flatten()
        self.kv = source.flatten()[take_keys]
        self.cu_k = F.pad(valid.sum(1).cumsum(0, dtype=torch.int32), (1, 1))
        self.cu_k[-1].fill_(keys)
        self.max_k = max(valid.shape[1], 64 + rows * context)

    def prepare_pages(self, keys, values, *, fused=False):
        from .kernels.f16_dispatcher import native_paged

        heads, dim = keys.shape[-2:]
        n = self.take.numel()
        shape = (n + keys.numel() // (heads * dim), 1, heads, dim)
        self.keys, self.values = empty_workspace(
            keys, (2, *shape), max_elements=(512 << 20) // keys.element_size()
        ).unbind()
        self.keys[n:].copy_(keys.view(-1, 1, heads, dim))
        self.values[n:].copy_(values.view(-1, 1, heads, dim))

        # Select once so native graphs never probe or schedule external attention.
        self.native = native_paged(keys.device, keys.dtype, heads, dim)
        if not fused and not self.native and fa3.usable(keys.device, keys.dtype):
            self.metadata = fa3.scheduler(self, heads, dim)

    def attend(self, q, k, v, key, value):
        from .kernels.triton.shared.norm import pack_kv

        keys, values = pack_kv(k, v, key, value, self.kv)
        return fa2.varlen(q[0], keys, values, self.cu_q, self.cu_k, self.max_q, self.max_k)


class _Velocity:
    """Fixed input addresses. Only the current CFG phase may use these buffers."""

    def __init__(
        self,
        model: TextToLatentRFDiT,
        conditions: Conditions,
        mask: torch.Tensor,
        *,
        scale_speaker: bool,
    ):
        self.conditions = Conditions(
            **{f.name: _buffer(getattr(conditions, f.name)) for f in fields(conditions)}
        )
        self.mask = _buffer(mask)
        self.x = torch.zeros(
            *self.mask.shape, model.cfg.latent_dim, dtype=model.dtype, device=mask.device
        )
        self.speaker_scale = (
            torch.ones((len(model.blocks), 1, 1), device=mask.device, dtype=torch.float32)
            if scale_speaker
            else None
        )
        self.modulation = self.x.new_zeros(len(model.blocks), 6, 1, model.cfg.model_dim)
        self.project = torch.cuda.CUDAGraph()
        self.step = torch.cuda.CUDAGraph()

    def load(
        self,
        conditions: Conditions,
        mask: torch.Tensor,
        speaker_kv_scale: float | None,
        speaker_kv_max_layers: int | None,
    ) -> None:
        if self.speaker_scale is not None:
            limit = None if speaker_kv_max_layers is None else max(0, speaker_kv_max_layers)
            self.speaker_scale.fill_(1.0)
            self.speaker_scale[:limit].fill_(speaker_kv_scale)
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
        tag_rows: int,
        paged: bool,
        fused: bool,
        mx_paged: bool,
        model_fp16_accum: bool,
        model_deterministic: bool,
        projections,
        project_context,
        warmup: bool,
    ) -> None:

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
            if tag_rows:
                # Only the original rows and the tag-drop rows have distinct states.
                rows = torch.arange(len(self.mask), device=self.mask.device)
                c = c.index(torch.cat((rows[:context_rows], rows[-tag_rows:])))
            keys, values = project_context(c, context_rows + tag_rows, self.speaker_scale)
            head_dim = model.cfg.model_dim // model.cfg.num_heads
            pos = self.conditions.target_start[:, None] + torch.arange(
                self.mask.shape[1], device=self.mask.device
            )
            if tokens:
                layout = _PackedFrames(
                    self.mask,
                    valid,
                    tokens,
                    context_rows,
                    paged_layers=len(model.blocks) if paged else 0,
                    tag_rows=tag_rows,
                )
                pos = pos.flatten()[layout.take][None]
            else:
                layout = self.x.new_zeros(valid.shape).masked_fill_(~valid, -torch.inf)[
                    :, None, None, :
                ]
            if paged:
                layout.prepare_pages(keys, values, fused=fused)
                if fused and hasattr(model, "mx_attention_precision"):
                    from .mx_layers import MXOps

                    return MXOps(
                        layout,
                        pos,
                        valid,
                        context_rows,
                        tag_rows,
                        precision=model.mx_attention_precision,
                        layers=len(model.blocks),
                        use_paged=mx_paged,
                        fp16_accum=model_fp16_accum,
                        deterministic=model_deterministic,
                    )
                if fused:
                    return FusedOps(
                        layout, pos, fp16_accum=model_fp16_accum, deterministic=model_deterministic
                    )
            inv = 10000.0 ** (-torch.arange(0, head_dim, 2, device=pos.device).float() / head_dim)
            angle = pos.float()[:, :, None] * inv
            pairs = None if paged else list(zip(keys.unbind(2), values.unbind(2), strict=True))
            return TorchOps(
                pairs, layout, angle.cos(), angle.sin(), packed=bool(tokens), paged=paged
            )

        def step(ops):
            return velocity(model, self.x, self.mask, self.modulation, projections, ops)

        # Tuning needs a stream outside capture for every new packed row count.
        if (
            warmup
            or fused
            or (
                model.dtype in (torch.float16, torch.bfloat16)
                and prefer_flash_attention(model.device)
            )
        ):
            step(project())
        # Always replay the projection before its steps. Its KV storage can then be
        # reused by the next phase without retaining a copy for every cached shape.
        ops = _capture(self.project, pool, project)
        self.output = _capture(self.step, pool, step, ops)

    def __call__(self, x: torch.Tensor, modulation: torch.Tensor, *, borrow=False):
        self.x[:, : x.shape[1]].copy_(x)
        self.modulation.copy_(modulation)
        self.step.replay()
        result = self.output[:, : x.shape[1]]
        return result if borrow else result.clone()


class VelocityGraphs:
    """Owned by a locked InferenceRuntime with resident weights at fixed addresses.

    Only one phase runs at a time. The graphs share temporary storage and every result
    is copied out before the next replay.
    """

    def __init__(
        self,
        model: TextToLatentRFDiT,
        *,
        projections=None,
        model_fp16_accum=True,
        model_deterministic=True,
    ):
        self.model = model
        self.fused = supports_fused_f16(model)
        self.model_fp16_accum = model_fp16_accum and model.dtype == torch.float16
        self.model_deterministic = model_deterministic
        flash = not self.fused and model.dtype in (torch.bfloat16, torch.float16)
        mx = (
            hasattr(model, "mx_attention_precision")
            and torch.cuda.get_device_capability(model.device)[0] == 10
        )
        paged = False
        if flash or mx:
            from .kernels.f16_dispatcher import native_paged

            heads = model.cfg.num_heads
            dim = model.cfg.model_dim // heads
            paged = (
                native_paged(model.device, model.dtype, heads, dim)
                or fa3.usable(model.device, model.dtype)
                or (dim == 64 and fa4.usable(model.device, model.dtype))
            )
        self.mx_paged = mx and paged
        self.paged = self.fused or paged
        self.packed = self.paged or (
            flash
            and torch.backends.cuda.is_flash_attention_available()
            and torch.backends.cuda.flash_sdp_enabled()
        )
        self.stream = torch.cuda.Stream(device=model.device)
        self.pool = torch.cuda.graph_pool_handle()
        # Encoded conditions must survive until the last CFG phase, while step
        # scratch space is overwritten at every phase change.
        self.encoder_pool = torch.cuda.graph_pool_handle()
        self.entries: OrderedDict[tuple[int, ...], _Velocity] = OrderedDict()
        self.prepacked = projections is not None
        self.projections = projections if self.prepacked else [(None, None)] * len(model.blocks)
        self.context_norm = None
        self.context_weights = {}
        self.duration_plan = None
        self.encoders = OrderedDict()
        self.decoders = OrderedDict()
        self.weights_changed()

    def weights_changed(self) -> None:
        """Refresh the copies read by captured kernels after an in-place LoRA switch."""
        self.schedule = None
        self.tag_tables = None
        self._pack_needed = True
        if self.duration_plan is not None:
            self.duration_plan.refresh(self.model.duration_predictor)

    def _pack_sampler_weights(self) -> None:
        model = self.model
        layers = [b.attention for b in model.blocks]
        # Graphs retain the addresses of these tensors across adapter changes.
        if model.dtype in (torch.bfloat16, torch.float16) and not self.prepacked:
            for i, block in enumerate(model.blocks):
                a = block.attention
                qkvg, up = self.projections[i]
                self.projections[i] = (
                    torch.cat([p.weight for p in (a.wq, a.wk, a.wv, a.gate)], out=qkvg),
                    torch.cat((block.mlp.w1.weight, block.mlp.w3.weight), out=up),
                )
        self.context_norm = torch.stack([a.k_norm.weight for a in layers], out=self.context_norm)
        for name in (*CONDITION_NAMES, "latent"):
            if hasattr(model, "context_kv"):
                self.context_weights[name] = model.context_kv[name]
                continue
            wk, wv = self.context_weights.get(name, (None, None))
            self.context_weights[name] = (
                torch.cat([getattr(a, "wk_" + name).weight for a in layers], out=wk),
                torch.cat([getattr(a, "wv_" + name).weight for a in layers], out=wv),
            )

    def _project_context(self, c: Conditions, rows: int, speaker_scale: torch.Tensor | None):
        """Project a condition for all layers together and use it for every CFG mask."""
        keys, values = [], []
        layers, heads, dim = self.context_norm.shape
        eps = self.model.cfg.norm_eps
        for name, projection in self.context_weights.items():
            state = (c.prefix if name == "latent" else getattr(c, name))[:rows]
            if state.shape[1] == 0:
                continue
            shape = (rows, state.shape[1], layers, heads, dim)
            if isinstance(projection, tuple):
                wk, wv = projection
                k = F.linear(state, wk).view(shape)
                v = F.linear(state, wv).view(shape)
            else:
                k, v = projection(state).view(rows, state.size(1), 2, layers, heads, dim).unbind(2)
            if self.fused:
                from .kernels.triton.shared.norm import norm

                k = norm(k, self.context_norm, eps)
            else:
                k = (F.rms_norm(k.float(), (dim,), eps=eps) * self.context_norm).to(state.dtype)
            if name == "latent":
                pos = c.prefix_positions[:rows, None].expand(-1, layers, -1)
                k = half_rotary(k.transpose(1, 2).flatten(0, 1), pos.flatten(0, 1))
                k = k.view(rows, layers, -1, heads, dim).transpose(1, 2)
            if name == "speaker" and speaker_scale is not None:
                # Scale normalized keys and projected values before packing the attention pages.
                k.mul_(speaker_scale)
                v.mul_(speaker_scale)
            keys.append(k)
            values.append(v)
        return torch.cat(keys, 1), torch.cat(values, 1)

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

    def _capture_decoder(self, run, device):
        # Decoding follows the last sampler replay. The CPU copy must finish
        # before any other graph reuses the sampler pool.
        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            run()
            output = _capture(graph, self.pool, run)
        current.wait_stream(self.stream)
        return graph, output

    def decode_dacvae(self, codec, clips: torch.Tensor) -> torch.Tensor:
        """Keep exact single-row convolution shapes, including the right boundary."""
        key = clips.shape, clips.dtype
        cached = self.decoders.get(key)
        if cached is None:
            # Replay retains cuDNN's transposed-convolution algorithm. Select
            # a deterministic one for both the first decode and capture.
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled, deterministic=True
            ):
                # Predicted durations often occur only once. Capture only on reuse.
                if key not in self.decoders:
                    if len(self.decoders) == _CACHE_ENTRIES:
                        self.decoders.popitem(last=False)
                    self.decoders[key] = None
                    return codec.decode_latent(clips).cpu()
                inputs = clips.clone(memory_format=torch.contiguous_format)
                graph, output = self._capture_decoder(
                    lambda: codec.decode_latent(inputs), clips.device
                )
            self.decoders[key] = inputs, graph, output
        else:
            inputs, graph, output = cached
            inputs.copy_(clips)
        self.decoders.move_to_end(key)
        graph.replay()
        return output.cpu()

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

            graph, output = self._capture_decoder(run, clips.device)
            self.decoders[key] = inputs, positions, graph, output
        graph.replay()
        hop = decoder.samples_per_frame
        audio = output[0, :, : total * hop].cpu()
        return [audio[:, i * hop : (i + n) * hop] for i, n in zip(starts, lengths, strict=True)]

    def _encode_modernbert(self, inputs, has_reference, has_voice, has_style):
        m = self.model
        text = _modernbert(
            m.pretrained_text_backbone.backbone,
            inputs["text_ids"],
            inputs["text_mask"],
            paged=self.paged,
            dense=self.fused and not self.mx_paged,
        )
        text = m.text_norm(m.text_encoder.project(text, inputs["text_mask"]))
        names = [k for k, enabled in (("voice", has_voice), ("style", has_style)) if enabled]
        captions = {}
        if names:
            # Voice and style share their backbone, but have separate projectors.
            width = max(inputs[name + "_ids"].shape[1] for name in names)

            def combine(suffix):
                fields = [inputs[name + suffix] for name in names]
                return torch.cat([F.pad(v, (0, width - v.shape[1])) for v in fields])

            states = _modernbert(
                m.pretrained_caption_backbone.backbone,
                combine("_ids"),
                combine("_mask"),
                paged=self.paged,
                dense=self.fused and not self.mx_paged,
            )
            captions = dict(zip(names, states.chunk(len(names)), strict=True))

        def project(name, encoder, norm):
            mask = inputs[name + "_mask"]
            if name not in captions:
                return text.new_zeros(*mask.shape, m.cfg.caption_dim)
            return norm(encoder.project(captions[name][:, : mask.shape[1]], mask))

        return m.assemble_conditions(
            inputs,
            text,
            project("voice", m.caption_encoder, m.caption_norm),
            project("style", m.style_encoder, m.style_norm),
            has_reference=has_reference,
            include_prefix=False,
        )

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
        fused_duration = False
        if self.fused and duration_text is not None:
            from .conditioning_graphs import DurationPlan

            predictor = self.model.duration_predictor
            fused_duration = DurationPlan.supports(predictor, batch)
            if fused_duration and self.duration_plan is None:
                if not (predictor.bracket_codes != 0).any():
                    raise RuntimeError("Duration bracket code table is empty")
                self.duration_plan = DurationPlan(predictor)
        meta = (
            self._duration_layout(*duration_text)
            if duration_text is not None and not fused_duration
            else None
        )
        key = (
            duration_text is not None,
            meta is not None,
            fused_duration,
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
                cfg = self.model.pretrained_text_backbone.backbone.config
                if (
                    self.packed
                    and cfg.model_type == "modernbert"
                    and cfg.hidden_size // cfg.num_attention_heads == 64
                ):
                    states = self._encode_modernbert(inputs, has_reference, has_voice, has_style)
                else:
                    states = self.model.encode_conditions(
                        inputs,
                        include_prefix=False,
                        has_reference=has_reference,
                        has_voice=has_voice,
                        has_style=has_style,
                    )
                frames = None
                if fused_duration:
                    frames = self.duration_plan(
                        self.model.duration_predictor, states, inputs["text_ids"]
                    )
                elif duration_text is not None:
                    frames = self._duration(states, inputs.get("layout"))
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
        # The duration predictor needs placeholders, but sampling only needs actual conditions.
        speaker = 0
        if getattr(self.model, "speaker_inversion", None) is not None:
            speaker = output.speaker.shape[1]
        elif has_reference:
            # Keep the original statistics for RF's noise guidance, including the CLS token.
            patch = self.model.cfg.speaker_patch_size
            speaker = 1 + (batch["ref_mask"].shape[1] + patch - 1) // patch
        voice = batch["voice_mask"].shape[1] if has_voice else 0
        style = batch["style_mask"].shape[1] if has_style else 0
        return Conditions(
            output.text[:, : batch["text_ids"].shape[1]],
            batch["text_mask"],
            output.speaker[:, :speaker],
            output.speaker_mask[:, :speaker],
            output.voice[:, :voice],
            batch["voice_mask"][:, :voice],
            output.style[:, :style],
            batch["style_mask"][:, :style],
            output.prefix[:, :0],
            output.prefix_mask[:, :0],
            output.prefix_positions[:, :0],
            output.target_start,
        ), log_frames

    def modulations(self, times: torch.Tensor, schedule: tuple) -> torch.Tensor:
        """Time, shift, scale and gate are shared by all rows of every CFG phase."""
        if self.schedule != schedule:
            delta = None
            if self.model.cfg.flow_parameterization == "meanflow":
                delta = times[:-1] - times[1:]
            elif not self.fused or self.model.dtype == torch.bfloat16:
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
            if self.fused:
                # The fused norm consumes the scale factor directly.
                self.table[:, :, 1::3].add_(1)
            self.schedule = schedule
        return self.table

    def bind(
        self,
        conditions: Conditions,
        mask: torch.Tensor,
        *,
        shared_rows: int | None = None,
        tag_rows: int = 0,
        speaker_kv_scale: float | None = None,
        speaker_kv_max_layers: int | None = None,
    ) -> _Velocity:
        tokens = 0
        if self.packed and mask.shape[0] == 1:
            tokens = _width(mask.shape[1])
        elif self.packed:
            tokens = max(64, (int(mask.sum()) + 63) // 64 * 64)
        shared = self.packed and shared_rows
        context_rows = shared_rows if shared else mask.shape[0]
        if not shared:
            tag_rows = 0
        scale_speaker = speaker_kv_scale is not None
        key = (
            mask.shape[0],
            _width(mask.shape[1]),
            tokens,
            context_rows,
            tag_rows,
            scale_speaker,
        ) + tuple(
            _width(getattr(conditions, f.name).shape[1])
            for f in fields(conditions)
            if f.name.endswith("_mask")
        )
        # Duration prediction and decoder replay never need the sampler weights.
        if self._pack_needed:
            self._pack_sampler_weights()
            self._pack_needed = False
        entry = self.entries.get(key)
        if entry is None:
            if len(self.entries) == _SAMPLER_CACHE_ENTRIES:
                self.entries.popitem(last=False)
            entry = _Velocity(self.model, conditions, mask, scale_speaker=scale_speaker)
            entry.load(conditions, mask, speaker_kv_scale, speaker_kv_max_layers)
            current = torch.cuda.current_stream(mask.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                entry.capture(
                    self.model,
                    self.pool,
                    tokens=tokens,
                    context_rows=context_rows,
                    tag_rows=tag_rows,
                    paged=self.paged,
                    fused=self.fused,
                    mx_paged=self.mx_paged,
                    model_fp16_accum=self.model_fp16_accum,
                    model_deterministic=self.model_deterministic,
                    projections=self.projections,
                    project_context=self._project_context,
                    warmup=not self.entries,
                )
            current.wait_stream(self.stream)
            self.entries[key] = entry
        else:
            self.entries.move_to_end(key)
            entry.load(conditions, mask, speaker_kv_scale, speaker_kv_max_layers)
        entry.project.replay()
        return entry
