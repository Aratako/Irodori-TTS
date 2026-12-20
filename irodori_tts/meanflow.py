"""MeanFlow distillation: interval sampling, the teacher's guided rollout target, the
loss, and the few-step sampler of the distilled model.

A MeanFlow model predicts the average velocity over an interval of flow time, from ``t``
down to ``r = t - delta_t`` (t=1 is noise), so one evaluation replaces several Euler steps
of the RF teacher. The teacher's classifier-free guidance is part of the target; the
student is sampled without guidance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import torch

from .conditions import CONDITION_NAMES, Conditions
from .guidance import CfgGuidance
from .model import ContextKV, TextToLatentRFDiT
from .velocity_graphs import VelocityGraphs


def sample_meanflow_interval(
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    logit_mean: float = 0.4,
    logit_std: float = 1.0,
    anchor_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample Irodori-time intervals r <= t and formula-anchor indicators."""
    first = torch.sigmoid(
        torch.randn(batch_size, device=device, dtype=dtype) * float(logit_std) + float(logit_mean)
    )
    second = torch.sigmoid(
        torch.randn(batch_size, device=device, dtype=dtype) * float(logit_std) + float(logit_mean)
    )
    r = torch.minimum(first, second)
    t = torch.maximum(first, second)
    anchor_mask = torch.rand(batch_size, device=device) < float(anchor_prob)
    r = torch.where(anchor_mask, t, r)
    return r, t, t - r, anchor_mask


def _gather_context_kv(context_kv: ContextKV, index: torch.Tensor) -> ContextKV:
    return [
        tuple(value.index_select(0, index.to(device=value.device)) for value in layer)
        for layer in context_kv
    ]


def _tag_coefficient(guidance: CfgGuidance, text_scale: float, tau: torch.Tensor) -> torch.Tensor:
    """Coefficient (tag_t - text_t) of the tag difference (full - untagged) at times
    ``tau``: each scale is zero outside its interval, so tags lose guidance between
    ``min_t`` and ``min_t_tag``."""
    in_tag = (tau >= guidance.tag_start) & (tau <= float(guidance.max_t))
    in_text = (tau >= float(guidance.min_t)) & (tau <= float(guidance.max_t))
    return float(guidance.scale_tag) * in_tag.float() - text_scale * in_text.float()


class _ChunkBranches(NamedTuple):
    """Conditions of one rollout chunk of C rows, R of which have a tag branch."""

    # The chunk's rows (C).
    conditions: Conditions
    # Those R rows with their tag-free transcript, or None.
    plain: Conditions | None
    # ``conditions`` followed by ``plain`` (C + R): the rows every packed branch is
    # gathered from.
    pool: Conditions
    # For each chunk row, the pool row of its tag-free transcript, or None.
    tag_source: torch.Tensor | None
    # Projected contexts of the pool, and its ``conditions`` and ``plain`` parts.
    pool_kv: ContextKV
    base_kv: ContextKV
    tag_kv: ContextKV | None


def _chunk_branches(
    teacher: TextToLatentRFDiT,
    conditions: Conditions,
    untagged: tuple[torch.Tensor, torch.Tensor] | None,
    tag_active: torch.Tensor | None,
) -> _ChunkBranches:
    """Encode the tag-free transcripts of the rows in ``tag_active`` and project every
    context once for the whole rollout of the chunk."""
    chunk_size = conditions.text.shape[0]
    pool, plain, tag_source = conditions, None, None
    if tag_active is not None:
        rows = torch.nonzero(tag_active, as_tuple=True)[0]
        if rows.numel():
            ids, mask = untagged
            conditions, text, text_mask = teacher.encode_untagged_text(conditions, ids, mask, rows)
            plain = replace(conditions.index(rows), text=text, text_mask=text_mask)
            pool = Conditions.cat([conditions, plain])
            tag_source = torch.zeros(chunk_size, dtype=torch.long, device=rows.device)
            tag_source[rows] = chunk_size + torch.arange(rows.numel(), device=rows.device)

    # Ordinary drop branches share base KV. Tag-drop rows have their own
    # text states and KV. Each source is projected once per rollout chunk.
    pool_kv = teacher.project_context(pool)
    base_kv, tag_kv = pool_kv, None
    if plain is not None:
        base_kv = [tuple(value[:chunk_size] for value in layer) for layer in pool_kv]
        tag_kv = [tuple(value[chunk_size:] for value in layer) for layer in pool_kv]
    return _ChunkBranches(conditions, plain, pool, tag_source, pool_kv, base_kv, tag_kv)


def _pack_teacher_branches(pool, tasks, base_index, tag_source, *, include_base):
    """Pack branches using separate indices for noisy latents and cached conditions."""
    rows = [task[1] for task in tasks]
    if include_base:
        rows.insert(0, base_index)
    sample_index = rows[0] if len(rows) == 1 else torch.cat(rows)

    source_index = sample_index
    if any(name == "tag" for name, _, _ in tasks):
        sources = [tag_source[index] if name == "tag" else index for name, index, _ in tasks]
        if include_base:
            sources.insert(0, base_index)
        source_index = torch.cat(sources)
    packed = pool.index(source_index)
    start = base_index.numel() if include_base else 0
    for name, active_index, _ in tasks:
        end = start + active_index.numel()
        if name != "tag":
            getattr(packed, name + "_mask")[start:end] = False
        start = end
    return packed, sample_index, source_index


# One guidance term of a rollout step: the condition (or "tag"), the chunk rows it applies
# to and the weight of each of those rows.
_GuidanceTask = tuple[str, torch.Tensor, torch.Tensor]


def _guidance_tasks(weights: dict[str, torch.Tensor]) -> list[_GuidanceTask]:
    """The terms with a nonzero weight in some row, reduced to those rows."""
    tasks = []
    for name, weight in weights.items():
        active_index = torch.nonzero(weight, as_tuple=False).squeeze(-1)
        if active_index.numel():
            tasks.append((name, active_index, weight.index_select(0, active_index)))
    return tasks


def _guided_velocity(
    evaluate: Callable[..., torch.Tensor],
    branches: _ChunkBranches,
    tasks: list[_GuidanceTask],
    z: torch.Tensor,
    tau: torch.Tensor,
    latent_mask: torch.Tensor,
    *,
    branch_batch_size: int,
    fuse_base_branch: bool,
) -> torch.Tensor:
    """Guided velocity of one rollout step: the conditioned velocity plus, for every task,
    weight * (conditioned - dropped) on the task's rows. Dropped branches are evaluated
    ``branch_batch_size`` tasks per forward, each packed down to its active rows."""
    chunk_size = z.shape[0]
    base_index = torch.arange(chunk_size, device=z.device)
    if not fuse_base_branch or not tasks:
        v_base = evaluate(branches.conditions, z, tau, latent_mask, branches.base_kv)
        guided = v_base.clone()

    for task_start in range(0, len(tasks), branch_batch_size):
        task_group = tasks[task_start : task_start + branch_batch_size]
        group_sizes = [task[1].numel() for task in task_group]
        include_base = fuse_base_branch and task_start == 0
        name, group_index, _ = task_group[0]
        single = len(task_group) == 1
        reuse_chunk = single and not include_base and group_sizes[0] == chunk_size
        if single and name == "tag" and group_sizes[0] == branches.plain.text.shape[0]:
            # The tag rows are appended to the pool in sample order.
            group_conditions, group_kv = branches.plain, branches.tag_kv
            if include_base:
                group_conditions, group_kv = branches.pool, branches.pool_kv
                group_index = torch.cat([base_index, group_index])
        elif reuse_chunk and name != "tag":
            group_conditions = branches.conditions.drop(name)
            group_kv = branches.base_kv
        else:
            group_conditions, group_index, source_index = _pack_teacher_branches(
                branches.pool,
                task_group,
                base_index,
                branches.tag_source,
                include_base=include_base,
            )
            group_kv = _gather_context_kv(branches.pool_kv, source_index)
        dropped_velocity = evaluate(
            group_conditions,
            z if reuse_chunk else z.index_select(0, group_index),
            tau if reuse_chunk else tau.index_select(0, group_index),
            latent_mask if reuse_chunk else latent_mask.index_select(0, group_index),
            group_kv,
        )
        if include_base:
            v_base, dropped_velocity = dropped_velocity.split([chunk_size, sum(group_sizes)])
            guided = v_base.clone()
        for task, velocity in zip(
            task_group,
            dropped_velocity.split(group_sizes, dim=0),
            strict=True,
        ):
            active_index, active_weight = task[1], task[2]
            contribution = active_weight[:, None, None] * (
                v_base.index_select(0, active_index) - velocity
            )
            guided.index_add_(0, active_index, contribution)
    return guided


@torch.no_grad()
def compute_teacher_meanflow_target(
    *,
    teacher: TextToLatentRFDiT,
    x_t: torch.Tensor,
    t: torch.Tensor,
    r: torch.Tensor,
    conditions: Conditions,
    latent_mask: torch.Tensor,
    guidance: CfgGuidance,
    untagged_tokens: tuple[torch.Tensor, torch.Tensor] | None,
    teacher_steps: int = 40,
    sample_chunk_size: int = 8,
    branch_batch_size: int = 1,
    fuse_base_branch: bool = False,
) -> torch.Tensor:
    """Build an FP32 CFG-fused average-velocity target with online Euler rollout.

    For each row the teacher integrates ``x_t`` (B, S, D) from ``t`` to ``r`` (both (B,),
    r <= t) in ``teacher_steps`` guided Euler steps; the target is the displacement
    divided by ``t - r``, zero outside ``latent_mask`` (B, S).

    ``guidance`` is applied as in ``rf.sample_euler_rf_cfg`` (independent mode), per row:
    a condition is guided where the row has it and its time is inside the condition's
    interval.

    untagged_tokens are the (ids, mask) of the tag-dropped transcripts. A tag scale
    that differs from the text scale requires them; with None, tags follow the text.

    ``sample_chunk_size`` rows are rolled out at a time, with ``branch_batch_size``
    dropped branches per teacher forward (``fuse_base_branch`` adds the conditioned branch
    to the first of them).
    """
    if teacher_steps <= 0:
        raise ValueError(f"teacher_steps must be positive, got {teacher_steps}")
    if str(teacher.cfg.flow_parameterization).strip().lower() != "rf_velocity":
        raise ValueError("MeanFlow targets require an RF velocity teacher.")
    if x_t.ndim != 3 or latent_mask.shape != x_t.shape[:2]:
        raise ValueError("x_t must be (B,S,D) and latent_mask must be (B,S).")
    if sample_chunk_size <= 0:
        raise ValueError("sample_chunk_size must be positive.")
    if not 1 <= branch_batch_size <= 5:
        raise ValueError("branch_batch_size must be in [1, 5].")

    text_scale = max(0.0, float(guidance.scale_text))
    tag_scale = float(guidance.scale_tag)
    if tag_scale != text_scale and untagged_tokens is None:
        raise ValueError(
            f"cfg_tag_scale={tag_scale} differs from the text scale {text_scale}: "
            "untagged_tokens are required."
        )
    # Without tag-dropped transcripts tags follow text; train.py provides them whenever
    # the tags need their own branch (TrainConfig.meanflow_needs_untagged_text).
    tag_needed = untagged_tokens is not None and guidance.needs_tag_branch
    scale_by_name = {name: float(getattr(guidance, "scale_" + name)) for name in CONDITION_NAMES}
    min_t_by_name = {
        "text": float(guidance.min_t),
        "speaker": float(guidance.min_t),
        "voice": float(guidance.min_t_voice),
        "style": float(guidance.min_t_style),
    }

    batch_size = x_t.shape[0]
    target = torch.zeros_like(x_t, dtype=torch.float32)
    teacher_velocity = getattr(teacher, "_meanflow_compiled_forward", teacher.velocity)

    with torch.autocast(device_type=x_t.device.type, enabled=False):

        def evaluate(
            bundle: Conditions,
            z_in: torch.Tensor,
            tau: torch.Tensor,
            mask: torch.Tensor,
            context_kv: ContextKV,
        ) -> torch.Tensor:
            return teacher_velocity(z_in, tau, bundle, mask, context_kv=context_kv).float()

        for chunk_start in range(0, batch_size, sample_chunk_size):
            chunk_end = min(chunk_start + sample_chunk_size, batch_size)
            chunk_index = torch.arange(chunk_start, chunk_end, device=x_t.device)
            chunk_conditions = conditions.index(chunk_index)
            chunk_latent_mask = latent_mask.index_select(0, chunk_index)
            x_chunk = x_t.index_select(0, chunk_index).float()
            chunk_t = t.index_select(0, chunk_index).float()
            chunk_r = r.index_select(0, chunk_index).float()
            step = (chunk_r - chunk_t) / float(teacher_steps)
            update_mask = chunk_latent_mask[:, :, None].float()

            untagged = tag_active = None
            if tag_needed:
                untagged = tuple(value[chunk_start:chunk_end] for value in untagged_tokens)
                # A dropped transcript or a rollout whose steps never carry a tag
                # coefficient needs no additional teacher encoding.
                rollout_tau = chunk_t[:, None] + step[:, None] * torch.arange(
                    teacher_steps, device=x_t.device, dtype=chunk_t.dtype
                )
                tag_active = untagged[1].any(1) & chunk_conditions.text_mask.any(1)
                tag_active &= (_tag_coefficient(guidance, text_scale, rollout_tau) != 0).any(1)
            branches = _chunk_branches(teacher, chunk_conditions, untagged, tag_active)
            active_by_name = {
                name: getattr(branches.conditions, name + "_mask").any(dim=1)
                for name in CONDITION_NAMES
            }

            z = x_chunk
            # Accumulate x_t - x_r directly in the zeroed output slice. Small
            # updates can round away in z before the endpoints are subtracted.
            chunk_target = target[chunk_start:chunk_end]
            for step_index in range(teacher_steps):
                tau = chunk_t + step * float(step_index)
                # Per-row weight of every guidance term at this step.
                weights = {}
                for name in CONDITION_NAMES:
                    in_window = (tau >= min_t_by_name[name]) & (tau <= float(guidance.max_t))
                    weights[name] = (
                        in_window.float() * active_by_name[name].float() * scale_by_name[name]
                    )
                if branches.tag_source is not None:
                    # text*(full-null) + (tag_t-text_t)*(full-plain)
                    weights["tag"] = tag_active.float() * _tag_coefficient(
                        guidance, text_scale, tau
                    )
                guided = _guided_velocity(
                    evaluate,
                    branches,
                    _guidance_tasks(weights),
                    z,
                    tau,
                    chunk_latent_mask,
                    branch_batch_size=branch_batch_size,
                    fuse_base_branch=fuse_base_branch,
                )
                update = guided * step[:, None, None] * update_mask
                z = z + update
                chunk_target.sub_(update)
                del update

            delta = (chunk_t - chunk_r).clamp_min(1e-8)
            chunk_target.div_(delta[:, None, None]).mul_(update_mask)

    return target


def adaptive_meanflow_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    power: float = 0.5,
    eps: float = 0.001,
) -> torch.Tensor:
    """Per-utterance adaptive weighted mean-velocity regression loss."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    with torch.autocast(device_type=pred.device.type, enabled=False):
        squared = (pred.float() - target.float()).square().mean(dim=-1)
        weight = valid_mask.float()
        per_sample = (squared * weight).sum(dim=-1) / weight.sum(dim=-1).clamp_min(1.0)
        adaptive = (per_sample.detach() + float(eps)).pow(-float(power))
        return (adaptive * per_sample).mean()


@torch.inference_mode()
def sample_euler_meanflow(
    model: TextToLatentRFDiT,
    conditions: Conditions,
    latent_mask: torch.Tensor,
    *,
    initial_noise: torch.Tensor,
    num_steps: int = 4,
    use_context_kv_cache: bool = True,
    velocity_graphs: VelocityGraphs | None = None,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Linear MeanFlow sampler from flow time 1 to 0 (default: 4 NFE), without guidance.

    ``initial_noise`` (B, S, latent_dim) is the start and ``latent_mask`` (B, S) marks the
    frames to generate in each row. Returns latents of the same shape.

    step_callback, when given, is called as (completed_steps, num_steps) before each step and
    once after the last one. An exception it raises aborts sampling.
    """
    if str(model.cfg.flow_parameterization).strip().lower() != "meanflow":
        raise ValueError("sample_euler_meanflow requires a MeanFlow model.")
    if num_steps <= 0:
        raise ValueError(f"MeanFlow num_steps must be positive, got {num_steps}.")

    device = model.device
    batch_size = conditions.text.shape[0]
    x_t = initial_noise.to(device=device, dtype=model.dtype)
    schedule = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
    step = None
    if velocity_graphs is not None and use_context_kv_cache:
        table = velocity_graphs.modulations(schedule, (num_steps,))
        step = velocity_graphs.bind(conditions, latent_mask)
    else:
        context_kv = model.project_context(conditions) if use_context_kv_cache else None

    for index in range(num_steps):
        if step_callback is not None:
            step_callback(index, num_steps)
        t_value = schedule[index]
        next_value = schedule[index + 1]
        if step is not None:
            velocity = step(x_t, table[index])
        else:
            t_vec = t_value.expand(batch_size)
            delta = (t_value - next_value).expand(batch_size)
            velocity = model.velocity(
                x_t, t_vec, conditions, latent_mask, delta_t=delta, context_kv=context_kv
            )
        x_t = x_t + velocity * (next_value - t_value)
    if step_callback is not None:
        step_callback(num_steps, num_steps)
    return x_t
