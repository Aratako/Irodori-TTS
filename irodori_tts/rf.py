"""Rectified flow: training-time interpolation and timesteps, and the Euler sampler with
classifier-free guidance.

Flow time t runs from 1 (noise) to 0 (data): ``x_t = (1 - t) * x0 + t * noise`` and the
model predicts the velocity ``noise - x0``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import torch

from .conditions import CONDITION_NAMES, Conditions
from .guidance import CfgGuidance
from .kernels.flash import prefer_flash_attention
from .model import ContextKV, TextToLatentRFDiT
from .speaker_inversion import SPEAKER_INVERSION_UNCOND_MODES
from .velocity_graphs import VelocityGraphs

# Sampling starts just below t=1.
_INITIAL_T = 0.999


def _make_rng(seed: int, device: torch.device) -> tuple[torch.Generator, torch.device]:
    # MPS generators are not available on some PyTorch builds; use CPU generator as fallback.
    try:
        return torch.Generator(device=device).manual_seed(seed), device
    except RuntimeError:
        return torch.Generator(device="cpu").manual_seed(seed), torch.device("cpu")


def draw_initial_noise(
    seed: int,
    shape: tuple[int, int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Generator, torch.device]:
    """Standard normal noise of ``shape`` from a generator seeded with ``seed``. Also
    returns the generator and the device it draws on, for further draws of the same
    stream."""
    rng, rng_device = _make_rng(seed=seed, device=device)
    noise = torch.randn(shape, device=rng_device, dtype=dtype, generator=rng)
    if rng_device != device:
        noise = noise.to(device=device)
    return noise, rng, rng_device


def sample_stratified_logit_normal_t(
    batch_size: int,
    device: torch.device,
    mean: float = 0.0,
    std: float = 1.0,
    t_min: float = 1e-3,
    t_max: float = 0.999,
) -> torch.Tensor:
    """
    Stratified sampling for logit-normal timesteps.

    u ~ stratified U(0, 1), z = mean + std * Phi^{-1}(u), t = sigmoid(z)
    """
    if batch_size <= 0:
        return torch.empty((0,), device=device)
    u = (
        torch.arange(batch_size, device=device, dtype=torch.float32)
        + torch.rand(batch_size, device=device)
    ) / float(batch_size)
    u = u.clamp(1e-6, 1.0 - 1e-6)
    # Phi^{-1}(u) = sqrt(2) * erfinv(2u - 1)
    z = torch.erfinv(2.0 * u - 1.0) * (2.0**0.5)
    z = z * std + mean
    t = torch.sigmoid(z)
    # Randomize assignment order so dataset ordering does not correlate with t bins.
    t = t[torch.randperm(batch_size, device=device)]
    return t.clamp(min=t_min, max=t_max)


def rf_interpolate(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Straight line interpolation x_t = (1-t) x0 + t z for x0, z (B, S, D) and t (B,)."""
    return (1.0 - t[:, None, None]) * x0 + t[:, None, None] * noise


def rf_velocity_target(x0: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """For x_t = (1-t) x0 + t z, the velocity is d/dt x_t = z - x0."""
    return noise - x0


def temporal_score_rescale(
    v_pred: torch.Tensor,
    x_t: torch.Tensor,
    t: float | torch.Tensor,
    rescale_k: float,
    rescale_sigma: float,
) -> torch.Tensor:
    """
    Temporal score rescaling from https://arxiv.org/pdf/2510.01184.
    """
    t_value = float(t.item()) if isinstance(t, torch.Tensor) else float(t)
    if t_value >= 1.0:
        return v_pred
    one_minus_t = 1.0 - t_value
    snr = (one_minus_t * one_minus_t) / (t_value * t_value)
    sigma_sq = float(rescale_sigma) * float(rescale_sigma)
    ratio = (snr * sigma_sq + 1.0) / (snr * sigma_sq / float(rescale_k) + 1.0)
    return (ratio * (one_minus_t * v_pred + x_t) - x_t) / one_minus_t


def scale_speaker_kv(
    context_kv: ContextKV,
    scale: float,
    max_layers: int | None = None,
) -> None:
    """
    In-place scaling of the speaker keys/values of projected contexts
    (``model.project_context``), in the first ``max_layers`` blocks or in all of them.
    """
    if max_layers is None:
        n_layers = len(context_kv)
    else:
        n_layers = max(0, min(int(max_layers), len(context_kv)))
    for i in range(n_layers):
        layer_kv = context_kv[i]
        if len(layer_kv) < 4:
            raise ValueError(
                f"Expected at least 4 tensors in context KV cache entry, got {len(layer_kv)}"
            )
        k_speaker = layer_kv[2]
        v_speaker = layer_kv[3]
        k_speaker.mul_(scale)
        v_speaker.mul_(scale)


def _time_schedule(
    num_steps: int, mode: str, sway_coeff: float, device: torch.device
) -> torch.Tensor:
    """Flow times of the Euler steps, (num_steps + 1,), strictly decreasing to 0."""
    mode_norm = str(mode).strip().lower()
    sway_coeff_value = float(sway_coeff)
    if not math.isfinite(sway_coeff_value):
        raise ValueError(f"sway_coeff must be finite, got {sway_coeff!r}.")
    if mode_norm == "linear":
        u = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    elif mode_norm == "nonuniform":
        if num_steps != 24:
            raise ValueError("t_schedule_mode='nonuniform' requires num_steps=24.")
        # Keep the first 14 and last two intervals of the 40-step grid. Combining
        # triples in between still lands on the default CFG boundary at index 20.
        grid = torch.linspace(0.0, 1.0, 41, device=device)
        u = torch.cat((grid[:14], grid[14:38:3], grid[38:]))
    elif mode_norm == "sway":
        # F5-TTS-style Sway Sampling. Negative sway_coeff densifies the noise
        # side of the schedule (early steps); positive densifies the data side.
        u = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        u = u + sway_coeff_value * (torch.cos(0.5 * math.pi * u) + u - 1.0)
        u = u.clamp(0.0, 1.0)
    else:
        raise ValueError(
            f"Unsupported t_schedule_mode={mode!r}. Expected 'linear', 'nonuniform' or 'sway'."
        )
    t_schedule = (1.0 - u) * _INITIAL_T
    if not bool(torch.all(t_schedule[:-1] > t_schedule[1:]).item()):
        raise ValueError("t_schedule must be strictly decreasing; adjust num_steps or sway_coeff.")
    return t_schedule


def _tag_coefficients(guidance: CfgGuidance, text_scale: float, times: list[float]) -> list[float]:
    """Per-step coefficient of the tag difference (full - untagged).

    text*(full-null) + (tag_t-text_t)*(full-untagged) decomposes text CFG into
    text_t*(untagged-null) + tag_t*(full-untagged), with per-step scales that are zero
    outside each interval. This is (tag_t - text_t).
    """
    tag_start = guidance.tag_start
    return [
        (guidance.scale_tag if tag_start <= t_value <= guidance.max_t else 0.0)
        - (text_scale if guidance.min_t <= t_value <= guidance.max_t else 0.0)
        for t_value in times
    ]


class _PackedBranches(NamedTuple):
    """The conditioned branch followed by the dropped branches of one set of guided
    conditions, concatenated along the batch axis for a single forward pass."""

    key: str
    conditions: Conditions
    # Row of the sampled batch behind each packed row; None when every branch has all rows.
    rows: torch.Tensor | None
    sizes: list[int]
    latent_mask: torch.Tensor


def _pack_branches(
    names: tuple[str, ...],
    cond: Conditions,
    dropped: dict[str, Conditions],
    latent_mask: torch.Tensor,
    tag_rows: torch.Tensor | None,
    device: torch.device,
) -> _PackedBranches:
    batch_size = cond.text.shape[0]
    sizes = [batch_size] * (1 + len(names))
    rows = None
    if "tag" in names and tag_rows is not None:
        # The last (tag-drop) branch contains only the tagged rows.
        base_rows = torch.arange(batch_size, device=device).repeat(len(names))
        rows = torch.cat((base_rows, tag_rows))
        sizes[-1] = tag_rows.numel()
    return _PackedBranches(
        key="packed:" + ",".join(names),
        conditions=Conditions.cat([cond] + [dropped[name] for name in names]),
        rows=rows,
        sizes=sizes,
        latent_mask=latent_mask.repeat(len(sizes), 1) if rows is None else latent_mask[rows],
    )


class _CapturedVelocity(NamedTuple):
    graph: torch.cuda.CUDAGraph
    x: torch.Tensor
    tau: torch.Tensor
    mask: torch.Tensor
    output: torch.Tensor


def _cuda_graph_evaluator(evaluate, device):
    """One graph per CFG branch, local to this sampling call and its condition/KV tensors."""
    stream = torch.cuda.Stream(device=device)
    warmed = set()
    captures = {}

    def run(name, x, tau, mask):
        if name not in warmed:
            current = torch.cuda.current_stream(device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                velocity = evaluate(name, x, tau, mask)
            current.wait_stream(stream)
            velocity.record_stream(current)
            warmed.add(name)
            return velocity

        captured = captures.get(name)
        if captured is None:
            static_x, static_tau = x.clone(), tau.clone()
            with torch.cuda.device(device):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = evaluate(name, static_x, static_tau, mask)
            # Keep even the mask alive: alternating tag guidance can pass an indexed copy.
            captured = captures[name] = _CapturedVelocity(graph, static_x, static_tau, mask, output)
        else:
            captured.x.copy_(x)
            captured.tau.copy_(tau)
        captured.graph.replay()
        return captured.output.clone()

    return run


@torch.inference_mode()
def sample_euler_rf_cfg(
    model: TextToLatentRFDiT,
    conditions: Conditions,
    latent_mask: torch.Tensor,
    *,
    guidance: CfgGuidance | None = None,
    cfg_guidance_mode: str = "independent",
    num_steps: int = 40,
    seed: int = 0,
    initial_noise: torch.Tensor | None = None,
    untagged_text: tuple[torch.Tensor, torch.Tensor] | None = None,
    speaker_uncond_mode: str = "mask",
    truncation_factor: float | None = None,
    rescale_k: float | None = None,
    rescale_sigma: float | None = None,
    use_context_kv_cache: bool = True,
    rf_cuda_graph: bool = False,
    velocity_graphs: VelocityGraphs | None = None,
    speaker_kv_scale: float | None = None,
    speaker_kv_max_layers: int | None = None,
    speaker_kv_min_t: float | None = None,
    t_schedule_mode: str = "linear",
    sway_coeff: float = -1.0,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """
    Euler sampling over the RF ODE with CFG on text, speaker, voice and style.

    ``latent_mask`` (B, S) marks the frames to generate in each row. The start is
    ``initial_noise`` (B, S, latent_dim) or, without it, noise drawn from ``seed``.

    ``guidance`` holds the scale and interval of every condition (default:
    ``CfgGuidance()``). A condition is guided only if its scale is positive and some row
    has it. ``cfg_guidance_mode`` is "independent" (every guided condition at every step,
    in one packed forward) or "alternating" (one guided condition per step, in turn).

    ``untagged_text`` are the transcript states and mask without tags, same shape as
    ``conditions.text`` / ``text_mask``, with an empty mask for rows that have no tags.
    With it, tags are guided by their own scale and interval (see ``CfgGuidance``).

    ``speaker_uncond_mode="noise"`` replaces the speaker states of the speaker-dropped
    branch with noise instead of masking them. ``speaker_kv_scale`` scales the speaker
    keys/values of the first ``speaker_kv_max_layers`` blocks (all without it) while
    ``t >= speaker_kv_min_t`` (for the whole run without it).

    step_callback, when given, is called as (completed_steps, num_steps) before each step and
    once after the last one. An exception it raises aborts sampling.

    Returns:
      latent sequence, shape (B, S, latent_dim)
    """
    guidance = CfgGuidance() if guidance is None else guidance
    device = model.device
    dtype = model.dtype
    cond = conditions
    batch_size = cond.text.shape[0]

    if initial_noise is None:
        x_t, rng, rng_device = draw_initial_noise(
            seed,
            (batch_size, latent_mask.shape[1], model.cfg.latent_dim),
            device=device,
            dtype=dtype,
        )
    else:
        x_t = initial_noise.to(device=device, dtype=dtype)
    if truncation_factor is not None:
        x_t = x_t * float(truncation_factor)

    for name in ("min_t", "max_t", "min_t_voice", "min_t_style", "min_t_tag"):
        value = getattr(guidance, name)
        if not math.isfinite(float(value)):
            raise ValueError(f"cfg_{name} must be finite, got {value!r}.")
    speaker_uncond_mode = str(speaker_uncond_mode).strip().lower()
    if speaker_uncond_mode not in SPEAKER_INVERSION_UNCOND_MODES:
        raise ValueError(
            f"speaker_uncond_mode must be one of {sorted(SPEAKER_INVERSION_UNCOND_MODES)}, "
            f"got {speaker_uncond_mode!r}"
        )
    if initial_noise is not None and speaker_uncond_mode == "noise":
        raise ValueError(
            "initial_noise cannot be combined with speaker_uncond_mode='noise', "
            "which draws from the per-call RNG."
        )
    cfg_guidance_mode = str(cfg_guidance_mode).strip().lower()
    if cfg_guidance_mode not in {"independent", "alternating"}:
        raise ValueError(
            f"Unsupported cfg_guidance_mode={cfg_guidance_mode!r}. "
            "Expected one of: independent, alternating."
        )
    independent = cfg_guidance_mode == "independent"

    t_schedule = _time_schedule(num_steps, t_schedule_mode, sway_coeff, device)
    host_schedule = t_schedule.cpu()
    times = host_schedule[:-1].tolist()

    # Guided conditions with their scales, and the branch that drops each of them.
    scales = {
        name: float(getattr(guidance, "scale_" + name))
        for name in CONDITION_NAMES
        if getattr(guidance, "scale_" + name) > 0 and bool(getattr(cond, name + "_mask").any())
    }
    dropped = {name: cond.drop(name) for name in CONDITION_NAMES}
    tag_coefs = _tag_coefficients(guidance, scales.get("text", 0.0), times)
    # Rows of the tag branch when only some rows have tags; None: all rows.
    tag_rows = None
    if untagged_text is not None and any(tag_coefs):
        rows = torch.nonzero(untagged_text[1].any(dim=1), as_tuple=True)[0]
        if rows.numel():
            scales["tag"] = guidance.scale_tag
            plain = replace(cond, text=untagged_text[0], text_mask=untagged_text[1])
            if rows.numel() != batch_size:
                tag_rows = rows
                plain = plain.index(rows)
            dropped["tag"] = plain
    if speaker_uncond_mode == "noise" and cond.speaker_mask.any():
        noise = torch.randn(cond.speaker.shape, device=rng_device, dtype=dtype, generator=rng).to(
            device
        )
        # Replace only valid speaker tokens. Missing references and padding stay masked.
        dropped["speaker"] = replace(
            cond,
            speaker=noise * cond.speaker.std().clamp_min(1e-6),
            speaker_mask=cond.speaker_mask,
        )

    # Conditions guided at each step; the tag term is active where its coefficient is nonzero.
    min_t = {
        "text": float(guidance.min_t),
        "speaker": float(guidance.min_t),
        "voice": float(guidance.min_t_voice),
        "style": float(guidance.min_t_style),
    }
    active_per_step = [
        tuple(
            name
            for name in scales
            if (tag_coefs[i] != 0.0 if name == "tag" else min_t[name] <= t_value <= guidance.max_t)
        )
        for i, t_value in enumerate(times)
    ]
    # Both text differences belong to the same turn in alternating mode.
    alternating_names = [
        name for name in CONDITION_NAMES if name in scales or (name == "text" and "tag" in scales)
    ]

    # Independent CFG packs only the branches active at a step; one bundle (and KV
    # cache) per distinct active set, so inactive branches cost nothing.
    packs: dict[tuple[str, ...], _PackedBranches] = {}
    bundles = {"cond": cond}
    if independent:
        for names in dict.fromkeys(names for names in active_per_step if names):
            packs[names] = _pack_branches(names, cond, dropped, latent_mask, tag_rows, device)
        bundles.update({pack.key: pack.conditions for pack in packs.values()})
    else:
        bundles.update({name: dropped[name] for name in scales})
    use_cache = bool(use_context_kv_cache or speaker_kv_scale is not None)
    reuse = velocity_graphs is not None and rf_cuda_graph and use_cache
    context_kv = {
        name: model.project_context(bundle) if use_cache and not reuse else None
        for name, bundle in bundles.items()
    }
    if speaker_kv_scale is not None and not reuse:
        for kv in context_kv.values():
            scale_speaker_kv(kv, float(speaker_kv_scale), speaker_kv_max_layers)
    speaker_kv_active = speaker_kv_scale is not None

    fuse_step = (
        reuse
        and independent
        and (velocity_graphs.fused or (velocity_graphs.paged and prefer_flash_attention(device)))
        and tag_rows is None
        and (rescale_k is None or rescale_sigma is None)
    )
    if fuse_step:
        from .kernels.triton.shared.guidance import guided_step

        # TorchOps multiplies by a zero-dimensional time tensor, rounding the
        # step to the activation dtype. FusedOps uses the full FP32 scalar.
        steps = host_schedule.diff()
        if not velocity_graphs.fused:
            steps = steps.to(dtype)
        step_sizes = steps.tolist()

    if reuse:
        # Each CFG phase shares one row of the modulation table across its branches.
        table = velocity_graphs.modulations(t_schedule, (num_steps, t_schedule_mode, sway_coeff))
        # The tag-drop branch is last and can contain only a subset of the batch.
        # It needs its own text states. Other mask-only branches share the base rows.
        shared_rows = batch_size if independent and speaker_uncond_mode == "mask" else None
        tag_sizes = {p.key: p.sizes[-1] for names, p in packs.items() if "tag" in names}
        phase = velocity = None

        def evaluate(name, x, modulation, mask):
            nonlocal phase, velocity
            if phase != (name, speaker_kv_active):
                velocity = velocity_graphs.bind(
                    bundles[name],
                    mask,
                    shared_rows=shared_rows,
                    tag_rows=tag_sizes.get(name, 0),
                    speaker_kv_scale=speaker_kv_scale if speaker_kv_active else None,
                    speaker_kv_max_layers=speaker_kv_max_layers,
                )
                phase = (name, speaker_kv_active)
            return velocity(x, modulation, borrow=fuse_step)

    else:

        def evaluate(name, x, tau, mask):
            return model.velocity(
                x.to(dtype), tau, bundles[name], mask, context_kv=context_kv[name]
            )

        if rf_cuda_graph and device.type == "cuda" and torch.version.hip is None:
            evaluate = _cuda_graph_evaluator(evaluate, device)

    def branch_velocities(active, x_t, tt):
        if not active:
            return evaluate("cond", x_t, tt, latent_mask)
        pack = packs[active]
        mult = len(pack.sizes)
        if not reuse:
            tt = tt.repeat(mult) if pack.rows is None else tt[pack.rows]
        if pack.rows is not None:
            inputs = x_t[pack.rows]
        elif batch_size == 1 and reuse:
            inputs = x_t.expand(mult, -1, -1)
        else:
            inputs = x_t.repeat(mult, 1, 1)
        return evaluate(pack.key, inputs, tt, pack.latent_mask)

    def independent_velocity(i, active, x_t, tt):
        velocities = branch_velocities(active, x_t, tt).split(packs[active].sizes, dim=0)
        v = velocities[0]
        for name, dropped_velocity in zip(active, velocities[1:], strict=True):
            scale = tag_coefs[i] if name == "tag" else scales[name]
            if name == "tag" and tag_rows is not None:
                correction = scale * (velocities[0][tag_rows] - dropped_velocity)
                v = v.index_add(0, tag_rows, correction)
            else:
                v = v + scale * (velocities[0] - dropped_velocity)
        return v

    def alternating_velocity(i, active, x_t, tt):
        full = v = evaluate("cond", x_t, tt, latent_mask)
        # Alternate among the conditions guided at this step, so a condition
        # outside its interval never takes the turn of an active one. The tag
        # term rides on the text turn.
        turns = [
            name
            for name in alternating_names
            if name in active or (name == "text" and "tag" in active)
        ]
        name = turns[i % len(turns)]
        if name in active:
            v = v + scales[name] * (full - evaluate(name, x_t, tt, latent_mask))
        if name == "text" and "tag" in active:
            if tag_rows is None:
                v = v + tag_coefs[i] * (full - evaluate("tag", x_t, tt, latent_mask))
            else:
                plain = evaluate(
                    "tag", x_t[tag_rows], tt if reuse else tt[tag_rows], latent_mask[tag_rows]
                )
                v = v.index_add(0, tag_rows, tag_coefs[i] * (full[tag_rows] - plain))
        return v

    for i in range(num_steps):
        if step_callback is not None:
            step_callback(i, num_steps)
        t = t_schedule[i]
        t_next = t_schedule[i + 1]
        tt = table[i] if reuse else t.to(dtype).expand(batch_size)

        if speaker_kv_active and speaker_kv_min_t is not None and times[i] < speaker_kv_min_t:
            if not reuse:
                for kv in context_kv.values():
                    scale_speaker_kv(kv, 1.0 / float(speaker_kv_scale), speaker_kv_max_layers)
            speaker_kv_active = False

        active = active_per_step[i]
        if fuse_step:
            # Consume the graph output before another phase can overwrite it.
            velocities = branch_velocities(active, x_t, tt)
            factors = tuple(
                float(tag_coefs[i] if name == "tag" else scales[name]) for name in active
            )
            x_t = guided_step(x_t, velocities, factors, step_sizes[i])
            continue
        if not active:
            v = evaluate("cond", x_t, tt, latent_mask)
        elif independent:
            v = independent_velocity(i, active, x_t, tt)
        else:
            v = alternating_velocity(i, active, x_t, tt)

        if rescale_k is not None and rescale_sigma is not None:
            v = temporal_score_rescale(
                v_pred=v,
                x_t=x_t,
                t=t,
                rescale_k=float(rescale_k),
                rescale_sigma=float(rescale_sigma),
            )

        x_t = x_t + v * (t_next - t)

    if step_callback is not None:
        step_callback(num_steps, num_steps)
    return x_t
