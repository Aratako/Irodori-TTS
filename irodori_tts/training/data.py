"""The data pipeline of a training run: train/validation split, samplers, loaders, GPU
prefetch, and the loader position that checkpoints store for a mid-epoch resume."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import DistributedSampler, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from irodori_tts.codec import FRAMES_PER_SECOND
from irodori_tts.config import ModelConfig, TrainConfig
from irodori_tts.dataset import LatentTextDataset, ManifestIndex, TTSCollator
from irodori_tts.tokenizer import PretrainedTextTokenizer
from irodori_tts.training.checkpoints import DATALOADER_STATE_KEY
from irodori_tts.training.distributed import DistributedContext


def split_train_valid_indices(
    *,
    num_samples: int,
    valid_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorted manifest row indices of the training and of the validation split.

    The split is a seeded permutation, so every rank and every resumed run gets the same
    one. At least one row goes to each side.
    """
    if valid_ratio <= 0.0:
        return torch.arange(num_samples, dtype=torch.int64), torch.empty(0, dtype=torch.int64)
    if num_samples < 2:
        raise ValueError(
            f"Validation split requires at least 2 samples in manifest, got {num_samples}."
        )

    valid_count = int(num_samples * valid_ratio)
    valid_count = max(1, valid_count)
    if valid_count >= num_samples:
        valid_count = num_samples - 1

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    perm = torch.randperm(num_samples, generator=generator)
    valid_indices = torch.sort(perm[:valid_count]).values
    train_indices = torch.sort(perm[valid_count:]).values
    if train_indices.numel() == 0 or valid_indices.numel() == 0:
        raise ValueError(
            "Failed to create non-empty train/valid split. "
            f"num_samples={num_samples} valid_ratio={valid_ratio}"
        )
    return train_indices, valid_indices


class LengthGroupedSampler(Sampler[int]):
    """
    Randomly samples the full dataset while grouping nearby-length examples into batches.

    Each epoch starts from a global random permutation. The permutation is split into
    random windows; only examples inside each window are sorted by length, then the
    resulting batches are shuffled again. This avoids a short-to-long curriculum while
    reducing per-batch padding.
    """

    def __init__(
        self,
        lengths: torch.Tensor,
        *,
        batch_size: int,
        window_batches: int,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 0,
        drop_last: bool = True,
    ) -> None:
        if lengths.ndim != 1:
            raise ValueError(f"lengths must be 1D, got shape={tuple(lengths.shape)}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if window_batches <= 0:
            raise ValueError(f"window_batches must be > 0, got {window_batches}")
        if num_replicas <= 0:
            raise ValueError(f"num_replicas must be > 0, got {num_replicas}")
        if not (0 <= rank < num_replicas):
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        self.lengths = lengths.detach().to(device="cpu", dtype=torch.int64).contiguous()
        self.batch_size = int(batch_size)
        self.window_batches = int(window_batches)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _global_batch_size(self) -> int:
        return self.batch_size * self.num_replicas

    def _target_size(self) -> int:
        dataset_size = int(self.lengths.numel())
        global_batch_size = self._global_batch_size()
        if self.drop_last:
            return (dataset_size // global_batch_size) * global_batch_size
        if self.num_replicas == 1:
            return dataset_size
        return ((dataset_size + global_batch_size - 1) // global_batch_size) * global_batch_size

    def __len__(self) -> int:
        target_size = self._target_size()
        if self.num_replicas == 1:
            return target_size
        return target_size // self.num_replicas

    @staticmethod
    def _take_permutation(size: int, *, generator: torch.Generator) -> list[int]:
        if size <= 0:
            return []
        return torch.randperm(size, generator=generator, dtype=torch.int64).tolist()

    def __iter__(self):
        dataset_size = int(self.lengths.numel())
        if dataset_size <= 0:
            return iter(())
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        indices = self._take_permutation(dataset_size, generator=generator)
        target_size = self._target_size()
        if target_size <= 0:
            return iter(())
        if target_size < len(indices):
            indices = indices[:target_size]
        elif target_size > len(indices):
            repeats = target_size - len(indices)
            base_indices = list(indices)
            while repeats > 0:
                take = min(repeats, len(base_indices))
                indices.extend(base_indices[:take])
                repeats -= take

        global_batch_size = self._global_batch_size()
        window_size = max(global_batch_size, self.window_batches * global_batch_size)
        rank_start = self.rank * self.batch_size
        rank_end = rank_start + self.batch_size
        local_indices: list[int] = []

        for window_start in range(0, len(indices), window_size):
            window = indices[window_start : window_start + window_size]
            window.sort(key=lambda idx: int(self.lengths[idx]), reverse=True)
            batches = [
                window[i : i + global_batch_size]
                for i in range(0, len(window), global_batch_size)
                if len(window[i : i + global_batch_size]) > 0
            ]
            batch_order = self._take_permutation(len(batches), generator=generator)
            for batch_index in batch_order:
                batch = batches[batch_index]
                if self.num_replicas > 1 and len(batch) < global_batch_size:
                    continue
                if len(batch) > 1:
                    order = torch.randperm(
                        len(batch),
                        generator=generator,
                        dtype=torch.int64,
                    ).tolist()
                    batch = [batch[i] for i in order]
                local_indices.extend(batch[rank_start:rank_end])

        return iter(local_indices)


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    """A copy of the batch with its tensors on ``device``."""
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _record_batch_stream(batch: dict, stream: torch.cuda.Stream) -> None:
    for value in batch.values():
        if isinstance(value, torch.Tensor):
            value.record_stream(stream)


class CudaPrefetchLoader:
    """Prefetch one batch while checkpointing the position of the batch in training."""

    def __init__(self, loader: StatefulDataLoader, device: torch.device):
        self.loader = loader
        self.device = device
        self._yielded_state = None

    def state_dict(self):
        if self._yielded_state is None:
            return self.loader.state_dict()
        return self._yielded_state

    def __iter__(self):
        stream = torch.cuda.Stream(device=self.device)
        iterator = iter(self.loader)

        def preload():
            cpu_batch = next(iterator, None)
            if cpu_batch is not None:
                with torch.cuda.stream(stream):
                    return move_batch_to_device(cpu_batch, self.device)
            return None

        batch = preload()
        while batch is not None:
            current_stream = torch.cuda.current_stream(self.device)
            current_stream.wait_stream(stream)
            _record_batch_stream(batch, current_stream)
            # Lookahead advances the underlying sampler (even on the last batch,
            # when it marks the iterator finished). Save its position first.
            self._yielded_state = self.loader.state_dict()
            next_batch = preload()
            yield batch
            batch = next_batch


def collect_dataloader_state(
    loader: StatefulDataLoader | CudaPrefetchLoader,
    *,
    distributed: bool,
    rank: int,
    world_size: int,
) -> dict:
    """The loader position of every rank, for a checkpoint. With DDP this is a collective
    call: every rank must make it."""
    local_state = loader.state_dict()
    if not distributed:
        return {
            "version": 1,
            "world_size": 1,
            "rank_states": [local_state],
        }

    rank_states: list[dict | None] = [None for _ in range(world_size)]
    dist.all_gather_object(rank_states, local_state)
    return {
        "version": 1,
        "world_size": int(world_size),
        "rank_states": rank_states,
        "saved_by_rank": int(rank),
    }


def select_dataloader_state_for_rank(
    payload: dict,
    *,
    distributed: bool,
    rank: int,
    world_size: int,
) -> dict | None:
    """This rank's loader position from a checkpoint payload, or None if it has none. The
    number of ranks must be the one the checkpoint was saved with."""
    state = payload.get(DATALOADER_STATE_KEY)
    if state is None:
        return None
    if not isinstance(state, dict):
        raise ValueError("Checkpoint dataloader_state must be a dictionary when present.")
    rank_states = state.get("rank_states")
    if not isinstance(rank_states, list):
        raise ValueError("Checkpoint dataloader_state.rank_states must be a list.")
    saved_world_size = int(state.get("world_size", len(rank_states)))
    expected_world_size = int(world_size) if distributed else 1
    if saved_world_size != expected_world_size or len(rank_states) != expected_world_size:
        raise ValueError(
            "Cannot restore dataloader state with a different world_size: "
            f"checkpoint={saved_world_size} current={expected_world_size}"
        )
    state_rank = int(rank) if distributed else 0
    rank_state = rank_states[state_rank]
    if rank_state is not None and not isinstance(rank_state, dict):
        raise ValueError(f"Checkpoint dataloader state for rank {state_rank} must be a dictionary.")
    return _move_state_tensors_to_cpu(rank_state)


def _move_state_tensors_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _move_state_tensors_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_state_tensors_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_state_tensors_to_cpu(item) for item in value)
    return value


@dataclass
class TrainingData:
    """The data pipeline of a run."""

    train_dataset: LatentTextDataset
    # None: the loader shuffles by itself (single process, no length buckets).
    train_sampler: LengthGroupedSampler | StatefulDistributedSampler | None
    loader: StatefulDataLoader
    # None: no validation split.
    valid_loader: TorchDataLoader | None


def _reference_frame_range(
    train_cfg: TrainConfig, is_main_process: bool
) -> tuple[int | None, int | None]:
    """Length range, in frames, of the reference built from clips of the same speaker;
    ``(None, None)`` when ``ref_max_seconds`` turns the concatenation off."""
    if train_cfg.ref_max_seconds <= 0.0:
        return None, None
    ref_min_frames = max(1, int(round(float(train_cfg.ref_min_seconds) * FRAMES_PER_SECOND)))
    ref_max_frames = max(
        ref_min_frames,
        int(round(float(train_cfg.ref_max_seconds) * FRAMES_PER_SECOND)),
    )
    if is_main_process:
        print(
            "Reference concat enabled: "
            f"ref_min_seconds={train_cfg.ref_min_seconds} "
            f"ref_max_seconds={train_cfg.ref_max_seconds} "
            f"(frames {ref_min_frames}..{ref_max_frames} at "
            f"{FRAMES_PER_SECOND} Hz)."
        )
    return ref_min_frames, ref_max_frames


def _build_length_grouped_sampler(
    train_dataset: LatentTextDataset,
    train_cfg: TrainConfig,
    dist_ctx: DistributedContext,
    *,
    drop_last: bool,
) -> LengthGroupedSampler | None:
    """The length-bucket sampler, or None when no clip of the manifest has a length."""
    is_main_process = dist_ctx.is_main_process
    num_replicas = dist_ctx.world_size if dist_ctx.distributed else 1
    length_bucket_values = train_dataset.length_bucket_values()
    positive_mask = length_bucket_values > 0
    if not bool(positive_mask.any()):
        if is_main_process:
            print(
                "warning: length_bucket_enabled=True but manifest has no positive num_frames; "
                "falling back to normal random sampling."
            )
        return None
    if not bool(positive_mask.all()):
        fallback_length = int(length_bucket_values[positive_mask].median().item())
        length_bucket_values[~positive_mask] = fallback_length
        if is_main_process:
            missing_count = int((~positive_mask).sum().item())
            print(
                "warning: length bucket found samples without num_frames; "
                f"using median length={fallback_length} for {missing_count} samples."
            )
    sampler = LengthGroupedSampler(
        length_bucket_values,
        batch_size=train_cfg.batch_size,
        window_batches=train_cfg.length_bucket_window_batches,
        num_replicas=num_replicas,
        rank=dist_ctx.rank if dist_ctx.distributed else 0,
        seed=train_cfg.seed,
        drop_last=drop_last,
    )
    if is_main_process:
        window_samples = (
            train_cfg.batch_size * max(1, num_replicas) * train_cfg.length_bucket_window_batches
        )
        print(
            "Length bucket sampling enabled: "
            f"window_batches={train_cfg.length_bucket_window_batches} "
            f"window_samples={window_samples} "
            "with shuffled batch order."
        )
    return sampler


def build_training_data(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    tokenizer: PretrainedTextTokenizer,
    dist_ctx: DistributedContext,
) -> TrainingData:
    """Index the manifest and build the datasets, the collator, the samplers and the loaders.

    The training loader is a ``StatefulDataLoader`` whose position is saved in checkpoints.
    Its order comes from the length-bucket sampler when enabled, else from a distributed
    sampler (DDP) or the loader's own seeded shuffle.
    """
    is_main_process = dist_ctx.is_main_process
    distributed = dist_ctx.distributed
    device = dist_ctx.device
    manifest_index = ManifestIndex.build(
        manifest_path=Path(train_cfg.manifest_path),
        show_progress=bool(train_cfg.progress and is_main_process),
        progress_desc="Index Manifest",
    )
    ref_min_frames, ref_max_frames = _reference_frame_range(train_cfg, is_main_process)

    def make_dataset(subset_indices: torch.Tensor | None, *, train: bool) -> LatentTextDataset:
        # Tag dropout and repeated reads of long clips are training-time augmentation:
        # validation reads every clip once, with its tags.
        augmentation = (
            {"tag_dropout": train_cfg.tag_dropout, "length_repeat": train_cfg.length_repeat}
            if train
            else {}
        )
        return LatentTextDataset(
            manifest_path=train_cfg.manifest_path,
            sampling=train_cfg.sampling,
            duration_only=train_cfg.train_mode == "duration_only",
            base_seed=train_cfg.seed,
            latent_dim=model_cfg.latent_dim,
            subset_indices=subset_indices,
            manifest_index=manifest_index,
            ref_min_frames=ref_min_frames,
            ref_max_frames=ref_max_frames,
            **augmentation,
        )

    valid_dataset = None
    if train_cfg.valid_ratio > 0.0:
        train_indices, valid_indices = split_train_valid_indices(
            num_samples=len(manifest_index.offsets),
            valid_ratio=train_cfg.valid_ratio,
            seed=train_cfg.seed,
        )
        train_dataset = make_dataset(train_indices, train=True)
        valid_dataset = make_dataset(valid_indices, train=False)
        if is_main_process:
            print(
                f"Validation split enabled: train={len(train_dataset)} valid={len(valid_dataset)} (ratio={train_cfg.valid_ratio:.4f}, valid_every={train_cfg.valid_every} steps)."
            )
    else:
        train_dataset = make_dataset(None, train=True)
    if train_dataset.length_repeat_counts and is_main_process:
        print(
            f"Length repeat enabled: rules={train_cfg.length_repeat} "
            f"clips per repeat count={train_dataset.length_repeat_counts} "
            f"reads per epoch={len(train_dataset)} (clips={train_dataset.num_samples})."
        )
    drop_last = len(train_dataset) >= train_cfg.batch_size
    if not drop_last and is_main_process:
        print(
            f"warning: dataset size ({len(train_dataset)}) is smaller than batch_size ({train_cfg.batch_size}). "
            "Using drop_last=False to avoid empty dataloader."
        )
    collator = TTSCollator(
        tokenizer=tokenizer,
        latent_dim=model_cfg.latent_dim,
        max_text_len=train_cfg.max_text_len,
        max_voice_len=train_cfg.max_voice_len,
        max_style_len=train_cfg.max_style_len,
        include_untagged_text=(
            train_cfg.train_mode == "meanflow_distill" and train_cfg.meanflow_needs_untagged_text
        ),
    )

    train_sampler = None
    train_loader_generator = None
    if train_cfg.length_bucket_enabled:
        train_sampler = _build_length_grouped_sampler(
            train_dataset, train_cfg, dist_ctx, drop_last=drop_last
        )
    if train_sampler is None and distributed:
        train_sampler = StatefulDistributedSampler(
            train_dataset,
            num_replicas=dist_ctx.world_size,
            rank=dist_ctx.rank,
            shuffle=True,
            seed=train_cfg.seed,
            drop_last=drop_last,
        )
    elif train_sampler is None:
        train_loader_generator = torch.Generator()
        train_loader_generator.manual_seed(int(train_cfg.seed))

    dataloader_common_kwargs = {
        "batch_size": train_cfg.batch_size,
        "num_workers": train_cfg.num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": collator,
    }
    if train_cfg.num_workers > 0:
        dataloader_common_kwargs["persistent_workers"] = bool(
            train_cfg.dataloader_persistent_workers
        )
        dataloader_common_kwargs["prefetch_factor"] = int(train_cfg.dataloader_prefetch_factor)
    elif train_cfg.dataloader_persistent_workers and is_main_process:
        print("warning: dataloader_persistent_workers=True is ignored because num_workers=0.")
    if train_cfg.dataloader_cuda_prefetch and device.type != "cuda" and is_main_process:
        print("warning: dataloader_cuda_prefetch=True is ignored because device is not CUDA.")
    loader = StatefulDataLoader(
        dataset=train_dataset,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=drop_last,
        generator=train_loader_generator,
        # The position must be exact at every step: a checkpoint can be taken at any one.
        snapshot_every_n_steps=1,
        **dataloader_common_kwargs,
    )
    if len(loader) == 0:
        raise ValueError("Dataloader yielded zero batches. Check manifest and batch_size settings.")

    valid_loader = None
    if valid_dataset is not None:
        valid_sampler = None
        if distributed:
            valid_sampler = DistributedSampler(
                valid_dataset,
                num_replicas=dist_ctx.world_size,
                rank=dist_ctx.rank,
                shuffle=False,
                drop_last=False,
            )
        valid_loader = TorchDataLoader(
            dataset=valid_dataset,
            shuffle=False,
            sampler=valid_sampler,
            drop_last=False,
            **dataloader_common_kwargs,
        )
        if len(valid_loader) == 0:
            raise ValueError(
                "Validation dataloader yielded zero batches. Decrease batch_size or valid_ratio."
            )
    return TrainingData(train_dataset, train_sampler, loader, valid_loader)
