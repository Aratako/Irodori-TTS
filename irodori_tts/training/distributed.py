"""DDP process setup and reduction of per-rank values."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    """Where this process stands in the run: its rank and its device."""

    rank: int
    world_size: int
    local_rank: int
    distributed: bool
    device: torch.device

    @property
    def is_main_process(self) -> bool:
        """Rank 0 prints, logs and writes files."""
        return self.rank == 0


def resolve_dist_env() -> tuple[int, int, int]:
    """``(rank, world_size, local_rank)`` from the environment set by the DDP launcher."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    return rank, world_size, local_rank


def setup_distributed(device_arg: str) -> DistributedContext:
    """Join the process group when launched with ``WORLD_SIZE > 1`` and pick the device."""
    rank, world_size, local_rank = resolve_dist_env()
    distributed = world_size > 1
    if distributed:
        if str(device_arg).startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("WORLD_SIZE>1 detected, but CUDA is not available")
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            device = torch.device(f"cuda:{local_rank}")
        elif str(device_arg) == "cpu":
            dist.init_process_group(backend="gloo")
            device = torch.device("cpu")
        else:
            raise ValueError("Distributed training requires cuda or cpu")
    else:
        device = torch.device(device_arg)
    return DistributedContext(rank, world_size, local_rank, distributed, device)


def reduce_mean(value: torch.Tensor, world_size: int, distributed: bool) -> torch.Tensor:
    """Mean of ``value`` over the ranks (a detached copy)."""
    reduced = value.detach().clone()
    if not distributed:
        return reduced
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= float(world_size)
    return reduced


def reduce_sum(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    """Sum of ``value`` over the ranks (a detached copy)."""
    reduced = value.detach().clone()
    if distributed:
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    return reduced
