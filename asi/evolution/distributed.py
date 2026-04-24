#!/usr/bin/env python
"""Utilities for distributed evolution with torch.distributed."""

import os
import torch
import torch.distributed as dist
import numpy as np

def is_distributed() -> bool:
    """Check if running in distributed mode."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Get the rank of the current process."""
    if is_distributed():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Get the total number of processes."""
    if is_distributed():
        return dist.get_world_size()
    return 1


def setup_distributed():
    """Initialize the distributed environment if not already initialized."""
    if dist.is_available() and not dist.is_initialized():
        # torchrun sets these environment variables
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            # Initialize CUDA on all ranks BEFORE init_process_group to avoid NCCL hangs
            if torch.cuda.is_available():
                # Use LOCAL_RANK for device assignment (handles multi-node correctly)
                local_rank = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
                # Set the device and initialize CUDA context
                torch.cuda.set_device(local_rank)
                # Force CUDA initialization by creating a small tensor
                _ = torch.zeros(1).cuda()
                backend = "nccl"
            else:
                backend = "gloo"

            # Set timeout to 24 hours to handle long-running operations
            import datetime
            timeout = datetime.timedelta(hours=24)
            dist.init_process_group(backend=backend, timeout=timeout)
            return True
    return False


def cleanup_distributed():
    """Cleanup the distributed environment."""
    if is_distributed():
        dist.destroy_process_group()


def all_gather_uids(local_uids: list[str]) -> list[str]:
    """
    Gather UIDs from all processes, concatenate them, and return the full list.

    Args:
        local_uids: List of UIDs from the current process

    Returns:
        All UIDs from all processes concatenated together
    """
    if not is_distributed():
        return local_uids

    world_size = get_world_size()
    rank = get_rank()

    # Convert UIDs to a format that can be gathered
    # We'll use all_gather_object which works with any picklable objects
    gathered_lists = [None] * world_size
    dist.all_gather_object(gathered_lists, local_uids)

    # Flatten the list of lists
    all_uids = []
    for uid_list in gathered_lists:
        all_uids.extend(uid_list)

    return all_uids


def broadcast_shuffle_and_slice(all_uids: list[str] | None, rng: np.random.Generator | None) -> list[str]:
    """
    Rank 0 shuffles the UIDs and broadcasts slices to all ranks.
    More efficient than having all ranks shuffle independently.

    Args:
        all_uids: Complete list of all UIDs (only used on rank 0, can be None on other ranks)
        rng: Random number generator for shuffling (only used on rank 0, can be None on other ranks)

    Returns:
        Slice of UIDs for the current process
    """
    if not is_distributed():
        # Non-distributed mode: just shuffle and return
        if rng is not None and all_uids is not None:
            rng.shuffle(all_uids)
            return all_uids
        return all_uids or []

    world_size = get_world_size()
    rank = get_rank()

    # Rank 0 shuffles and creates slices
    if rank == 0:
        if all_uids is None or rng is None:
            raise ValueError("Rank 0 must provide all_uids and rng")

        # Shuffle the complete list
        rng.shuffle(all_uids)

        # Create slices for each rank
        total_size = len(all_uids)
        per_rank = total_size // world_size
        remainder = total_size % world_size

        slices = []
        for r in range(world_size):
            if r < remainder:
                start = r * (per_rank + 1)
                end = start + per_rank + 1
            else:
                start = r * per_rank + remainder
                end = start + per_rank
            slices.append(all_uids[start:end])
    else:
        slices = None

    # Scatter the slices to all ranks
    # We use scatter_object_list which sends different data to each rank
    local_slice = [None]
    if rank == 0:
        # Prepare the list for scattering
        scatter_list = slices
    else:
        scatter_list = None

    # Use all_gather to send slices (since scatter_object doesn't exist in older PyTorch)
    # Actually, we'll broadcast the whole list and each rank extracts its slice
    if rank == 0:
        broadcast_data = slices
    else:
        broadcast_data = None

    # Broadcast from rank 0
    broadcast_data = [broadcast_data]
    dist.broadcast_object_list(broadcast_data, src=0)

    # Extract this rank's slice
    all_slices = broadcast_data[0]
    return all_slices[rank]


def get_local_population_size(global_population_size: int) -> int:
    """
    Calculate the population size for the current process.

    Args:
        global_population_size: Total population size across all processes

    Returns:
        Population size for the current process
    """
    world_size = get_world_size()
    rank = get_rank()

    per_rank = global_population_size // world_size
    remainder = global_population_size % world_size

    # Distribute remainder evenly among first few ranks
    if rank < remainder:
        return per_rank + 1
    else:
        return per_rank


def gather_and_merge_score_caches(local_cache: dict) -> dict:
    """Gather score caches from all ranks and merge into a single dict.

    Returns the merged cache on all ranks.
    """
    if not is_distributed():
        return local_cache

    world_size = get_world_size()
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local_cache)

    merged = {}
    for cache in gathered:
        merged.update(cache)
    return merged


def broadcast_object(obj, src=0):
    """Broadcast a picklable object from src rank to all ranks."""
    if not is_distributed():
        return obj
    container = [obj]
    dist.broadcast_object_list(container, src=src)
    return container[0]


def gather_and_broadcast_seed_states(ss: np.random.SeedSequence, my_ss: np.random.SeedSequence) -> list:
    """Gather per-rank SeedSequence states from all ranks.

    Returns a list of (ss_state, my_ss_state) per rank, where each state is
    (entropy, spawn_key, n_children_spawned).  In non-distributed mode the
    list has a single element.
    """
    def _extract(seq: np.random.SeedSequence):
        return (seq.entropy, seq.spawn_key, seq.n_children_spawned)

    local = (_extract(ss), _extract(my_ss))

    if not is_distributed():
        return [local]

    world_size = get_world_size()
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)
    return gathered


def barrier():
    """Synchronization barrier for all processes."""
    if is_distributed():
        dist.barrier()
