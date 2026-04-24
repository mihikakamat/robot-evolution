#!/usr/bin/env python

from asi.unimal.settings import UnimalSettings
from asi.evolution.selection import grouped_rank_and_select_ps, grouped_rank_and_select_rl, UnimalLogger, TeeLogger
from asi.evolution.evo_utils import create_init_unimals, reproduce, setup_out_dir
import asi.evolution.distributed as dist_utils
from asi.atomic.unimal_walker import UnimalWalkerTaskSettings
from asi.atomic.unimal_manipulation import UnimalManipulationTaskSettings
from asi.atomic.unimal_orientation import UnimalOrientationTaskSettings
from collections import deque
import numpy as np
import pickle
import tyro
import rich
from tqdm import tqdm
import attrs

def _save_checkpoint(out_dir, gen, all_uids, score_cache, all_seed_states):
    """Atomically save evolution checkpoint (rank 0 only).

    all_seed_states: list of (ss_state, my_ss_state) per rank, where each
    state is (entropy, spawn_key, n_children_spawned).
    """
    checkpoint = {
        "generation": gen,
        "all_uids": all_uids,
        "score_cache": score_cache,
        "seed_states": all_seed_states,
    }
    tmp_path = out_dir / "checkpoint.tmp.pkl"
    final_path = out_dir / "checkpoint.pkl"
    with open(tmp_path, "wb") as f:
        pickle.dump(checkpoint, f)
    tmp_path.rename(final_path)


def _load_checkpoint(out_dir):
    """Load checkpoint if it exists, returns None otherwise."""
    ckpt_path = out_dir / "checkpoint.pkl"
    if not ckpt_path.is_file():
        return None
    with open(ckpt_path, "rb") as f:
        return pickle.load(f)


def evolve(settings: UnimalSettings):
    import time
    start_time = time.time()

    # Auto-detect manipulation mode based on task type and set PSSettings flag
    if isinstance(settings.task, UnimalManipulationTaskSettings):
        settings = attrs.evolve(
            settings,
            ps=attrs.evolve(settings.ps, manipulation=True)
        )

    # Initialize distributed if available
    dist_utils.setup_distributed()
    rank = dist_utils.get_rank()
    world_size = dist_utils.get_world_size()

    if rank == 0:
        setup_out_dir(settings.out_dir)

    # Ensure all ranks wait for directory setup
    dist_utils.barrier()

    # Only rank 0 sets up logging to capture all output
    # Start logging immediately after directory setup
    if rank == 0:
        log_txt_path = settings.out_dir / "csv" / "log.txt"
        tee_logger = TeeLogger(log_txt_path)
        tee_logger.__enter__()  # Start logging immediately
    else:
        tee_logger = None

    # Each rank gets a different seed sequence based on rank for independent operations
    ss = np.random.SeedSequence(settings.rng_seed + rank)
    my_ss, ss = ss.spawn(2)

    # Only rank 0 needs RNG for shuffling (will broadcast results)
    shuffle_rng = None
    if rank == 0:
        # Rank 0 uses the base seed for shuffling (no rank offset)
        shuffle_ss = np.random.SeedSequence(settings.rng_seed)
        shuffle_rng = np.random.default_rng(shuffle_ss)

    # All ranks create a logger to participate in collective operations
    # Only rank 0 actually writes files (handled inside append_rows)
    log_path = settings.out_dir / "csv" / "log.csv"
    if rank == 0:
        log_path.parent.mkdir(parents=True, exist_ok=settings.dangerously_allow_the_folder_to_be_overwritten)
    log = UnimalLogger(log_path, settings, log_txt_path if rank == 0 else None)

    # Check for checkpoint to resume from
    checkpoint = None
    if rank == 0:
        checkpoint = _load_checkpoint(settings.out_dir)
        if checkpoint is not None:
            rich.print(f"Resuming from checkpoint at generation {checkpoint['generation']}")
        else:
            log.write_header()
            rich.print("Creating initial unimals...")
    checkpoint = dist_utils.broadcast_object(checkpoint, src=0)

    gen_start = 0

    try:
        if checkpoint is not None:
            # Restore state from checkpoint
            gen_start = checkpoint["generation"] + 1
            score_cache = checkpoint["score_cache"]

            # Restore per-rank SeedSequences
            seed_states = checkpoint["seed_states"]
            if len(seed_states) != world_size:
                raise RuntimeError(
                    "Cannot resume checkpoint with a different world size. "
                    f"Checkpoint has {len(seed_states)} rank seed states, "
                    f"but current WORLD_SIZE is {world_size}."
                )
            state_idx = rank
            ss_state, my_ss_state = seed_states[state_idx]
            ss = np.random.SeedSequence(
                entropy=ss_state[0],
                spawn_key=ss_state[1],
                n_children_spawned=ss_state[2],
            )
            my_ss = np.random.SeedSequence(
                entropy=my_ss_state[0],
                spawn_key=my_ss_state[1],
                n_children_spawned=my_ss_state[2],
            )

            # Rank 0 has the full population; broadcast and slice to all ranks WITHOUT shuffling
            # The evolution loop will shuffle with the correct generation-based seed
            all_unimal_ids = checkpoint["all_uids"] if rank == 0 else None

            # Distribute UIDs to ranks without shuffling
            if dist_utils.is_distributed():
                # Broadcast the full list to all ranks
                all_unimal_ids = dist_utils.broadcast_object(all_unimal_ids, src=0)

                # Each rank calculates its slice
                world_size = dist_utils.get_world_size()
                total_size = len(all_unimal_ids)
                per_rank = total_size // world_size
                remainder = total_size % world_size

                if rank < remainder:
                    start = rank * (per_rank + 1)
                    end = start + per_rank + 1
                else:
                    start = rank * per_rank + remainder
                    end = start + per_rank

                local_unimal_ids = all_unimal_ids[start:end]
            else:
                local_unimal_ids = all_unimal_ids

            unimal_ids = deque(local_unimal_ids, maxlen=len(local_unimal_ids))

            if rank == 0:
                rich.print(f"Restored population: {len(checkpoint['all_uids'])} total, {len(local_unimal_ids)} local")
                rich.print(f"Restored score cache: {len(score_cache)} entries")
        else:
            create_init_unimals(settings, my_ss)

            # Only rank 0 reads all UIDs, then broadcasts slices
            if rank == 0:
                xml_dir = settings.out_dir / "xml"
                all_unimal_ids = sorted([f.stem for f in xml_dir.glob("*.xml")])
            else:
                all_unimal_ids = None

            # Rank 0 shuffles and broadcasts slices to all ranks
            local_unimal_ids = dist_utils.broadcast_shuffle_and_slice(all_unimal_ids, shuffle_rng)
            unimal_ids = deque(local_unimal_ids, maxlen=len(local_unimal_ids))

            if rank == 0:
                rich.print(f"Total population: {len(all_unimal_ids)}, Local population per rank: {len(local_unimal_ids)}")

            score_cache = {}

        ps = settings.evo.score_with == "ps"

        for gen in tqdm(range(gen_start, settings.evo.num_generations), disable=(rank != 0)):
            if rank == 0:
                rich.print("Running generation", str(gen))

            # Gather all morphologies from all ranks (only rank 0 needs the result)
            if rank == 0:
                all_uids_from_ranks = dist_utils.all_gather_uids(list(unimal_ids))
                # Create a new RNG for this generation's shuffle
                gen_ss = np.random.SeedSequence(settings.rng_seed + 1000 * (gen + 1))
                gen_rng = np.random.default_rng(gen_ss)
            else:
                # Non-rank-0 processes still need to participate in all_gather
                dist_utils.all_gather_uids(list(unimal_ids))
                all_uids_from_ranks = None
                gen_rng = None

            # Rank 0 shuffles and broadcasts slices to all ranks
            local_unimal_ids = dist_utils.broadcast_shuffle_and_slice(all_uids_from_ranks, gen_rng)
            unimal_ids = deque(local_unimal_ids, maxlen=len(local_unimal_ids))
            # Each rank evaluates its local slice
            if ps:
                designs_to_mutate = grouped_rank_and_select_ps(settings=settings, uids=unimal_ids, cutoff=1, generation=gen, score_cache=score_cache, log=log, ss=ss)
            else:
                designs_to_mutate = grouped_rank_and_select_rl(settings=settings, uids=unimal_ids, cutoff=1, generation=gen, score_cache=score_cache, log=log, ss=ss, use_gpu=settings.use_gpu)

            # Reproduce locally
            children = sorted(reproduce(settings, designs_to_mutate, my_ss))
            for uid in children:
                unimal_ids.append(uid)

            # Save checkpoint after each generation
            # Gather full population and score cache from all ranks
            if rank == 0:
                all_uids_after_repro = dist_utils.all_gather_uids(list(unimal_ids))
            else:
                dist_utils.all_gather_uids(list(unimal_ids))
                all_uids_after_repro = None

            merged_cache = dist_utils.gather_and_merge_score_caches(score_cache)
            score_cache = merged_cache  # all ranks now have the full cache

            # Gather per-rank seed states so each rank can be restored correctly
            all_ss = dist_utils.gather_and_broadcast_seed_states(ss, my_ss)

            if rank == 0:
                _save_checkpoint(settings.out_dir, gen, all_uids_after_repro, merged_cache, all_ss)
                rich.print(f"Checkpoint saved after generation {gen}")

            dist_utils.barrier()
    finally:
        # Stop logging to file (only on rank 0)
        if rank == 0:
            total_time = time.time() - start_time

            # Write total runtime to log.txt
            if tee_logger and tee_logger.log_file:
                tee_logger.log_file.write(f"\n{'='*60}\n")
                tee_logger.log_file.write(f"TOTAL RUNTIME: {total_time:.2f} seconds\n")
                tee_logger.log_file.write(f"{'='*60}\n")
                tee_logger.log_file.flush()

            # Also print to console
            print(f"\n{'='*60}")
            print(f"TOTAL RUNTIME: {total_time:.2f} seconds")
            print(f"{'='*60}")

            tee_logger.__exit__(None, None, None)

    # Cleanup
    dist_utils.cleanup_distributed()

evo_defaults = {
    "Unimal-Walk": UnimalSettings(
        task=UnimalWalkerTaskSettings()
    ),
     "Unimal-Manipulation": UnimalSettings(
        task=UnimalManipulationTaskSettings()
    ),
    "Unimal-Orientation": UnimalSettings(
        task=UnimalOrientationTaskSettings()
    ),
}

if __name__ == "__main__":
    settings = tyro.extras.overridable_config_cli({
        k: (k, v)
        for k, v in evo_defaults.items()
    })
    evolve(settings)
