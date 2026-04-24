from asi.evolution.score import score_unimal_ps, score_unimal_rl
from asi.atomic.solve_atomic import AtomicSolveResults
from asi.atomic.unimal_orientation import UnimalOrientationTaskSettings
import asi.unimal.file as fu
import asi.evolution.distributed as dist_utils
import attrs
import numpy as np
from multiprocessing import Pool
from pathlib import Path
from asi.unimal.unimal import UnimalSettings, SymmetricUnimal
from typing import Iterable
import sys
import os
import torch.distributed as dist

def _score_single_morphology_ps(args):
    """Score a single morphology for PS. Returns (uid, score, eval_time) or (uid, None, None) if cached."""
    uid, settings, score_cache, ss = args
    import time

    # Check if already in cache
    if uid in score_cache:
        return uid, None, None

    # Score the morphology
    unimal = uid_to_unimal(uid, settings)
    eval_seeds = ss.spawn(settings.evo.num_eval)

    start_time = time.time()
    avg_score = 0
    repo_root = Path(__file__).resolve().parents[2]
    if settings.ps.manipulation:
        template = repo_root / "assets/unimal/task-manipulation.jinja2"
    elif isinstance(settings.task, UnimalOrientationTaskSettings):
        template = repo_root / "assets/unimal/task-orientation.jinja2"
    else:
        template = repo_root / "assets/unimal/task.jinja2"
    for j in range(settings.evo.num_eval):
        avg_score += (1 / settings.evo.num_eval) * score_unimal_ps(
            unimal=unimal,
            task=settings.task,
            ps=attrs.evolve(settings.ps, seed=eval_seeds[j]),
            task_template=template,
            output_path=None,
        )
    eval_time = time.time() - start_time

    return uid, avg_score, eval_time

class TeeLogger:
    """Redirects stdout/stderr to both console and a log file."""
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.terminal = sys.stdout
        self.terminal_err = sys.stderr
        self.log_file = None
        self.original_stdout = None
        self.original_stderr = None

    def __enter__(self):
        # Create parent directory if needed
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Open log file
        self.log_file = open(self.log_path, "w", buffering=1)  # Line buffering
        # Save originals
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        # Redirect
        sys.stdout = self
        sys.stderr = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # If there was an exception, log it before closing
        if exc_type is not None:
            import traceback
            error_msg = f"\n{'='*60}\nERROR: {exc_type.__name__}: {exc_val}\n{'='*60}\n"
            error_msg += ''.join(traceback.format_exception(exc_type, exc_val, exc_tb))
            error_msg += f"{'='*60}\n"

            # Write error to both terminal and log file
            self.terminal_err.write(error_msg)
            if self.log_file:
                self.log_file.write(error_msg)
                self.log_file.flush()

        # Restore originals
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr
        # Close log file
        if self.log_file:
            self.log_file.close()

    def write(self, message):
        # Write to both terminal and log file
        self.terminal.write(message)
        if self.log_file:
            self.log_file.write(message)

    def flush(self):
        # Flush both streams
        self.terminal.flush()
        if self.log_file:
            self.log_file.flush()


def uid_to_unimal(uid: str, settings: UnimalSettings):
    return SymmetricUnimal(settings, init_path=fu.id2path(uid, "unimal_init", settings.out_dir), id_=uid, rng=None)


@attrs.define(frozen=True)
class UnimalScored:
    uid: str
    score: float
    eval_time: float = 0.0  # Time in seconds to evaluate this morphology


@attrs.define(frozen=True)
class UnimalLogger:
    csv_path: Path
    settings: UnimalSettings
    log_txt_path: Path | None = None

    def write_header(self):
        with open(self.csv_path, "w") as f:
            f.write(",".join(["Unimal_Id", "Score","Generation","Eval_Time_Seconds","Pickle_Path", "XML_Path"]) + "\n")

    def append_rows(self, uscores: list[UnimalScored], generation: int):
        # Gather scores from all ranks if in distributed mode
        if dist_utils.is_distributed():
            # All ranks participate in gathering
            world_size = dist_utils.get_world_size()
            gathered_lists = [None] * world_size
            dist.all_gather_object(gathered_lists, uscores)

            # Only rank 0 writes
            if dist_utils.get_rank() != 0:
                return

            # Flatten all scores from all ranks
            all_scores = []
            for score_list in gathered_lists:
                all_scores.extend(score_list)
            uscores = all_scores

        with open(self.csv_path, "a") as f:
            for uscore in uscores:
                f.write(f"{uscore.uid},{uscore.score:.3f},{generation},{uscore.eval_time:.2f},{(uid_to_unimal(uscore.uid, self.settings)).get_pickle_path()},{(uid_to_unimal(uscore.uid, self.settings)).get_xml_path()}\n")
            f.flush()
            os.fsync(f.fileno())  # Force OS to write to disk (needed for network filesystems)


def rank_and_select_ps(
    uids: Iterable[str],
    cutoff: int,
    settings: UnimalSettings,
    generation: int,
    score_cache: dict,
    log: UnimalLogger | None,
    ss: np.random.SeedSequence,
):
    """
    Score all morphologies in parallel using multiprocessing, then rank and select.
    """
    uids = list(uids)
    child_ss = ss.spawn(len(uids))

    # Prepare jobs for parallel scoring
    jobs = [
        (uid, settings, score_cache, child_ss[i])
        for i, uid in enumerate(uids)
    ]

    new_cache_entries = {}

    # Score all morphologies in parallel
    if settings.evo.num_processes == 0:
        # Sequential execution (no multiprocessing)
        results = [_score_single_morphology_ps(job) for job in jobs]
    else:
        # Parallel execution
        with Pool(settings.evo.num_processes) as p:
            results = p.map(_score_single_morphology_ps, jobs)

    # Process results and build scores list
    scores = []
    for uid, avg_score, eval_time in results:
        if avg_score is None:
            # Was in cache
            avg_score, eval_time = score_cache[uid]
        else:
            # New score
            score_cache[uid] = (avg_score, eval_time)
            new_cache_entries[uid] = (avg_score, eval_time)
        scores.append(UnimalScored(uid, avg_score, eval_time))

    # Sort by score (highest first)
    scores.sort(key=lambda x: x.score, reverse=True)

    return [unimal_score.uid for unimal_score in scores[:cutoff]], new_cache_entries


def grouped_rank_and_select_ps(
    uids: Iterable[str],
    cutoff: int,
    settings: UnimalSettings,
    generation: int,
    score_cache: dict,
    log: UnimalLogger | None,
    ss: np.random.SeedSequence,
):
    """
    Score all morphologies in parallel first, then group and organize within groups.
    """
    assert len(uids) % settings.evo.num_participants == 0
    num_groups = len(uids) // settings.evo.num_participants

    population = list(uids)
    my_ss, ss = ss.spawn(2)
    rng = np.random.default_rng(my_ss)
    rng.shuffle(population)

    # Create groups
    pop_of_groups = [
        population[settings.evo.num_participants * i : settings.evo.num_participants * (i + 1)]
        for i in range(num_groups)
    ]

    # Step 1: Score ALL morphologies in parallel
    child_ss = ss.spawn(len(population))
    jobs = [
        (uid, settings, score_cache, child_ss[i])
        for i, uid in enumerate(population)
    ]

    # Parallel scoring of all morphologies
    if settings.evo.num_processes == 0:
        # Sequential execution
        results = [_score_single_morphology_ps(job) for job in jobs]
    else:
        # Parallel execution
        with Pool(settings.evo.num_processes) as p:
            results = p.map(_score_single_morphology_ps, jobs)

    # Update cache with new scores
    for uid, avg_score, eval_time in results:
        if avg_score is not None:
            score_cache[uid] = (avg_score, eval_time)

    # Step 2: Group and organize within each group
    best_designs = []
    all_group_scores = []

    for group in pop_of_groups:
        # Create scored objects for this group
        group_scores = [
            UnimalScored(uid, *score_cache[uid])
            for uid in group
        ]

        # Sort group by score (highest first)
        group_scores.sort(key=lambda x: x.score, reverse=True)

        # Select top cutoff from this group
        selected_uids = [uscore.uid for uscore in group_scores[:cutoff]]
        best_designs.extend(selected_uids)

        # Accumulate scores for logging
        all_group_scores.extend(group_scores)

    # Log all scores once
    if log is not None:
        log.append_rows(all_group_scores, generation)

    return best_designs

def rank_and_select_rl(
    uids: Iterable[str],
    cutoff: int,
    settings: UnimalSettings,
    generation: int,
    score_cache: dict,
    log: UnimalLogger | None,
    ss: np.random.SeedSequence,
    device: str,
    accumulate_scores: bool = False,
):
    import time

    unimal_population = []
    for i in uids:
        unimal_population.append(uid_to_unimal(i, settings))

    scores = []
    child_ss = ss.spawn(len(uids))
    for i in range(len(uids)):
        start_time = time.time()
        if uids[i] not in score_cache:
            score = score_unimal_rl(
                unimal=unimal_population[i],
                nsteps=settings.rl.max_episode_length,
                rl=settings.rl,
                task=settings.task,
                envs=settings.evo.num_eval,
                output_path=None,
                device=device,
                seed=child_ss[i],
            )
            eval_time = time.time() - start_time
            score_cache[uids[i]] = (score, eval_time)
        else:
            score, eval_time = score_cache[uids[i]]
        scores.append(UnimalScored(uids[i], score, eval_time))

    scores.sort(key= lambda x: x.score, reverse=True)

    # Only log if not accumulating (for backwards compatibility with PS version)
    if log is not None and not accumulate_scores:
        log.append_rows(scores, generation)

    # Return both selected UIDs and all scores (for accumulation in grouped version)
    if accumulate_scores:
        return [unimal_score.uid for unimal_score in scores[:cutoff]], scores
    else:
        return [unimal_score.uid for unimal_score in scores[:cutoff]]

def grouped_rank_and_select_rl(
    uids: Iterable[str],
    cutoff: int,
    settings: UnimalSettings,
    generation: int,
    score_cache: dict,
    log: UnimalLogger,
    ss: np.random.SeedSequence,
    use_gpu: bool,
):
    assert len(uids) % settings.evo.num_participants == 0
    num_groups = len(uids) // settings.evo.num_participants

    population = list(uids)
    my_ss, ss = ss.spawn(2)
    rng = np.random.default_rng(my_ss)
    rng.shuffle(population)

    pop_of_groups = [population[settings.evo.num_participants * i : settings.evo.num_participants * (i + 1)] for i in range(num_groups)]
    best_designs = []
    all_scores = []  # Accumulate scores from all groups

    # Spawn unique seed sequences for each group
    group_seeds = ss.spawn(len(pop_of_groups))

    rank = dist_utils.get_rank()

    print(f"[RANK {rank}] use_gpu={use_gpu}, settings.use_gpu={settings.use_gpu}", flush=True)
    if use_gpu:
        # When using GPU with distributed training, each rank uses its own GPU
        # Use LOCAL_RANK for multi-node compatibility
        if dist_utils.is_distributed():
            import os
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
            device = f"cuda:{local_rank}"
        else:
            device = "cuda"

        # Each rank processes its groups sequentially on its assigned GPU
        # Accumulate scores instead of logging inside the loop
        print(f"[RANK {rank}] device set to: {device}", flush=True)
        for group, group_ss in zip(pop_of_groups, group_seeds):
            selected_uids, scores = rank_and_select_rl(
                uids=group,
                cutoff=cutoff,
                settings=settings,
                generation=generation,
                score_cache=score_cache,
                log=None,  # Don't log inside the loop
                ss=group_ss,
                device=device,
                accumulate_scores=True
            )
            best_designs.extend(selected_uids)
            all_scores.extend(scores)
    else:
        device = "cpu"
        for group, group_ss in zip(pop_of_groups, group_seeds):
            selected_uids, scores = rank_and_select_rl(
                uids=group,
                cutoff=cutoff,
                settings=settings,
                generation=generation,
                score_cache=score_cache,
                log=None,  # Don't log inside the loop
                ss=group_ss,
                device=device,
                accumulate_scores=True
            )
            best_designs.extend(selected_uids)
            all_scores.extend(scores)

    # Log all scores at once after processing all groups
    # This ensures all ranks call all_gather_object simultaneously
    if log is not None:
        log.append_rows(all_scores, generation)

    return best_designs
