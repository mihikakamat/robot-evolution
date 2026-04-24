from asi.unimal.unimal import SymmetricUnimal
from asi.unimal.settings import UnimalSettings
import asi.evolution.similarity as simu
import asi.unimal.file as fu
import asi.evolution.distributed as dist_utils
import networkx as nx
from datetime import datetime
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
import numpy as np

def limb_count_pop_init(idx: int, unimal_id: str, rng: np.random.Generator, min_limbs: int, max_limbs: int, cfg: UnimalSettings):
    # Build unimals which initialize the population based on number of limbs.
    unimal = SymmetricUnimal(cfg, id_=unimal_id, rng=rng)
    num_limbs = rng.integers(min_limbs, max_limbs + 1)
    unimal.mutate(op="grow_limb", rng=rng)
    while unimal.num_limbs < num_limbs:
        unimal.mutate(rng)
    unimal.save()
    return unimal_id

def limb_count_pop_init_wrapper(kwargs):
    return limb_count_pop_init(**kwargs)

def create_init_unimals(cfg: UnimalSettings, ss: np.random.SeedSequence):
    my_ss, ss = ss.spawn(2)
    rng = np.random.default_rng(my_ss)

    rank = dist_utils.get_rank()
    world_size = dist_utils.get_world_size()

    init_setup_done_path = cfg.out_dir / "init_setup_done"

    if init_setup_done_path.is_file():
        if rank == 0:
            print("Init xmls have already been made.")
        return

    # Divide initial population among GPUs
    global_init_pop_size = cfg.evo.init_population_size
    local_init_pop_size = dist_utils.get_local_population_size(global_init_pop_size)

    if rank == 0:
        print(f"Creating {global_init_pop_size * 10} initial unimals (10x oversampling) distributed across {world_size} rank(s)")
        if use_gpu := not cfg.use_gpu and cfg.evo.num_processes > 0:
            print(f"Each rank will use {cfg.evo.num_processes} CPU worker processes")
        print(f"Rank {rank} will create {local_init_pop_size * 10} unimals")

    init_pop_size = local_init_pop_size

    # Create unimal xmls
    timestamp = datetime.now().strftime("%d-%H-%M-%S")

    # Offset the index by rank to ensure unique IDs across all processes
    # Calculate cumulative population sizes for ranks 0 through rank-1
    if world_size > 1:
        per_rank = global_init_pop_size // world_size
        remainder = global_init_pop_size % world_size
        # Ranks 0 to (remainder-1) get per_rank+1, rest get per_rank
        idx_offset = 0
        for r in range(rank):
            if r < remainder:
                idx_offset += per_rank + 1
            else:
                idx_offset += per_rank
    else:
        idx_offset = 0

    # Always use multiprocessing for initial creation if num_processes > 0
    # Initial creation is CPU-bound and doesn't need GPUs
    # (GPUs are only used later during RL evaluation)
    use_multiprocessing = cfg.evo.num_processes > 0

    if use_multiprocessing:
        # Use multiprocessing Pool to create unimals in parallel on CPUs
        idxs = [idx + idx_offset for idx in range(10 * init_pop_size)]
        process_idxs = [idx % cfg.evo.num_processes for idx in range(10 * init_pop_size)]
        unimal_ids = ["{}-{}-{}-{}-{}".format(cfg.node_id, rank, process_idx, idx, timestamp) for process_idx, idx in zip(process_idxs, idxs)]
        p = Pool(cfg.evo.num_processes)
        my_ss, ss = ss.spawn(2)
        child_ss = my_ss.spawn(init_pop_size * 10)
        # Use imap with chunksize for better parallelization
        tasks = [
            dict(
                idx=idx, unimal_id=unimal_id,
                rng=np.random.default_rng(ch_ss), min_limbs=2, max_limbs=8, cfg=cfg
            )
            for idx, unimal_id, ch_ss in zip(idxs, unimal_ids, child_ss)
        ]
        chunksize = max(1, len(tasks) // (cfg.evo.num_processes * 4))
        unimal_ids = list(tqdm(
            p.imap(limb_count_pop_init_wrapper, tasks, chunksize=chunksize),
            desc=f"Rank {rank}: Creating initial unimals using {cfg.evo.num_processes} CPU processes",
            total=len(idxs)
        ))
        p.close()
        p.join()
    else:
        # Sequential creation (when use_gpu=True or num_processes=0)
        idx_unimal_id = [
            (idx + idx_offset, "{}-{}-{}-{}-{}".format(cfg.node_id, rank, 0, idx + idx_offset, timestamp))
            for idx in range(10 * init_pop_size)
        ]
        unimal_ids = [
            limb_count_pop_init(
                idx, unimal_id, rng, min_limbs=2, max_limbs=8, cfg=cfg
            )
            for idx, unimal_id
            in tqdm(idx_unimal_id, desc=f"Rank {rank}: Creating initial unimals sequentially")
        ]

    # Wait for all ranks to finish creating their unimals
    dist_utils.barrier()

    # Only rank 0 performs deduplication
    if rank == 0:
        # Gather all UIDs from all ranks
        xml_dir = cfg.out_dir / "xml"
        all_unimal_ids = sorted([f.stem for f in xml_dir.glob("*.xml")])

        # Remove only truly empty/missing XMLs eagerly.
        # Parse-invalid files are handled by similarity skip logic (do not delete here),
        # because parser availability/asset resolution can vary across environments.
        invalid_unimal_ids = []
        for uid in all_unimal_ids:
            xml_path = Path(fu.id2path(uid, "xml", cfg.out_dir))
            if (not xml_path.is_file()) or xml_path.stat().st_size == 0:
                invalid_unimal_ids.append(uid)

        for unimal in invalid_unimal_ids:
            fu.remove_file(fu.id2path(unimal, "xml", cfg.out_dir))
            fu.remove_file(fu.id2path(unimal, "unimal_init", cfg.out_dir))
            fu.remove_file(fu.id2path(unimal, "images", cfg.out_dir))

        if invalid_unimal_ids:
            invalid_set = set(invalid_unimal_ids)
            all_unimal_ids = [uid for uid in all_unimal_ids if uid not in invalid_set]
            print(f"Removed {len(invalid_unimal_ids)} invalid initial XML(s) before dedup.")

        G = simu.create_graph_from_uids(
            cfg.out_dir, all_unimal_ids, "geom_orientation", graph_type="species"
        )
        cc = list(nx.connected_components(G))

        unimals_to_remove = []
        unimals_to_keep = []
        for same_unimals in cc:
            if len(same_unimals) == 1:
                unimals_to_keep.extend(list(same_unimals))
                continue
            remove_unimals = sorted(
                list(same_unimals),
                key=lambda unimal_id: "-".join(unimal_id.split("-")[:3]),
            )
            unimals_to_keep.append(remove_unimals[0])
            remove_unimals = remove_unimals[1:]
            unimals_to_remove.extend(remove_unimals)

        # Number of unimals to add to achieve global init_pop_size
        padding_count = global_init_pop_size - len(cc)
        if padding_count > 0:
            rng.shuffle(unimals_to_remove)
            unimals_to_remove = unimals_to_remove[padding_count:]
        else:
            rng.shuffle(unimals_to_keep)
            unimals_to_remove.extend(unimals_to_keep[global_init_pop_size:])

        for unimal in unimals_to_remove:
            fu.remove_file(fu.id2path(unimal, "xml", cfg.out_dir))
            fu.remove_file(fu.id2path(unimal, "unimal_init", cfg.out_dir))
            fu.remove_file(fu.id2path(unimal, "images", cfg.out_dir))

        final_xml_paths = sorted((cfg.out_dir / "xml").glob("*.xml"))
        final_count = len(final_xml_paths)
        if final_count < global_init_pop_size:
            raise RuntimeError(
                "Failed to create enough unique initial morphologies after deduplication. "
                f"Expected at least {global_init_pop_size}, got {final_count}. "
                "Try increasing oversampling or relaxing morphology constraints."
            )
        if final_count > global_init_pop_size:
            extra_ids = [p.stem for p in final_xml_paths]
            rng.shuffle(extra_ids)
            for unimal in extra_ids[global_init_pop_size:]:
                fu.remove_file(fu.id2path(unimal, "xml", cfg.out_dir))
                fu.remove_file(fu.id2path(unimal, "unimal_init", cfg.out_dir))
                fu.remove_file(fu.id2path(unimal, "images", cfg.out_dir))

        Path(init_setup_done_path).touch()
        print("Finished creating init xmls.")

    # Wait for rank 0 to finish deduplication
    dist_utils.barrier()


def reproduce_one(cfg: UnimalSettings, uid: str, idx: int, rng: np.random.Generator) -> str:
    rank = dist_utils.get_rank()
    child_id = "{}-{}-{}-{}".format(
        cfg.node_id, rank, idx, datetime.now().strftime("%d-%H-%M-%S")
    )
    child_unimal = SymmetricUnimal(
        cfg, id_=child_id, init_path=fu.id2path(uid, "unimal_init", cfg.out_dir), rng=None 
    )
    child_unimal.mutate(rng)
    child_unimal.save()
    return child_id


def reproduce(cfg: UnimalSettings, uids: list[str], ss: np.random.SeedSequence):
    my_ss, ss = ss.spawn(2)
    rng = np.random.default_rng(my_ss)
    
    if cfg.evo.num_processes == 0:
        children = [reproduce_one(cfg, uid, idx, rng) for idx, uid in enumerate(uids)]
    else:
        child_ss = my_ss.spawn(len(uids))
        with Pool(cfg.evo.num_processes) as p:
            children = p.starmap(reproduce_one, [(cfg, uid, idx, np.random.default_rng(seed)) for idx, (uid, seed) in enumerate(zip(uids, child_ss))])
    return children

def setup_out_dir(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "xml").mkdir(exist_ok=True)
    (out_dir / "unimal_init").mkdir(exist_ok=True)
