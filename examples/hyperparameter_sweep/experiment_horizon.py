from asi.unimal.settings import UnimalSettings
from asi.unimal.unimal import SymmetricUnimal
from asi.evolution.score import score_unimal
from asi.algos.py.predictive_sampling import PlannerSettings

import rich
import tyro
import attrs
import numpy as np
import random
from pathlib import Path
from multiprocessing import Pool
from functools import partial
import sys
from tqdm import tqdm

ant = Path("/Users/mk/DEV/src/mine/asi/assets/unimal/ant.xml")


def run_seed(*, seed: int, horizon: float, nsteps: int):
    result = score_unimal(
        unimal=ant,
        task="Unimal-Walk",
        task_overrides=dict(
            velocity_frame="localx"
        ),
        solver_overrides=dict(
            nsteps=nsteps,
            seed=seed,
            show_pbar=False,
            replan_interval=32,
            planner=PlannerSettings(
                horizon=horizon,
            ),
        ),
        output_path=None,   
    )
    # sys.stderr.write(f"finished {seed} {horizon} {nsteps}")
    return result

def wrapper(kwargs):
    return run_seed(**kwargs)

def main(nsteps: int, horizon_grid: tuple[float, ...], nproc: int = 8, nseed: int = 10):
    args = []
    for horizon in horizon_grid:
        for seed in range(nseed):
            args.append({"seed": seed, "horizon": horizon, "nsteps": nsteps}) 
    
    print("seed,horizon,score,solve_time")

    with Pool(nproc) as p:
        for arg, value in tqdm(zip(args, p.imap(wrapper, args)), total=len(args)):
            print(f"{arg['seed']},{arg['horizon']},{value.score:.3f},{value.solve_time:.3f}")
            sys.stdout.flush()
    


if __name__ == "__main__":
    tyro.cli(main)