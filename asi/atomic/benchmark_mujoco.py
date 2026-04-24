import tyro
from pathlib import Path
import mujoco
import numpy as np
import time
import mujoco_warp as mjw
import warp as wp
from multiprocessing import Pool
from tqdm import tqdm


def sim_one_world(model: mujoco.MjModel, data: mujoco.MjData, nsteps: int, actions: np.ndarray):
    mujoco.mj_resetData(model, data)
    for i in range(nsteps):
        data.ctrl[:] = actions[i]
        mujoco.mj_step(model, data)

'''benchmark_mjpy, benchmark_mjwarp, benchmark_mjpy_multiprocess -> returns time per step per world'''
def benchmark_mjpy(xml_path: Path, nsteps: int, nworld: int, seed: int = 0) -> float:
    np.random.seed(seed)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    actions = np.random.randn(nworld, nsteps, model.nu) * 0.01
    start_t = time.time()
    for i in range(nworld):
        sim_one_world(model, data, nsteps, actions[i])
    end_t = time.time()
    elapsed_t = end_t - start_t
    return (nworld * nsteps) / elapsed_t

def benchmark_mjwarp(xml_path: Path, nsteps: int, nworld: int, seed: int = 0) -> float:
    np.random.seed(seed)
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=nworld)
    mjw.reset_data(m, d)
    mjw.step(m, d)
    actions = (np.random.randn(nsteps, nworld, mjm.nu) * 0.01).astype(np.float32)
    actions = wp.from_numpy(actions, dtype=wp.float32)
    start_t = time.time()
    for i in tqdm(range(nsteps)):
        wp.copy(d.ctrl, actions[i])
        mjw.step(m, d)
    end_t = time.time()
    elapsed_t = end_t - start_t
    return (nworld * nsteps) / elapsed_t

def benchmark_mjpy_multiprocess(xml_path: Path, nsteps: int, nworld: int, seed: int = 0, nworkers: int = 8):
    np.random.seed(seed)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    actions = np.random.randn(nworld, nsteps, model.nu) * 0.01
    
    jobs = []
    for i in range(nworld):
        jobs.append((model, data, nsteps, actions[i]))

    start_t = time.time()
    with Pool(nworkers) as p:
        p.starmap(sim_one_world, jobs)
    
    end_t = time.time()
    elapsed_t = end_t - start_t

    return (nworld * nsteps) / elapsed_t

if __name__ == "__main__":
    result = tyro.extras.subcommand_cli_from_dict({
        "mjpy": benchmark_mjpy,
        "mjwarp": benchmark_mjwarp,
        "mjpy-multiprocess": benchmark_mjpy_multiprocess,
    })
    print(result, "it/s")
