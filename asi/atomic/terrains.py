import mujoco
import numpy as np
from scipy.signal import convolve2d

def gen_terrain(model: mujoco.MjModel, terrain: str, rng: np.random.Generator):
    if terrain == "flat":
        model.hfield_data[:] = 0
        return
    elif terrain == "rough":
        for adr, nrow, ncol, size in zip(model.hfield_adr, model.hfield_nrow, model.hfield_ncol, model.hfield_size):
            hfield = rng.uniform(0, 0.3, (nrow, ncol))
            rx, ry = size[0], size[1]
            center_nrowrad, center_ncolrad = int(0.7 * nrow / ry), int(0.7 * ncol / rx)
            hfield[nrow // 2 - center_nrowrad : nrow // 2 + center_nrowrad, ncol // 2 - center_ncolrad : ncol // 2 + center_ncolrad] = 0.
            hfield = convolve2d(hfield, np.full((3, 3), 1/9), mode='same')
            model.hfield_data[adr:adr + (nrow * ncol)] = hfield.flatten()
        model.qpos0[model.joint("root").qposadr[0] + 2] = 0.5
        
        return
    else:
        raise NotImplementedError
