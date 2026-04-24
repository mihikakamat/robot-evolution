#!/usr/bin/env python

import asi
from asi.unimal.unimal import HEAD as UNIMAL_TORSO_NAME
import mujoco
import tyro
from collections import deque
import numpy as np
from typing import Literal
from jinja2 import Template

from pathlib import Path
import tempfile


def _get_random_goal_pos(
    rng: np.random.Generator,
    mjm: mujoco.MjModel,
    terrain: Literal["flat", "rough"] = "flat",
) -> str:
    """Generate a random goal position within terrain bounds, away from box spawn."""
    box_pos = np.array([1.0, 0.0])
    min_distance = 3.0

    while True:
        x = rng.uniform(-12.5, 12.5)
        y = rng.uniform(-12.5, 12.5)
        dist = np.linalg.norm(np.array([x, y]) - box_pos)
        if dist >= min_distance:
            break

    if mjm.nhfield > 0 and terrain != "flat":
        adr = mjm.hfield_adr[0]
        nrow = mjm.hfield_nrow[0]
        ncol = mjm.hfield_ncol[0]
        size = mjm.hfield_size[0]

        x_idx = int((x / size[0] + 0.5) * ncol)
        y_idx = int((y / size[1] + 0.5) * nrow)

        x_idx = max(0, min(ncol - 1, x_idx))
        y_idx = max(0, min(nrow - 1, y_idx))

        hfield_2d = mjm.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol)
        terrain_height = hfield_2d[y_idx, x_idx] * size[2]
        z = terrain_height + 0.001
    else:
        z = 0.001

    return f"{x:.2f} {y:.2f} {z:.2f}"


def _infer_arena_half_extents(mjm: mujoco.MjModel) -> tuple[float, float]:
    """Infer arena half extents from model floor geom or hfield; fallback to 75x75."""
    floor_gid = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    if floor_gid >= 0:
        # For plane geom, size[0], size[1] encode extents.
        return float(mjm.geom_size[floor_gid, 0]), float(mjm.geom_size[floor_gid, 1])
    if mjm.nhfield > 0:
        # hfield size layout: [rx, ry, rz_max, rz_min]
        return float(mjm.hfield_size[0, 0]), float(mjm.hfield_size[0, 1])
    return 75.0, 75.0


def create_task(
    unimal: Path,
    /,
    task_template: Path = Path(asi.__file__).parent.parent / "assets/unimal/task.jinja2",  # TODO: make different jinja templates for different tasks
    terrain: Literal["flat", "rough"] = "flat",
    goal_pos: str | None = None,
    goal_box_quat: str = "1 0 0 0",
    seed: int | None = None,
) -> Path:

    run_folder = tempfile.mkdtemp()
    model_file = Path(run_folder) / "model.xml"
    model_file.write_bytes(unimal.read_bytes())
    task_file = Path(run_folder) / "task.xml"

    mjm = mujoco.MjModel.from_xml_path(str(model_file))
    joints = [mjm.actuator(i).name for i in range(mjm.nu)]

    with open(task_template, "r") as f:
        template = Template(f.read())

    rng = np.random.default_rng(seed)

    template_name = task_template.name
    
    if goal_pos is None:
        goal_pos = _get_random_goal_pos(rng, mjm, terrain)
    arena_half_x, arena_half_y = _infer_arena_half_extents(mjm)


    with open(task_file, "w") as f:
        f.write(
            template.render(
                model_path="model.xml",
                joints=joints,
                torso_name=UNIMAL_TORSO_NAME,
                terrain=terrain,
                goal_pos=goal_pos,
                goal_box_quat=goal_box_quat,
                arena_half_x=f"{arena_half_x:.4f}",
                arena_half_y=f"{arena_half_y:.4f}",
            )
        )
    return task_file


if __name__ == "__main__":
    print(str(tyro.cli(create_task)))
