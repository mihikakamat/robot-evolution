"""Configuration for Unimal evolution."""
from pathlib import Path
from typing import List, Literal, Tuple

import attrs

from asi.atomic.solve_atomic import PSSettings
from asi.atomic.solve_rl import RLSettings
from asi.atomic.task import TaskSettings


@attrs.define(frozen=True)
class BodySettings:
    floor_offset: float = 0.0
    symmetry_plane: Tuple[int, int, int] = (1, 0, 1)
    joint_angle_list: List[List[int]] = attrs.field(
        factory=lambda: [
            [-30, 0],
            [0, 30],
            [-30, 30],
            [-45, 45],
            [-45, 0],
            [0, 45],
            [-60, 0],
            [0, 60],
            [-60, 60],
            [-90, 0],
            [0, 90],
            [-60, 30],
            [-30, 60],
        ]
    )
    motor_gear_range: List[int] = attrs.field(factory=lambda: [150, 300, 50])
    joint_axis: List[str] = attrs.field(factory=lambda: ["x", "y", "xy"])


@attrs.define(frozen=True)
class TorsoSettings:
    head_radius_range: List[float] = attrs.field(factory=lambda: [0.10])
    num_torso_range: List[int] = attrs.field(factory=lambda: [0])
    condim: int = 3
    density_range: List[int] = attrs.field(factory=lambda: [500, 1000, 100])


@attrs.define(frozen=True)
class LimbSettings:
    radius_range: List[float] = attrs.field(factory=lambda: [0.05])
    height_range: List[float] = attrs.field(factory=lambda: [0.2, 0.4, 0.1])
    density_range: List[int] = attrs.field(factory=lambda: [500, 1000, 100])
    max_limbs: int = 10


@attrs.define(frozen=True)
class HfieldSettings:
    # For planar walker type unimals use 1, otherwise 2.
    dim: int = 2


@attrs.define(frozen=True)
class EvoSettings:
    num_processes: int = 8
    init_population_size: int = 128
    num_participants: int = 4
    num_generations: int = 20
    num_eval: int = 10
    score_with: Literal["ps", "rl"] = "ps"
    mutation_ops: List[str] = attrs.field(
    factory=lambda: [
            "grow_limb",
            "joint_angle",
            "limb_params",
            "dof",
            "density",
            "gear",
            "delete_limb",
        ]
    )


@attrs.define(frozen=True)
class UnimalSettings:
    task: TaskSettings
    ps: PSSettings = PSSettings()
    rl: RLSettings = RLSettings()

    body: BodySettings = BodySettings()
    torso: TorsoSettings = TorsoSettings()
    limb: LimbSettings = LimbSettings()
    hfield: HfieldSettings = HfieldSettings()
    evo: EvoSettings = EvoSettings()

    out_dir: Path = Path("/tmp")
    rng_seed: int = 1
    use_gpu: bool = True
    node_id: int = 0
    unimal_template: str = "assets/unimal/template.xml"
    dangerously_allow_the_folder_to_be_overwritten: bool = False
