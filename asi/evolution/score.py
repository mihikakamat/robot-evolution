import attrs
import asi
from asi.atomic.unimal_manipulation import UnimalManipulationTaskSettings
from asi.atomic.unimal_orientation import UnimalOrientationTaskSettings
from asi.unimal.unimal import SymmetricUnimal, HEAD as UNIMAL_TORSO_NAME
from asi.atomic.solve_atomic import solve_atomic, PSSettings
from asi.atomic.solve_rl import solve_rl, RLSettings
from asi.atomic.score_rl import score_rl, ScoreRLSettings
from asi.atomic.task import TaskSettings
from asi.algos.rl.unimal_vec_env import RLInstabilityAbort
import mujoco
from jinja2 import Template
import numpy as np
import torch

from pathlib import Path
import tempfile
from asi.unimal.gen_task import create_task

def _morphology_sanity_check(
    model_path: Path,
    steps: int = 300,
    action_std: float = 0.05,
    seed: int = 0,
) -> tuple[bool, str | None]:
    """Quick physics sanity check before expensive RL training."""
    try:
        model = mujoco.MjModel.from_xml_path(str(model_path))
        data = mujoco.MjData(model)
        rng = np.random.default_rng(seed)

        if model.nu > 0:
            lo = model.actuator_ctrlrange[:, 0]
            hi = model.actuator_ctrlrange[:, 1]
        else:
            lo = hi = None

        for _ in range(steps):
            if model.nu > 0:
                u = rng.normal(0.0, action_std, size=model.nu)
                u = np.clip(u, lo, hi)
                data.ctrl[:] = u

            mujoco.mj_step(model, data)

            if (
                (not np.isfinite(data.qpos).all())
                or (not np.isfinite(data.qvel).all())
                or (not np.isfinite(data.qacc).all())
                or np.any(np.abs(data.qpos) > 1e6)
                or np.any(np.abs(data.qvel) > 1e6)
                or np.any(np.abs(data.qacc) > 1e6)
            ):
                return False, "NaN/Inf or extreme state detected during precheck rollout."
    except Exception as e:
        return False, f"Exception during precheck rollout: {e}"

    return True, None

def score_unimal_ps(
    unimal: SymmetricUnimal | Path,
    ps: PSSettings,
    task: TaskSettings,
    output_path: Path | None = None,
    task_template: Path | None = None,
) -> float:

    with tempfile.TemporaryDirectory() as run_folder:
        model_file = Path(run_folder) / "model.xml"

        if isinstance(unimal, Path):
            model_file.write_bytes(unimal.read_bytes())
        else:
            unimal.save_xml(model_file)

        mjm = mujoco.MjModel.from_xml_path(str(model_file))
        joints = [mjm.actuator(i).name for i in range(mjm.nu)]

        # Auto-select template based on task type if not provided
        if task_template is None:
            if isinstance(task, UnimalManipulationTaskSettings):
                task_template = Path(__file__).parent / "../../assets/unimal/task-manipulation.jinja2"
            elif isinstance(task, UnimalOrientationTaskSettings):
                task_template = Path(__file__).parent / "../../assets/unimal/task-orientation.jinja2"
            else:
                task_template = Path(__file__).parent / "../../assets/unimal/task.jinja2"

        if isinstance(task, UnimalManipulationTaskSettings):
            # Goal is randomized at runtime for manipulation (mocap goal).
            # Keep a fixed placeholder goal here and let solve_atomic update it.
            task_file = create_task(
                model_file,
                task_template=task_template,
                terrain=ps.terrain,
                goal_pos="0.00 0.00 0.001",
            )
        elif isinstance(task, UnimalOrientationTaskSettings):
            # Orientation target is randomized at runtime in solve_atomic unless
            # fixed_goal_box_quat is provided on task settings.
            task_file = create_task(
                model_file,
                task_template=task_template,
                terrain=ps.terrain,
                goal_box_quat="1 0 0 0",
            )
        else:
            task_file = Path(run_folder) / "task.xml"
            with open(str(task_template.resolve()), 'r') as f:
                template = Template(f.read())

            with open(task_file, 'w') as f:
                render_kwargs = dict(
                    model_path="model.xml",
                    joints=joints,
                    torso_name=UNIMAL_TORSO_NAME,
                    terrain=ps.terrain,
                )
                f.write(
                    template.render(**render_kwargs)
                )

        ps = nested_attrs_evolve(
            ps,
            {"model_path": task_file, "output_path": output_path},
        )
        
        if output_path is not None:
            output_path.mkdir(parents=True, exist_ok=True)
            model_src = task_file.parent / "model.xml"
            (output_path / "model.xml").write_bytes(model_src.read_bytes())
            (output_path / "task.xml").write_bytes(task_file.read_bytes())

        
        return solve_atomic(ps, task).score

def score_unimal_rl(
    unimal: SymmetricUnimal | Path,
    nsteps: int,
    device: str,
    envs: int,
    rl: RLSettings,
    task: TaskSettings,
    seed: np.random.SeedSequence | None = None,
    output_path: Path | None = None,
    task_template: Path | None = None,
) -> float:

    with tempfile.TemporaryDirectory() as run_folder:

        model_file = Path(run_folder) / "model.xml"

        if isinstance(unimal, Path):
            model_file.write_bytes(unimal.read_bytes())
        else:
            unimal.save_xml(model_file)

        mjm = mujoco.MjModel.from_xml_path(str(model_file))
        joints = [mjm.actuator(i).name for i in range(mjm.nu)]

        # Auto-select template based on task type if not provided
        if task_template is None:
            if isinstance(task, UnimalManipulationTaskSettings):
                task_template = Path(__file__).parent / "../../assets/unimal/task-manipulation.jinja2"
            elif isinstance(task, UnimalOrientationTaskSettings):
                task_template = Path(__file__).parent / "../../assets/unimal/task-orientation.jinja2"
            else:
                task_template = Path(__file__).parent / "../../assets/unimal/task.jinja2"

        if isinstance(task, UnimalManipulationTaskSettings):
            task_file = create_task(
                model_file,
                task_template=task_template,
                terrain=rl.terrain,
                goal_pos="0.00 0.00 0.001",
            )
        else:
            task_file = Path(run_folder) / "task.xml"
            with open(str(task_template.resolve()), 'r') as f:
                template = Template(f.read())

            with open(task_file, 'w') as f:
                render_kwargs = dict(
                    model_path="model.xml",
                    joints=joints,
                    torso_name=UNIMAL_TORSO_NAME,
                    terrain=rl.terrain,
                )
                if isinstance(task, UnimalOrientationTaskSettings):
                    render_kwargs["goal_box_quat"] = "1 0 0 0"
                f.write(
                    template.render(**render_kwargs)
                )
        if output_path is None:
            output_path = Path(run_folder)

        output_path.mkdir(parents=True, exist_ok=True)
        model_src = task_file.parent / "model.xml"
        (output_path / "model.xml").write_bytes(model_src.read_bytes())
        (output_path / "task.xml").write_bytes(task_file.read_bytes())
        (output_path / "rl").mkdir(parents=True, exist_ok=True)

        updates = {"model_path": task_file, "output_path": output_path / "rl", "device": device}
        if seed is not None:
            rng = np.random.default_rng(seed)
            seed_int = int(rng.integers(0, 2**31))
            updates["runner"] = {"seed": seed_int}

        rl = nested_attrs_evolve(rl, updates)

        is_stable, reason = _morphology_sanity_check(task_file)
        if not is_stable:
            print(f"[SCORE] Morphology sanity check failed, skipping RL training: {reason}", flush=True)
            return -1e6

        try:
            solve_rl(rl, task)
        except RLInstabilityAbort as e:
            print(f"[SCORE] RL training aborted due to instability: {e}", flush=True)
            return -1e6

        score_settings = ScoreRLSettings(
            model_path=rl.model_path,
            cfg_path=rl.output_path / "config.json",
            checkpoint=rl.output_path / f"model_{rl.num_iterations - 1}.pt",
            num_envs=envs,
            device=rl.device,
            use_warp=True,
            nsteps=nsteps, # TODO: add n_iter flag
        )
        score = score_rl(score_settings)

        # Clear GPU memory after evaluating each morphology to prevent accumulation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return score

# class ScoreRLSettings:
#     model_path: Path
#     cfg_path: Path
#     checkpoint: Path
#     nsteps: int
#     use_warp: bool = False
#     num_envs: int = 1
#     device: str = "cpu"
#     viewer: bool = False
#     viewer_fps: int = 60
def nested_attrs_evolve(orig, upd: dict):
    resolved = {}
    for key, value in upd.items():
        current_attr = getattr(orig, key)
        if isinstance(value, dict) and attrs.has(type(current_attr)):
            if isinstance(value, type(current_attr)):
                resolved[key] = value
            else:
                resolved[key] = nested_attrs_evolve(current_attr, value)
        else:
            resolved[key] = value
    return attrs.evolve(orig, **resolved)
