#!/usr/bin/env mjpython

import attrs

import mujoco
import mujoco.viewer
import numpy as np
from tqdm import tqdm

from asi.utils.video_writer import FFmpegVideoWriter
from asi.algos.py.predictive_sampling import Planner, PlannerSettings
from asi.atomic.task import TaskSettings
from asi.atomic.terrains import gen_terrain
from asi.atomic.unimal_walker import UnimalWalkerTaskSettings
from asi.atomic.unimal_manipulation import UnimalManipulationTaskSettings
from asi.atomic.unimal_orientation import UnimalOrientationTaskSettings

import tyro
import json
import rich
import time
import warnings
from typing import Literal

from pathlib import Path


@attrs.define(frozen=True)
class PSSettings:
    planner: PlannerSettings = PlannerSettings()
    episode_length_s: int = 15
    model_path: Path | None = None
    output_path: Path | None = None
    save_video: bool = False
    verbose: bool = False
    video_fps: int = 20
    width: int = 3840
    height: int = 2160
    codec: str = "libx264"
    bitrate: str | None = "120M"
    viewer_fps: int = 60
    camera: str = "sideon"
    backend: Literal["warp", "py", "c"] = "py"
    replan_interval: int = 32
    seed: int | None = None # can also be np.random.SeedSequence
    show_pbar: bool = False
    timestep: float = 0.002
    terrain: Literal["rough", "flat"] = "flat"
    manipulation: bool = False
    viewer: bool = False
    drop_height: float = 0.0

    @property
    def nsteps(self):
        return int(round(self.episode_length_s / self.timestep))


@attrs.define(frozen=True)
class AtomicSettings:
    ps: PSSettings
    task: TaskSettings


atomic_defaults = {
    "Unimal-Walk": AtomicSettings(
        task=UnimalWalkerTaskSettings(),
        ps=PSSettings(
            planner=PlannerSettings(),
            camera="side",
        )
    ),
    "Unimal-Manipulation": AtomicSettings(
        task=UnimalManipulationTaskSettings(),
        ps=PSSettings(
            planner=PlannerSettings(),
            camera="side",
        ),
    ),
    "Unimal-Orientation": AtomicSettings(
        task=UnimalOrientationTaskSettings(),
        ps=PSSettings(
            planner=PlannerSettings(),
            camera="side",
        ),
    ),
}

def _path_to_str(inst, field, value):
    if isinstance(value, Path):
        return str(value)
    return value


@attrs.define(frozen=True)
class AtomicSolveResults:
    score: float
    solve_time: float


def _sample_goal_pos_xyz(rng: np.random.Generator, model: mujoco.MjModel, terrain: str) -> np.ndarray:
    box_xy = np.array([1.0, 0.0], dtype=np.float64)
    while True:
        x = float(rng.uniform(-12.5, 12.5))
        y = float(rng.uniform(-12.5, 12.5))
        if np.linalg.norm(np.array([x, y]) - box_xy) >= 3.0:
            break

    if model.nhfield > 0 and terrain != "flat":
        adr = int(model.hfield_adr[0])
        nrow = int(model.hfield_nrow[0])
        ncol = int(model.hfield_ncol[0])
        size = model.hfield_size[0]
        x_idx = int((x / size[0] + 0.5) * ncol)
        y_idx = int((y / size[1] + 0.5) * nrow)
        x_idx = max(0, min(ncol - 1, x_idx))
        y_idx = max(0, min(nrow - 1, y_idx))
        hfield_2d = model.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
        z = float(hfield_2d[y_idx, x_idx] * size[2] + 0.001)
    else:
        z = 0.001

    return np.array([x, y, z], dtype=np.float64)


def _sample_goal_box_quat_wxyz(rng: np.random.Generator) -> np.ndarray:
    """Sample random goal-box orientation in MuJoCo quaternion order [w, x, y, z]."""
    from scipy.spatial.transform import Rotation as R

    quat_xyzw = R.random(random_state=rng).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)


def solve_atomic(
    ps: PSSettings,
    task: TaskSettings,
) -> AtomicSolveResults:
    start_time = time.time()
    rng = np.random.default_rng(ps.seed)
    planner_task = task.for_planning()
    scoring_task = task.for_morphology_scoring()

    model = mujoco.MjModel.from_xml_path(str(ps.model_path))
    gen_terrain(model, terrain=ps.terrain, rng=rng)
    model.opt.timestep = ps.timestep
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)    

    if ps.drop_height > 0.0:
        root_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root"))
        if root_jid >= 0:
            root_qpos_adr = int(model.jnt_qposadr[root_jid])
            root_qvel_adr = int(model.jnt_dofadr[root_jid])
            data.qpos[root_qpos_adr + 2] += float(ps.drop_height)
            data.qvel[root_qvel_adr : root_qvel_adr + 6] = 0.0
            mujoco.mj_forward(model, data)

    # Manipulation: randomize goal at runtime when goal is mocap-enabled.
    # This allows reusing the same task XML while still varying goals by seed.
    if isinstance(task, UnimalManipulationTaskSettings):
        goal_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goal"))
        if goal_bid >= 0:
            goal_mid = int(model.body_mocapid[goal_bid])
            if goal_mid >= 0 and model.nmocap > goal_mid:
                data.mocap_pos[goal_mid] = _sample_goal_pos_xyz(rng, model, ps.terrain)
                mujoco.mj_forward(model, data)

    # Orientation: randomize goal_box orientation at runtime (same pattern as manipulation goal sampling).
    if isinstance(task, UnimalOrientationTaskSettings):
        goal_box_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goal_box"))
        if goal_box_bid < 0:
            raise ValueError(
                "Unimal-Orientation requires body name 'goal_box', but it is missing in "
                f"{ps.model_path}. Use assets/unimal/task-orientation.jinja2."
            )
        if task.fixed_goal_box_quat is not None:
            if len(task.fixed_goal_box_quat) != 4:
                raise ValueError(
                    "Unimal-Orientation fixed_goal_box_quat must have 4 values in MuJoCo order [w, x, y, z]."
                )
            q = np.asarray(task.fixed_goal_box_quat, dtype=np.float64)
            q_norm = np.linalg.norm(q)
            if q_norm <= 1e-12:
                raise ValueError("Unimal-Orientation fixed_goal_box_quat must be non-zero.")
            q = q / q_norm
        else:
            q = _sample_goal_box_quat_wxyz(rng)

        # If goal_box is mocap-driven (orientation template default), apply orientation there.
        goal_mid = int(model.body_mocapid[goal_box_bid])
        if goal_mid >= 0 and model.nmocap > goal_mid:
            data.mocap_quat[goal_mid] = q
        else:
            model.body_quat[goal_box_bid, :] = q
        mujoco.mj_forward(model, data)

    planner_reward_fn = planner_task.make_reward()
    scoring_reward_fn = scoring_task.make_reward()

    if ps.backend == "warp":
        from asi.algos.warp.warp_predictive_sampling import WarpPlanner
        warp_reward_fn = planner_task.make_warp_reward()
        planner = WarpPlanner(
            model=model,
            reward=warp_reward_fn,
            cfg=ps.planner,
        )
    elif ps.backend == "c":
        from asi.algos.c.predictive_sampling_cffi import PlannerC
        from asi.algos.c._predictive_sampling_c import lib, ffi
        model_ptr = ffi.cast("mjModel*", model._address)

        if isinstance(planner_task, UnimalWalkerTaskSettings):
            lib.unimal_walker_init(
                model_ptr,
                planner_task.velocity_goal,
                planner_task.w_ctrl_penalty,
                planner_task.w_speed_error,
                planner_task.w_head_ground_penalty,
                planner_task.w_height,
                1 if planner_task.velocity_frame == "localx" else 0,
            )
            c_reward_fn = lib.reward_unimal_walker
        elif isinstance(planner_task, UnimalManipulationTaskSettings):
            # Backward/forward compatibility across built C-extension versions:
            # older builds take 5 args (no head-ground weight), newer builds take 6.
            try:
                lib.unimal_manipulation_init(
                    model_ptr,
                    planner_task.w_ctrl_penalty,
                    planner_task.w_push_reward,
                    planner_task.w_contact_reward,
                    planner_task.w_far_box_penalty,
                    planner_task.w_head_ground_penalty,
                    planner_task.w_height,
                )
            except TypeError:
                try:
                    warnings.warn(
                        "Using intermediate C extension without manipulation far-box penalty argument. "
                        "Rebuild with `python asi/algos/c/build_predictive_sampling.py` to enable it.",
                        RuntimeWarning,
                    )
                    lib.unimal_manipulation_init(
                        model_ptr,
                        planner_task.w_ctrl_penalty,
                        planner_task.w_push_reward,
                        planner_task.w_contact_reward,
                        planner_task.w_head_ground_penalty,
                        planner_task.w_height,
                    )
                except TypeError:
                    warnings.warn(
                        "Using older C extension without manipulation head-ground/far-box arguments. "
                        "Rebuild with `python asi/algos/c/build_predictive_sampling.py` to enable them.",
                        RuntimeWarning,
                    )
                    lib.unimal_manipulation_init(
                        model_ptr,
                        planner_task.w_ctrl_penalty,
                        planner_task.w_push_reward,
                        planner_task.w_contact_reward,
                        planner_task.w_height,
                    )
            c_reward_fn = lib.reward_unimal_manipulation
        elif isinstance(planner_task, UnimalOrientationTaskSettings):
            lib.unimal_orientation_init(
                model_ptr,
                planner_task.w_ctrl_penalty,
                planner_task.w_orientation_reward,
                planner_task.w_contact_reward,
                planner_task.w_distance_penalty,
                planner_task.w_head_ground_penalty,
            )
            c_reward_fn = lib.reward_unimal_orientation
        else:
            raise NotImplementedError(f"Task type {type(planner_task)} unsupported for C backend.")

        # Derive C planner seed deterministically from ps.seed.
        if ps.seed is None:
            c_seed = int(rng.integers(0, 2**31))
        elif isinstance(ps.seed, np.random.SeedSequence):
            c_seed = int(np.random.default_rng(ps.seed).integers(0, 2**31))
        else:
            c_seed = int(ps.seed) % (2**31)
        planner = PlannerC(
            model,
            c_reward_fn,
            horizon=ps.planner.horizon,
            splinestep=ps.planner.splinestep,
            planstep=ps.planner.planstep,
            nsample=ps.planner.nsample,
            noise_scale=ps.planner.noise_scale,
            nimprove=ps.planner.nimprove,
            interp=ps.planner.interp,
            limits=ps.planner.limits,
            seed=c_seed,
        )
    elif ps.backend == "py":
        planner = Planner(
            model=model,
            reward=planner_reward_fn,
            cfg=ps.planner,
        )
    else:
        raise ValueError

    sim_hz = round(1 / model.opt.timestep)

    # Setup viewer if enabled
    if ps.viewer:
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -20
        viewer.cam.distance = 5
        viewer_update_interval = sim_hz // ps.viewer_fps

    if ps.output_path is not None:
        ps.output_path.mkdir(parents=True, exist_ok=True)
        video_path = ps.output_path / "video.mp4"
        config_path = ps.output_path / "settings.json"
        with open(config_path, "w") as f:
            json.dump({
                "ps": attrs.asdict(ps, value_serializer=_path_to_str),
                "task": attrs.asdict(task, value_serializer=_path_to_str)
            }, f, indent=4)

        writer: FFmpegVideoWriter | None = None
        renderer: mujoco.Renderer | None = None
        frame_capture_interval: int | None = None
        if ps.save_video:
            # Downsample video frame rate from simulation freq
            renderer = mujoco.Renderer(model, height=ps.height, width=ps.width)
            assert sim_hz % ps.video_fps == 0
            frame_capture_interval = sim_hz // ps.video_fps
            renderer.update_scene(data, camera=ps.camera)
            frame = renderer.render()
            H, W, C = frame.shape
            assert C == 3
            writer = FFmpegVideoWriter(
                video_path,
                height=H,
                width=W,
                fps=ps.video_fps,
                codec=ps.codec,
                bitrate=ps.bitrate,
            )
    
    score = 0
    pbar = (tqdm if ps.show_pbar else lambda x: x)

    for t in pbar(range(ps.nsteps)):
        # Improve policy
        if  (t % ps.replan_interval) == 0:
            planner_kwargs = {}
            if ps.backend == "py":
                planner_kwargs |= {"rng": rng}
            planner.improve_policy(
                data.qpos, data.qvel, data.act, data.time, data.mocap_pos, data.mocap_quat, **planner_kwargs
            )
        # Get action from policy
        act = planner.action_from_policy(data.time)
        data.ctrl = act
        # Step simulation
        mujoco.mj_step(model, data)
        # Compute score
        r = scoring_reward_fn(model, data)
        score += r

        # Render and save frame
        if ps.output_path is not None and ps.save_video and writer is not None and renderer is not None and frame_capture_interval is not None:
            if (t % frame_capture_interval == 0):
                renderer.update_scene(data, camera=ps.camera)
                frame = renderer.render()
                writer.write_frame(frame)
            
        # Update viewer
        if ps.viewer:
            if (t % viewer_update_interval == 0):
                viewer.sync()

    if ps.output_path is not None and ps.save_video and writer is not None:
        writer.close()
        print(f"Simulation finished. Video saved to {video_path}.")

    if ps.viewer:
        viewer.close()

    return AtomicSolveResults(
        score=score,
        solve_time=time.time() - start_time,
    )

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

if __name__ == "__main__":
    settings = tyro.extras.overridable_config_cli({
        k: (k, v)
        for k, v in atomic_defaults.items()
    })
    
    settings = nested_attrs_evolve(
        settings,
        {"ps": {"show_pbar": True}}
    )
    rich.print(solve_atomic(settings.ps, settings.task))
