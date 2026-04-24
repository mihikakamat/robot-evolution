from asi.atomic.unimal_walker import UnimalWalkerVecEnv, UnimalWalkerTaskSettings
from asi.atomic.unimal_manipulation import UnimalManipulationVecEnv, UnimalManipulationTaskSettings
from asi.atomic.unimal_orientation import UnimalOrientationVecEnv, UnimalOrientationTaskSettings
from asi.atomic.solve_rl import RLSettings
import attrs
import json
from pathlib import Path
import torch
import tyro
import mujoco
import mujoco.viewer
from tqdm import tqdm
import time
from typing import get_type_hints
from rsl_rl.utils import resolve_callable


@attrs.define(frozen=True)
class ScoreRLSettings:
    model_path: Path
    cfg_path: Path
    checkpoint: Path
    nsteps: int
    use_warp: bool = False
    num_envs: int = 1
    device: str = "cpu"
    viewer: bool = False
    viewer_fps: int = 60
    no_reset: bool = False
    episode_length_s: float | None = None
    initial_root_z: float | None = None


def score_rl(settings: ScoreRLSettings):
    
    with open(settings.cfg_path, "r") as f:
        data = json.load(f)
        rl = nested_attrs_load(data["rl"], RLSettings)
        if data["task"]["info_str"] == "Unimal-Walk":
            task = nested_attrs_load(data["task"], UnimalWalkerTaskSettings)
        elif data["task"]["info_str"] == "Unimal-Manipulation":
            task = nested_attrs_load(data["task"], UnimalManipulationTaskSettings)
        elif data["task"]["info_str"] == "Unimal-Orientation":
            task = nested_attrs_load(data["task"], UnimalOrientationTaskSettings)
        else:
            raise RuntimeError(
                "Unsupported RL scoring task type in saved config. "
                f"Got info_str={data['task'].get('info_str')!r} from {settings.cfg_path}. "
                "Supported values are: 'Unimal-Walk',"
                "'Unimal-Manipulation'"
                "'Unimal-Orientation'"
            )
    task = task.for_morphology_scoring()
    if settings.episode_length_s is not None:
        rl = attrs.evolve(rl, episode_length_s=settings.episode_length_s)
    
    env_kwargs = dict(
        num_envs=settings.num_envs,
        model_path=rl.model_path,
        max_episode_length=rl.max_episode_length,
        runner_cfg=rl.runner,
        task_cfg=task,
        device=settings.device,
        timestep=rl.timestep,
        spline_interp=rl.spline_interp,
        spline_interval=rl.spline_interval,
        use_warp=settings.use_warp,
        terrain=rl.terrain,
    )
    if task.info_str == "Unimal-Walk":
        env = UnimalWalkerVecEnv(
            **env_kwargs
        )
    elif task.info_str == "Unimal-Manipulation":
        env = UnimalManipulationVecEnv(
            **env_kwargs
        )
    elif task.info_str == "Unimal-Orientation":
        env = UnimalOrientationVecEnv(
            **env_kwargs
        )
    if settings.initial_root_z is not None:
        root_adr = int(env.mjm.joint("root").qposadr[0])
        if env.use_warp:
            raise NotImplementedError("--initial-root-z is currently supported only with --use-warp false.")
        env.mjd.qpos[root_adr + 2] = float(settings.initial_root_z)
        mujoco.mj_forward(env.mjm, env.mjd)

    if settings.no_reset:
        def _no_reset(_dones):
            return None
        env.reset = _no_reset  # type: ignore[method-assign]
    
    sim_hz = round(1 / rl.timestep)

    # Setup viewer if enabled
    if settings.viewer:
        assert not settings.use_warp
        viewer = mujoco.viewer.launch_passive(env.mjm, env.mjd)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -20
        viewer.cam.distance = 5
        viewer_interval_steps = sim_hz // settings.viewer_fps
        viewer_interval_time = 1 / settings.viewer_fps

    checkpoint_state = torch.load(settings.checkpoint, map_location=settings.device)

    policy_cfg = env.cfg["policy"]
    obs = env.get_observations()
    actor_critic_class = resolve_callable(policy_cfg.pop("class_name"))
    actor_critic = actor_critic_class(
        obs, env.cfg["obs_groups"], env.num_actions, **policy_cfg
    ).to(settings.device)

    actor_critic.load_state_dict(checkpoint_state["model_state_dict"])

    obs = env.get_observations()
    ret = 0
    for i in tqdm(range(settings.nsteps)):
        action = actor_critic.act_inference(obs)
        obs, rews, dones, extras = env.step(action)
        if settings.viewer:
            if (i % viewer_interval_steps == 0):
                viewer.sync()
            time.sleep(viewer_interval_time)
        ret += rews
        if settings.no_reset and torch.any(dones):
            print(f"[score_rl] done reached at step {i}; exiting without reset")
            break
        
    if settings.viewer:
        viewer.close()

    return ret.mean().item()

def nested_attrs_load(data: dict, cls: type):
    resolved = {}
    for key, value in data.items():
        attr_type = get_type_hints(cls)[key]
        if isinstance(value, dict) and attrs.has(attr_type):
            resolved[key] = nested_attrs_load(value, attr_type)
        elif attr_type in [Path, float, int, list, tuple, str]:
            resolved[key] = attr_type(value)
        else:
            resolved[key] = value
    
    return cls(**resolved)

if __name__ == "__main__":
    settings = tyro.cli(ScoreRLSettings)
    score_rl(settings)
