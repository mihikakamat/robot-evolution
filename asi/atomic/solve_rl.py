#!/usr/bin/env python 

from asi.atomic.task import TaskSettings
from asi.algos.rl.unimal_vec_env import UnimalVecEnv
from asi.atomic.unimal_walker import UnimalWalkerVecEnv, UnimalWalkerTaskSettings
from asi.atomic.unimal_manipulation import UnimalManipulationVecEnv, UnimalManipulationTaskSettings
from asi.atomic.unimal_orientation import UnimalOrientationVecEnv, UnimalOrientationTaskSettings
from asi.algos.rl.settings import RunnerSettings
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
import attrs
import json
from pathlib import Path
from typing import Literal
import tyro
import torch.distributed as dist


# Monkey-patch OnPolicyRunner to not re-initialize process group if already initialized
_original_configure_multi_gpu = OnPolicyRunner._configure_multi_gpu

def _patched_configure_multi_gpu(self):
    """Patched version that checks if process group is already initialized."""
    import os
    import torch

    # Check if distributed training is enabled
    self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
    self.is_distributed = self.gpu_world_size > 1

    # If not distributed training, set local and global rank to 0 and return
    if not self.is_distributed:
        self.gpu_local_rank = 0
        self.gpu_global_rank = 0
        self.multi_gpu_cfg = None
        return

    # Get rank and world size
    self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
    self.gpu_global_rank = int(os.getenv("RANK", "0"))

    # Make a configuration dictionary
    self.multi_gpu_cfg = {
        "global_rank": self.gpu_global_rank,
        "local_rank": self.gpu_local_rank,
        "world_size": self.gpu_world_size,
    }

    # Check if user has device specified for local rank
    if self.device != f"cuda:{self.gpu_local_rank}":
        raise ValueError(
            f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
        )

    # Validate multi-GPU configuration
    if self.gpu_local_rank >= self.gpu_world_size:
        raise ValueError(
            f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
        )
    if self.gpu_global_rank >= self.gpu_world_size:
        raise ValueError(
            f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
        )

    # Initialize torch distributed (only if not already initialized)
    if not dist.is_initialized():
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)

    # Set device to the local rank
    torch.cuda.set_device(self.gpu_local_rank)

OnPolicyRunner._configure_multi_gpu = _patched_configure_multi_gpu


@attrs.define(frozen=True)
class RLSettings:
    model_path: Path | None = None
    output_path: Path | None = None
    runner: RunnerSettings = RunnerSettings()
    num_envs: int = 2048
    episode_length_s: int = 15
    device: str = "cuda"
    timestep: float = 0.002
    spline_interp: Literal["zero", "linear"] = "linear"
    spline_interval: int = 10
    num_iterations: int = 300
    terrain: Literal["rough", "flat"] = "flat"

    @property
    def max_episode_length(self):
        return int(round(self.episode_length_s / (self.timestep * self.spline_interval)))



@attrs.define(frozen=True)
class RLCLISettings:
    task: TaskSettings
    rl: RLSettings = RLSettings()


rl_defaults = {
    "Unimal-Walk": RLCLISettings(
        task=UnimalWalkerTaskSettings()
    ),
    "Unimal-Manipulation": RLCLISettings(
        task=UnimalManipulationTaskSettings()
    ),
    "Unimal-Orientation": RLCLISettings(
        task=UnimalOrientationTaskSettings()
    )
}

def solve_rl(rl: RLSettings, task: TaskSettings):
    print(f"[SOLVE_RL] rl.device: {rl.device}", flush=True)

    env_kwargs = dict(
        num_envs=rl.num_envs,
        model_path=rl.model_path,
        max_episode_length=rl.max_episode_length,
        runner_cfg=rl.runner,
        task_cfg=task,
        device=rl.device,
        timestep=rl.timestep,
        spline_interp=rl.spline_interp,
        spline_interval=rl.spline_interval,
        use_warp=True,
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
    else:
        raise ValueError(f"Unsupported task type for RL: {task.info_str}")

    rl.output_path.mkdir(parents=True, exist_ok=True)
    with open(rl.output_path / "config.json", "w") as f:
        json.dump({
            "rl": attrs.asdict(rl, value_serializer=_path_to_str),
            "task": attrs.asdict(task, value_serializer=_path_to_str),
        }, f, indent=4)
    print(f"[SOLVE_RL] env.cfg.get('device'): {env.cfg.get('device', 'NOT FOUND')}", flush=True)

    # Temporarily hide distributed environment variables so OnPolicyRunner runs in single-GPU mode
    # Each rank trains independently without parameter synchronization
    import os
    saved_env = {}
    dist_vars = ["WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"]
    for var in dist_vars:
        if var in os.environ:
            saved_env[var] = os.environ[var]
            del os.environ[var]

    try:
        runner = OnPolicyRunner(env=env, train_cfg=env.cfg, log_dir=rl.output_path, device=rl.device)
        runner.learn(num_learning_iterations=rl.num_iterations)
    finally:
        # Restore environment variables
        for var, value in saved_env.items():
            os.environ[var] = value


def _path_to_str(inst, field, value):
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == '__main__':
    settings = tyro.extras.overridable_config_cli({
        k: (k, v)
        for k, v in rl_defaults.items()
    })
    settings = attrs.evolve(
        settings,
    )
    solve_rl(settings.rl, settings.task)
