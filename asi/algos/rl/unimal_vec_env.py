from rsl_rl.env.vec_env import VecEnv
from typing import Literal
from pathlib import Path
from asi.atomic.task import TaskSettings
from asi.algos.rl.settings import RunnerSettings
from abc import ABC, abstractmethod
import attrs
import mujoco
import mujoco_warp as mjw
import warp as wp
import numpy as np
import torch
from tensordict import TensorDict
from functools import cached_property
from asi.atomic.terrains import gen_terrain

class RLInstabilityAbort(RuntimeError):
    """Raised when rollout becomes globally unstable and training should abort."""

class UnimalVecEnv(VecEnv):

    def __init__(
        self,
        num_envs: int,
        model_path: Path | str,
        max_episode_length: int,
        runner_cfg: RunnerSettings,
        task_cfg: TaskSettings,
        device: str | int,
        timestep: float,
        spline_interval: int,
        spline_interp: Literal["zero", "linear"],
        use_warp: bool,
        terrain: Literal["rough", "flat"] = "flat",
    ):
        self.device = device
        self.num_envs = num_envs
        self.mjm = mujoco.MjModel.from_xml_path(str(model_path))
        self.mjm.opt.timestep = timestep
        self.terrain = terrain

        if self.terrain == "rough" and self.mjm.nhfield == 0:
            raise ValueError(
                f"Model '{model_path}' has no hfield, but terrain='rough' was requested."
            )
        # Populate heightfield data (rough) or clear it (flat) before env data creation.
        seed = int(runner_cfg.seed) if getattr(runner_cfg, "seed", None) is not None else None
        gen_terrain(self.mjm, terrain=self.terrain, rng=np.random.default_rng(seed))

        self.use_warp = use_warp

        if self.use_warp:
            self.m = mjw.put_model(self.mjm)
            # Keep a larger constraint buffer to avoid nefc/njmax overflows on
            # high-contact morphologies/tasks.
            self.d = mjw.make_data(self.mjm, nworld=self.num_envs, njmax=512, nconmax=128)
            self.mjd = None
        else:
            assert num_envs == 1, "Python backend only supports single env"
            self.m = None
            self.mjd = mujoco.MjData(self.mjm)

        self.num_actions = self.mjm.nu
        self.limits = torch.from_numpy(self.mjm.actuator_ctrlrange).to(device=device, dtype=torch.float32) # (nu, 2)

        self.max_episode_length = max_episode_length
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.last_actions_buf = torch.zeros((self.num_envs, self.mjm.nu), dtype=torch.float32, device=device)
        self.task_cfg = task_cfg
        self.runner_cfg = runner_cfg
        self.spline_interval = spline_interval
        self.spline_interp = spline_interp

        # Track unstable environments for penalty
        self.unstable_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        # Abort only if severe instability repeats, to avoid over-pruning morphologies.
        self._all_unstable_events = 0
        self._max_all_unstable_events = 5

    @cached_property
    def cfg(self):
        cfg = attrs.asdict(self.runner_cfg, recurse=True)
        cfg["device"] = self.device  # Add device to cfg for OnPolicyRunner
        return cfg

    def check_alive(self):
        return torch.ones(self.num_envs, dtype=torch.bool, device=self.device) 
        # wp.to_torch(read_warp_sensor("torso_pos"))[..., 2] >= self.min_torso_height

    @abstractmethod
    def get_reward(self):
        pass

    def get_observations(self) -> TensorDict:
        obs = torch.cat([self.read_qpos(), self.read_qvel(), self.last_actions_buf], dim=-1)
        self.unstable_envs = self.detect_instability(obs)

        # Sanitize observations: replace NaN and extreme values with zeros
        # to prevent NaN propagation in neural networks downstream
        if torch.any(self.unstable_envs):
            # Replace NaN with 0
            obs = torch.where(torch.isnan(obs), torch.zeros_like(obs), obs)
            # Clamp extreme values to prevent overflow
            obs = torch.clamp(obs, -1e6, 1e6)

        return TensorDict({"policy": obs})
    

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        for substep in range(self.spline_interval):
            if self.spline_interp == "linear":
                t = ((substep + 1) / self.spline_interval)
                u = self.last_actions_buf * (1 - t) + actions * t
            else:
                u = actions
            u = self.clamp(u)
            self.substep(u)

        obs = self.get_observations()
        alive = self.check_alive()
        rews = self.get_reward()

        # Apply large negative reward to unstable environments
        rews[self.unstable_envs] = -100.0

        # Force termination of unstable environments
        dones = (~alive) | (self.episode_length_buf >= self.max_episode_length) | self.unstable_envs
        extras = {"episode": {"reward": self.get_extras()}}

        # Abort training early only if complete instability repeats several times.
        if bool(torch.all(self.unstable_envs).item()):
            self._all_unstable_events += 1
            if self._all_unstable_events >= self._max_all_unstable_events:
                raise RLInstabilityAbort(
                    "Aborting RL rollout: all environments became unstable too often "
                    f"({self._all_unstable_events} times)."
                )

        self.reset(dones)
        self.episode_length_buf += 1
        self.episode_length_buf[dones] = 0
        self.last_actions_buf[:] = actions
        self.last_actions_buf[dones] = 0.

        return (obs, rews, dones, extras)
    
    def substep(self, u):
        if self.use_warp:
            wp.copy(self.d.ctrl, wp.from_torch(u))
            mjw.step(self.m, self.d)
        else:
            self.mjd.ctrl[:] = u.squeeze(0).detach().numpy()
            mujoco.mj_step(self.mjm, self.mjd)
    
    def clamp(self, action: torch.Tensor):
        if self.limits is not None:
            lo = self.limits[:, 0]
            hi = self.limits[:, 1]
            return torch.clamp(action, lo, hi)
        return action
    
    @abstractmethod
    def get_extras(self):
        pass

    def read_sensor(self, name) -> torch.Tensor:
        if self.use_warp:
            return wp.to_torch(read_warp_sensor(name, self.d, self.mjm))
        else:
            return torch.from_numpy(self.mjd.sensor(name).data.astype(np.float32)).to(self.device).unsqueeze(0)
        
    def read_qpos(self) -> torch.Tensor:
        if self.use_warp:
            return wp.to_torch(self.d.qpos)
        else:
            return torch.from_numpy(self.mjd.qpos.astype(np.float32)).to(self.device).unsqueeze(0)
        
    def read_qvel(self) -> torch.Tensor:
        if self.use_warp:
            return wp.to_torch(self.d.qvel)
        else:
            return torch.from_numpy(self.mjd.qvel.astype(np.float32)).to(self.device).unsqueeze(0)

    def reset(self, dones: torch.Tensor) -> None:
        if self.use_warp:
            mjw.reset_data(self.m, self.d, wp.from_torch(dones))
        else:
            if dones.cpu().squeeze().item() > 0:
                mujoco.mj_resetData(self.mjm, self.mjd)

    def detect_instability(self, x: torch.Tensor) -> torch.Tensor:
        """
        Detect unstable environments based on NaN or extreme values in observations.
        Returns a boolean mask indicating which environments are unstable.

        Args:
            x: Observation tensor of shape (num_envs, obs_dim)

        Returns:
            Boolean tensor of shape (num_envs,) where True indicates instability
        """
        if x.ndim == 1:
            # Per-env scalar input (e.g., rewards): keep elementwise mask.
            if x.shape[0] != self.num_envs:
                raise ValueError(
                    f"Expected 1D tensor with length num_envs={self.num_envs}, got shape={tuple(x.shape)}"
                )
            has_nan = torch.isnan(x)
            has_extreme = torch.abs(x) > 1e6
            unstable = has_nan | has_extreme
        else:
            # Per-env vector input (e.g., observations): reduce over feature dims.
            has_nan = torch.any(torch.isnan(x), dim=-1)
            has_extreme = torch.any(torch.abs(x) > 1e6, dim=-1)
            unstable = has_nan | has_extreme
            if unstable.shape[0] != self.num_envs:
                raise ValueError(
                    f"Expected per-env instability mask length {self.num_envs}, got shape={tuple(unstable.shape)}"
                )

        # Log instability for debugging (only first occurrence)
        if torch.any(unstable):
            unstable_indices = torch.nonzero(unstable).squeeze(-1)
            print(f"Warning: Detected instability in {unstable.sum().item()} environment(s) at indices: {unstable_indices.tolist()}")

        return unstable

    def check_nan(self, x: torch.Tensor):
        """
        Legacy method for backward compatibility with subclasses.
        Detects instability and updates the unstable_envs mask.

        Args:
            x: Tensor to check (typically rewards)
        """
        unstable = self.detect_instability(x)
        if unstable.shape != self.unstable_envs.shape:
            raise ValueError(
                f"Instability mask shape {tuple(unstable.shape)} does not match env mask shape {tuple(self.unstable_envs.shape)}"
            )
        # Update the unstable_envs mask (OR operation to catch any instability)
        self.unstable_envs = self.unstable_envs | unstable

def read_warp_sensor(sensor_name: str, data: mjw._src.types.Data, mjm: mujoco.MjModel) -> wp.array:
    sensor = mjm.sensor(sensor_name)
    sensor_adr = int(sensor.adr[0])
    sensor_dim = int(sensor.dim[0])
    return data.sensordata[:, sensor_adr : sensor_adr + sensor_dim]
