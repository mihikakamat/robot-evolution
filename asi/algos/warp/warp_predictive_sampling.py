# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations

from typing import Callable, Tuple

import attrs
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from einops import rearrange, repeat

from asi.algos.py.predictive_sampling import PlannerSettings

def warp_rollout(
    qpos: np.ndarray,
    qvel: np.ndarray,
    act: np.ndarray,
    time: float,
    mocap_pos: np.ndarray,
    mocap_quat: np.ndarray,
    mjm: mujoco.MjModel,
    model: mjw._src.types.Model,
    data: mjw._src.types.Data,
    reward: Callable,
    policy: WarpPolicy,
    horizon: float,
) -> np.ndarray:
  """Return total return by rollout out plan with forward dynamics.

  Args:
      qpos: initial configuration
      qvel: initial velocity
      act: initial activation
      time: current time
      mocap_pos: motion-capture body positions
      mocap_quat: motion-capture body orientations
      model: MuJoCo model
      data: MuJoCo data
      reward: function returning per-timestep reward value
      policy: plan for computing action at given time
      horizon: planning duration (seconds)

  Returns:
      total return (normalized by number of planning steps)
  """
  # number of steps
  steps = int(horizon / mjm.opt.timestep)

  # reset data
  mjw.reset_data(model, data)
  
  numpy_to_warp = lambda x, wp_dtype: wp.from_numpy(repeat(x.astype(np.float32), '... -> w ...', w=data.nworld), dtype=wp_dtype)

  # initialize state
  data.qpos = numpy_to_warp(qpos, wp.float32)
  data.qvel = numpy_to_warp(qvel, wp.float32)
  data.act = numpy_to_warp(act, wp.float32)
  data.time = wp.full(shape=(data.nworld,), value=time, dtype=wp.float32)
  data.mocap_pos = numpy_to_warp(mocap_pos, wp.vec3f)
  data.mocap_quat = numpy_to_warp(mocap_quat, wp.quatf)

  # initialize reward
  total_reward = np.zeros(data.nworld, dtype=np.float32)

  # simulate
  for t in range(steps):
    # get action from policy
    action = policy.action(data.time[0:1].numpy())
    action = rearrange(action, 'w 1 a -> w a')
    data.ctrl = wp.from_numpy(action, dtype=wp.float32)

    # step dynamics
    mjw.step(model, data)

    # evaluate reward after step
    r = reward(mjm, data)
    total_reward += r

  # terminal reward
  data.ctrl = wp.zeros((data.nworld, model.nu), dtype=wp.float32)
  r = reward(mjm, data)
  total_reward += r
  
  return total_reward / (steps + 1)

class WarpPolicy:
  """Policy class for predictive sampling rollouts with warp."""

  def __init__(
    self,
    nworld: int,
    naction: int,
    horizon: float,
    splinestep: float,
    interp: str = "zero",
    limits: np.ndarray | None = None,
  ):
    """Initialize policy class.

    Args:
        naction: number of actions
        horizon: planning horizon (seconds)
        splinestep: interval length between spline points
        interp (optional): type of action interpolation. Defaults to "zero".
        limits (optional): lower and upper bounds on actions. Defaults to None.
    """
    self._nworld = nworld
    self._naction = naction
    self._splinestep = splinestep
    self._horizon = horizon
    self._nspline = int(horizon / splinestep) + 1
    self._parameters = np.zeros((self._nworld, self._nspline, self._naction), dtype=float)
    self._times = np.array(
        [t * self._splinestep for t in range(self._nspline)], dtype=float
    )
    self._interp = interp
    self._limits = limits

  def clamp(self, action: np.ndarray):
    if self._limits is not None:
      lo = rearrange(self._limits[:, 0], 'a -> 1 1 a')
      hi = rearrange(self._limits[:, 1], 'a -> 1 1 a')
      return np.clip(action, lo, hi)
    return action
  
  def update_nominal(self, nominal_params: np.ndarray, noise_scale: float):
    # [1, nspline, naction]
    nominal_params = rearrange(nominal_params, 's a -> 1 s a')
    # [nworld, nspine, naction]
    self._parameters[:] = nominal_params
    # for all indices >= 1, we want to add noise to the params, index 0 is nominal
    z = np.random.normal(scale=noise_scale, size=(self._nworld - 1, self._nspline, self._naction))
    self._parameters[1:] = self.clamp(self._parameters[1:] + z)

  def action(self, times: np.ndarray[float] | float, idx: int | None = None) -> np.ndarray:
    """Return action from policy at time.

    Args:
        time: time value to evaluate plan for action

    Returns:
        interpolated action at time for each world
        [nworld, len(times), naction]
    """
    single_timestep = False
    if isinstance(times, float):
      single_timestep = True
      times = np.array([times])

    if idx is None:
      params = self._parameters
    else:
      params = self._parameters[idx:(idx+1)]

    # find interval containing time
    hi = np.searchsorted(self._times, times, side='right')
    lo = hi - 1
    
    clip_in_bounds = lambda x: np.clip(x, 0, self._nspline - 1)
    
    # both lo and hi are of shape len(times)
    lo = clip_in_bounds(lo)
    hi = clip_in_bounds(hi)

    # normalized time
    t = (times - self._times[lo]) / np.maximum(
      self._times[hi] - self._times[lo],
      self._splinestep,
    )

    if self._interp == "cubic":
      # spline coefficients
      c0 = 2.0 * t * t * t - 3.0 * t * t + 1.0
      c1 = (t * t * t - 2.0 * t * t + t) * (
          self._times[hi] - self._times[lo]
      )
      c2 = -2.0 * t * t * t + 3 * t * t
      c3 = (t * t * t - t * t) * (
          self._times[hi] - self._times[lo]
      )

      # slopes
      m0 = 0.5 * (self._times[hi] - self._times[clip_in_bounds(lo - 1)]) / self._splinestep
      m1 = 0.5 * (self._times[clip_in_bounds(hi + 1)] - self._times[lo]) / self._splinestep

      # interpolation
      result = self.clamp(
          c0 * params[:, lo]
          + c1 * m0
          + c2 * params[:, hi]
          + c3 * m1
      )
    elif self._interp == "linear":
      result = self.clamp(
          (1.0 - t) * params[:, lo]
          + t * params[:, hi]
      )
    elif self._interp == "zero":
      result = self.clamp(params[:, lo])
    else:
      raise ValueError
      
    #boundary case
    result = np.where(rearrange(lo == hi, 't -> 1 t 1'), self.clamp(params[:, lo]), result)
    if single_timestep:
      result = rearrange(result, 'w 1 d -> w d')
    return result


  def resample(self, time: float):
    """Resample plan starting from time.

    Args:
        time: time value to start updated plan
    """
    # new times and parameters
    times = np.array(
        [i * self._splinestep + time for i in range(self._nspline)], dtype=float
    )
    params = self.action(times)
    # update
    self._times[:] = times
    self._parameters[:] = params


class WarpPlanner:
  """Predictive sampling planner class."""

  def __init__(
      self,
      model: mujoco.MjModel,
      reward: Callable,
      cfg: PlannerSettings,
    ):
    """Initialize planner.

    Args:
        model: MuJoCo model
        reward: function returning per-timestep reward value
        horizon: planning duration (seconds)
        splinestep: interval length between spline points
        planstep: interval length between forward dynamics steps
        nsample: number of noisy plans to evaluate
        noise_scale: standard deviation of zero-mean Gaussian
        nimprove: number of iterations to improve plan for fixed initial
          state
        interp: type of action interpolation. Defaults to
          "zero".
        limits: lower and upper bounds on action. Defaults to
          True.
    """
    self._model = model.__copy__()
    self._model.opt.timestep = cfg.planstep
    self._reward = reward
    self._horizon = cfg.horizon
    self._nsample = cfg.nsample
    self._noise_scale = cfg.noise_scale
    self._nimprove = cfg.nimprove
    self._nworld = (self._nsample + 1) # 1 to evaluate "nominal" policy + nsample to evaluate candidates

    # warp fields
    self._model_wp = mjw.put_model(self._model)
    self._data_wp = mjw.make_data(self._model, nworld=self._nworld)

    self.policy = WarpPolicy(
        self._nworld,
        model.nu,
        self._horizon,
        cfg.splinestep,
        interp=cfg.interp,
        limits=model.actuator_ctrlrange if cfg.limits else None,
    )
    self.best_idx = 0

  def action_from_policy(self, time: float) -> np.ndarray:
    """Return action at time from policy.

    Args:
        time: time to evaluate plan for action

    Returns:
        action interpolation at time
    """
    return self.policy.action(time, idx=0)

  def improve_policy(
      self,
      qpos: np.ndarray,
      qvel: np.ndarray,
      act: np.ndarray,
      time: float,
      mocap_pos: np.ndarray,
      mocap_quat: np.ndarray,
      imm_horizon_steps: int,
  ):
    """Iteratively improve plan via searching noisy plans.

    Args:
        qpos: initial configuration
        qvel: initial velocity
        act: initial activation
        time: current time
        mocap_pos: motion-capture body position
        mocap_quat: motion-capture body orientation
    """
    # resample
    self.policy.resample(time)

    for _ in range(self._nimprove):
      # evaluate nominal policy
      results = warp_rollout(
          qpos,
          qvel,
          act,
          time,
          mocap_pos,
          mocap_quat,
          self._model,
          self._model_wp,
          self._data_wp,
          self._reward,
          self.policy,
          self._horizon,
      )
      # find best policy
      idx = np.argmax(results.total_reward, axis=0)
      # update nominal
      self.policy.update_nominal(
        self.policy._parameters[idx], noise_scale=self._noise_scale
      )

    return    
