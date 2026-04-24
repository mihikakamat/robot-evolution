"""Python wrapper for C implementation of predictive sampling using cffi.

The reward function must be implemented in C. See rewards.c for examples.
"""

from __future__ import annotations

import numpy as np
import mujoco
import subprocess
import sys
from pathlib import Path

def _import_or_build_c_extension():
    try:
        from asi.algos.c._predictive_sampling_c import ffi, lib
        return ffi, lib
    except ImportError:
        pass

    # Build once across processes using a filesystem lock.
    try:
        import fcntl
    except ImportError as e:
        raise ImportError(
            "C extension not built and fcntl unavailable for safe auto-build. "
            "Run: python asi/algos/c/build_predictive_sampling.py"
        ) from e

    c_dir = Path(__file__).resolve().parent
    repo_root = c_dir.parents[2]
    lock_path = c_dir / ".predictive_sampling_build.lock"
    build_script = c_dir / "build_predictive_sampling.py"

    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        # Another process may have built it while we waited.
        try:
            from asi.algos.c._predictive_sampling_c import ffi, lib
            return ffi, lib
        except ImportError:
            pass

        subprocess.check_call([sys.executable, str(build_script)], cwd=str(repo_root))

    # Final import after successful build.
    from asi.algos.c._predictive_sampling_c import ffi, lib
    return ffi, lib


try:
    ffi, lib = _import_or_build_c_extension()
except Exception as e:
    raise ImportError(
        "C extension not built. Run: python asi/algos/c/build_predictive_sampling.py"
    ) from e


class PlannerC:
    """C-based Predictive sampling planner class using cffi.

    The reward function must be implemented in C and passed as a function pointer.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        reward_func,  # C function pointer (RewardFunc)
        horizon: float = 0.8,
        splinestep: float = 0.05,
        planstep: float = 0.01,
        nsample: int = 10,
        noise_scale: float = 0.1,
        nimprove: int = 10,
        interp: str = "zero",
        limits: bool = True,
        seed: int = 0,
    ):
        """Initialize planner.

        Args:
            model: MuJoCo model
            reward_func: C function pointer of type RewardFunc
            horizon: planning duration (seconds)
            splinestep: interval length between spline points
            planstep: interval length between forward dynamics steps
            nsample: number of noisy plans to evaluate
            noise_scale: standard deviation of zero-mean Gaussian
            nimprove: number of iterations to improve plan
            interp: type of action interpolation ("zero", "linear", "cubic")
            limits: whether to enforce actuator limits
            seed: random seed for reproducibility
        """
        self._py_model = model

        # Get pointer to MuJoCo model
        model_ptr = ffi.cast("mjModel*", model._address)

        # Create the planner
        interp_bytes = interp.encode('utf-8')
        self._planner = lib.planner_create(
            model_ptr,
            reward_func,
            horizon,
            splinestep,
            planstep,
            nsample,
            noise_scale,
            nimprove,
            interp_bytes,
            1 if limits else 0,
            seed
        )

        if self._planner == ffi.NULL:
            raise RuntimeError("Failed to create planner")

    def __del__(self):
        """Cleanup planner resources."""
        if hasattr(self, '_planner') and self._planner != ffi.NULL:
            lib.planner_destroy(self._planner)

    def action_from_policy(self, time: float) -> np.ndarray:
        """Return action at time from policy.

        Args:
            time: time to evaluate plan for action

        Returns:
            action interpolation at time
        """
        naction = self._py_model.nu
        action_out = np.zeros(naction, dtype=np.float64)
        action_ptr = ffi.cast("double*", ffi.from_buffer(action_out))

        lib.planner_action_from_policy(self._planner, time, action_ptr)

        return action_out

    def improve_policy(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        act: np.ndarray,
        time: float,
        mocap_pos: np.ndarray,
        mocap_quat: np.ndarray,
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
        # Ensure arrays are contiguous and correct dtype
        qpos = np.ascontiguousarray(qpos, dtype=np.float64)
        qvel = np.ascontiguousarray(qvel, dtype=np.float64)
        act = np.ascontiguousarray(act, dtype=np.float64)
        mocap_pos = np.ascontiguousarray(mocap_pos.flatten(), dtype=np.float64)
        mocap_quat = np.ascontiguousarray(mocap_quat.flatten(), dtype=np.float64)

        # Get pointers
        qpos_ptr = ffi.cast("double*", ffi.from_buffer(qpos))
        qvel_ptr = ffi.cast("double*", ffi.from_buffer(qvel))
        act_ptr = ffi.cast("double*", ffi.from_buffer(act)) if len(act) > 0 else ffi.NULL
        mocap_pos_ptr = ffi.cast("double*", ffi.from_buffer(mocap_pos)) if len(mocap_pos) > 0 else ffi.NULL
        mocap_quat_ptr = ffi.cast("double*", ffi.from_buffer(mocap_quat)) if len(mocap_quat) > 0 else ffi.NULL

        # Call C function
        lib.planner_improve_policy(
            self._planner,
            qpos_ptr,
            qvel_ptr,
            act_ptr,
            time,
            mocap_pos_ptr,
            mocap_quat_ptr
        )

    @property
    def policy_parameters(self) -> np.ndarray:
        """Get the current policy parameters."""
        policy = self._planner.policy
        naction = policy.naction
        nspline = policy.nspline

        params = np.zeros((naction, nspline), dtype=np.float64)
        for i in range(naction):
            for j in range(nspline):
                params[i, j] = policy.parameters[i * nspline + j]

        return params

    @property
    def policy_times(self) -> np.ndarray:
        """Get the policy time points."""
        policy = self._planner.policy
        nspline = policy.nspline

        times = np.zeros(nspline, dtype=np.float64)
        for i in range(nspline):
            times[i] = policy.times[i]

        return times


# Convenience alias
Planner = PlannerC
