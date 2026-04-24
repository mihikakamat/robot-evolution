# C Implementation of Predictive Sampling

This directory contains a pure C implementation of the predictive sampling algorithm using the MuJoCo C API, with Python bindings via cffi.

## Files

- `predictive_sampling_c.h` - C header file with API declarations
- `predictive_sampling_c.c` - C implementation of the algorithm
- `build_predictive_sampling.py` - cffi build script
- `predictive_sampling_cffi.py` - Python wrapper providing a convenient interface
- `rewards.h` / `rewards.c` - Example reward functions

## Building

### Prerequisites

1. MuJoCo installed (the Python bindings should already have this)
2. cffi installed: `pip install cffi`
3. A C compiler (gcc, clang, or MSVC on Windows)

### Build Steps

Build the extension from the project root:
```bash
python asi/algos/c/build_predictive_sampling.py
pip install -e .
```

This will compile the C code and create a shared library that can be imported from Python.

## Reward Functions

The reward function must be implemented in C for performance. The signature is:

```c
double my_reward(const mjModel* m, const mjData* d);
```

See `rewards.c` for examples:

```c
/* Reward forward velocity */
double reward_forward_velocity(const mjModel* m, const mjData* d) {
    return d->qvel[0];
}

/* Reward height */
double reward_height(const mjModel* m, const mjData* d) {
    return d->xpos[1 * 3 + 2];  /* z coordinate of body 1 */
}
```

To use your own reward function:

1. Add your reward function to `rewards.c` (or create a new file)
2. Add the source file to `build_predictive_sampling.py`
3. Rebuild the extension

## Usage

```python
import mujoco
import numpy as np
from asi.algos.predictive_sampling_cffi import PlannerC
from asi.algos._predictive_sampling_c import lib

# Load your model
model = mujoco.MjModel.from_xml_file("your_model.xml")
data = mujoco.MjData(model)

# Get C reward function pointer
reward_func = lib.reward_forward_velocity

# Create planner
planner = PlannerC(
    model,
    reward_func,
    horizon=0.8,
    splinestep=0.05,
    planstep=0.01,
    nsample=10,
    noise_scale=0.1,
    nimprove=10,
    interp="zero",
    limits=True,
)

# Improve policy
planner.improve_policy(
    data.qpos,
    data.qvel,
    data.act,
    data.time,
    data.mocap_pos,
    data.mocap_quat,
)

# Get action
action = planner.action_from_policy(data.time)
```

## API Reference

### PlannerC Class

#### Constructor
```python
PlannerC(
    model: mujoco.MjModel,
    reward_func,              # C function pointer (RewardFunc)
    horizon: float = 0.8,
    splinestep: float = 0.05,
    planstep: float = 0.01,
    nsample: int = 10,
    noise_scale: float = 0.1,
    nimprove: int = 10,
    interp: str = "zero",
    limits: bool = True,
)
```

#### Methods

- `action_from_policy(time: float) -> np.ndarray`
  - Returns the action at the specified time from the current policy

- `improve_policy(qpos, qvel, act, time, mocap_pos, mocap_quat)`
  - Iteratively improves the policy using predictive sampling

#### Properties

- `policy_parameters: np.ndarray` - Current policy parameters (naction x nspline)
- `policy_times: np.ndarray` - Time points for the policy (nspline,)

### Parameters

- `horizon` - Planning horizon in seconds
- `splinestep` - Interval between spline points
- `planstep` - Timestep for planning (can differ from model timestep)
- `nimprove` - Number of improvement iterations
- `nsample` - Number of noisy samples per iteration
- `noise_scale` - Standard deviation of Gaussian noise
- `interp` - Interpolation type ("zero", "linear", or "cubic")
- `limits` - Whether to enforce actuator limits

## Performance

The C implementation is significantly faster than the pure Python version because:
- No Python/C callback overhead for reward evaluation
- MuJoCo C API called directly
- All rollouts computed in pure C

## Memory Safety

- The C code properly cleans up all allocated memory
- The Python wrapper uses `__del__` to ensure planner resources are freed
- Avoid keeping references to policy parameters after the planner is destroyed

## Troubleshooting

### Build fails with LTO errors on macOS

The build script sets `CC=/usr/bin/gcc` to avoid conda's LTO issues.

### Runtime error: "Failed to create planner"

Check that:
- Your model is valid
- The configuration parameters are reasonable
- You have enough memory

### Segmentation fault

This could indicate:
- Invalid array sizes passed to C functions
- Planner was destroyed but still being used
- Model/data pointer issues
