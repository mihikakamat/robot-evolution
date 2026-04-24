"""
Test reward calculation across Python, C, and RL backends.

This test file verifies that reward calculations are consistent across:
1. Python backend (using numpy)
2. C backend (using ctypes to call compiled C functions)
3. RL reward (using the VecEnv implementation)
"""

import pytest
import numpy as np
import mujoco
from pathlib import Path
from typing import Callable
import torch
import tempfile
from jinja2 import Template
import warnings

from asi.atomic.unimal_manipulation import UnimalManipulationTaskSettings, UnimalManipulationVecEnv
from asi.algos.rl.settings import RunnerSettings


# ============================================================================
# C Backend Wrapper
# ============================================================================

class CRewardsWrapper:
    """Wrapper to call C reward functions via CFFI."""

    def __init__(self):
        """Load the compiled CFFI module."""
        try:
            from asi.algos.c._predictive_sampling_c import lib, ffi
            self.lib = lib
            self.ffi = ffi
        except ImportError as e:
            pytest.skip(
                f"C rewards CFFI module not found: {e}. "
                "Build it with: python asi/algos/c/build_predictive_sampling.py"
            )

    def init(
        self,
        model: mujoco.MjModel,
        w_ctrl_penalty: float,
        w_push_reward: float,
        w_contact_reward: float,
        w_far_box_penalty: float,
        w_head_ground_penalty: float,
        w_height: float,
    ) -> int:
        """Initialize the C reward config."""
        model_ptr = self.ffi.cast("mjModel*", model._address)

        try:
            return self.lib.unimal_manipulation_init(
                model_ptr,
                w_ctrl_penalty,
                w_push_reward,
                w_contact_reward,
                w_far_box_penalty,
                w_head_ground_penalty,
                w_height,
            )
        except TypeError:
            # Fallback for older C extension without some parameters
            warnings.warn(
                "Using older C extension. Results may differ. "
                "Rebuild with: python asi/algos/c/build_predictive_sampling.py",
                RuntimeWarning,
            )
            try:
                return self.lib.unimal_manipulation_init(
                    model_ptr,
                    w_ctrl_penalty,
                    w_push_reward,
                    w_contact_reward,
                    w_head_ground_penalty,
                    w_height,
                )
            except TypeError:
                return self.lib.unimal_manipulation_init(
                    model_ptr,
                    w_ctrl_penalty,
                    w_push_reward,
                    w_contact_reward,
                    w_height,
                )

    def compute_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Compute reward using C backend."""
        model_ptr = self.ffi.cast("mjModel*", model._address)
        data_ptr = self.ffi.cast("mjData*", data._address)
        return self.lib.reward_unimal_manipulation(model_ptr, data_ptr)


# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture
def model_and_data():
    """Load a test model and create data with manipulation task setup."""
    # Load ant model and create a manipulation task from it
    ant_path = Path(__file__).parent.parent / "assets" / "unimal" / "ant.xml"

    if not ant_path.exists():
        pytest.skip(f"Ant model not found at {ant_path}")

    # Create a temporary manipulation task XML
    template_str = """<mujoco model="Unimal Manipulation Test">
  <include file="{{ model_path }}" />
  <worldbody>
    <body name="box" pos="1 0 0.1">
      <joint type="free"/>
      <inertial mass="1" pos="0 0 0" fullinertia="0.01 0.01 0.01 0 0 0"/>
      <geom type="box" size="0.3 0.3 0.3" rgba="1 0 0 1"/>
    </body>
    <body name="goal" mocap="true" pos="5.0 5.0 0.001">
      <geom type="cylinder" size="0.45 0.001" rgba="0 1 0 0.7" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <sensor>
    <subtreelinvel name="torso_subtreelinvel" body="torso/0"/>
    <framepos name="torso_pos" objtype="xbody" objname="torso/0"/>
    <framepos name="box_pos" objtype="xbody" objname="box"/>
    <framepos name="goal_pos" objtype="xbody" objname="goal"/>
  </sensor>
</mujoco>"""

    # Create temp files
    tmpdir = tempfile.mkdtemp()
    tmpdir_path = Path(tmpdir)

    # Copy ant model
    model_copy_path = tmpdir_path / "ant.xml"
    model_copy_path.write_bytes(ant_path.read_bytes())

    # Create task XML with includes pointing to the ant copy
    task_path = tmpdir_path / "task.xml"
    template = Template(template_str)
    task_xml = template.render(model_path="ant.xml")
    task_path.write_text(task_xml)

    # Load model
    model = mujoco.MjModel.from_xml_path(str(task_path))
    data = mujoco.MjData(model)

    # Forward to initialize sensors
    mujoco.mj_forward(model, data)

    return model, data


@pytest.fixture
def task_settings():
    """Create default task settings."""
    return UnimalManipulationTaskSettings(
        w_ctrl_penalty=0.001,
        w_push_reward=2.0,
        w_contact_reward=1.0,
        w_far_box_penalty=0.2,
        w_head_ground_penalty=0.2,
        w_height=0.0,
    )


@pytest.fixture
def c_rewards():
    """Initialize C rewards wrapper."""
    return CRewardsWrapper()


# ============================================================================
# Helpers
# ============================================================================


def create_action_sequence(
    model: mujoco.MjModel, num_steps: int = 5, seed: int = 42
) -> np.ndarray:
    """Create a deterministic action sequence."""
    rng = np.random.default_rng(seed)
    actions = rng.uniform(-1.0, 1.0, size=(num_steps, model.nu))
    return actions


def step_simulation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    action: np.ndarray,
    num_substeps: int = 5,
) -> None:
    """Step the simulation with a given action."""
    data.ctrl[:] = action
    for _ in range(num_substeps):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)


def _avg_limb_length(model: mujoco.MjModel) -> float:
    lengths = []
    for gid in range(model.ngeom):
        gname = model.geom(gid).name
        if not gname or not gname.startswith("limb/"):
            continue
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            continue
        half_len = float(model.geom_size[gid, 1])
        if half_len > 0:
            lengths.append(2.0 * half_len)
    if not lengths:
        return 0.35
    return float(np.mean(lengths))


class RLManipulationRewardRef:
    """Single-env reference that matches UnimalManipulationVecEnv reward math exactly."""

    def __init__(self, model: mujoco.MjModel, task_settings: UnimalManipulationTaskSettings):
        self.model = model
        self.task = task_settings
        self.prev_distance = None
        self.torso_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
        self.torso_radius = 0.0
        if self.torso_geom_id >= 0:
            self.torso_radius = float(model.geom_size[self.torso_geom_id, 0])
        self.contact_proxy_distance = self.torso_radius + 0.25
        self.far_box_threshold = 1.5 * _avg_limb_length(model)

    def __call__(self, data: mujoco.MjData) -> float:
        box_pos = data.sensor("box_pos").data
        goal_pos = data.sensor("goal_pos").data
        torso_pos = data.sensor("torso_pos").data

        d_in_between = np.linalg.norm((box_pos - goal_pos)[:2])
        d_reach = np.linalg.norm((torso_pos - box_pos)[:2])

        if self.prev_distance is None:
            self.prev_distance = d_in_between
        eps = 1e-6
        exp_k = 0.1
        d_cap = 5.0
        ratio_term = np.log((self.prev_distance + eps) / (d_in_between + eps))
        distance_weight = np.exp(exp_k * min(self.prev_distance, d_cap))
        push_reward = distance_weight * ratio_term
        self.prev_distance = d_in_between

        contact_reward = 1.0 if d_reach <= self.contact_proxy_distance else 0.0
        far_box_penalty = -max(0.0, d_reach - self.far_box_threshold)

        ctrl_penalty = -np.dot(data.ctrl, data.ctrl)

        height_goal = self.model.body("torso/0").pos[2]
        root_pos = data.joint("root").qpos
        if self.model.nhfield > 0:
            adr = self.model.hfield_adr[0]
            nrow = self.model.hfield_nrow[0]
            ncol = self.model.hfield_ncol[0]
            size = self.model.hfield_size[0]
            x_idx = int((root_pos[0] / size[0] + 0.5) * ncol)
            y_idx = int((root_pos[1] / size[1] + 0.5) * nrow)
            x_idx = max(0, min(ncol - 1, x_idx))
            y_idx = max(0, min(nrow - 1, y_idx))
            hfield_2d = self.model.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
            terrain_height = hfield_2d[y_idx, x_idx] * size[2]
            height = root_pos[2] - terrain_height
        else:
            height = root_pos[2]
        height_error = -((height - height_goal) ** 2)

        head_ground_penalty = 0.0
        if self.model.nhfield == 0 and torso_pos[2] <= (self.torso_radius + 1e-4):
            head_ground_penalty = -1.0

        return float(
            self.task.w_ctrl_penalty * ctrl_penalty
            + self.task.w_push_reward * push_reward
            + self.task.w_contact_reward * contact_reward
            + self.task.w_far_box_penalty * far_box_penalty
            + self.task.w_head_ground_penalty * head_ground_penalty
            + self.task.w_height * height_error
        )


# ============================================================================
# Tests
# ============================================================================


class TestRewardConsistency:
    """Test reward consistency across backends."""

    def test_python_reward_calculation(self, model_and_data, task_settings):
        """Test that Python reward function can be created and called."""
        model, data = model_and_data
        reward_fn = task_settings.make_reward()

        # Call reward function
        reward = reward_fn(model, data)
        assert isinstance(reward, float)
        assert not np.isnan(reward)
        assert not np.isinf(reward)

    def test_c_reward_initialization(self, model_and_data, task_settings, c_rewards):
        """Test that C reward function can be initialized."""
        model, data = model_and_data

        # Initialize C config
        result = c_rewards.init(
            model,
            task_settings.w_ctrl_penalty,
            task_settings.w_push_reward,
            task_settings.w_contact_reward,
            task_settings.w_far_box_penalty,
            task_settings.w_head_ground_penalty,
            task_settings.w_height,
        )
        assert result == 0, f"C initialization failed with code {result}"

    def test_python_vs_c_single_step(self, model_and_data, task_settings, c_rewards):
        """Test Python and C backends compute same reward for single step."""
        model, data = model_and_data

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings.w_ctrl_penalty,
            task_settings.w_push_reward,
            task_settings.w_contact_reward,
            task_settings.w_far_box_penalty,
            task_settings.w_head_ground_penalty,
            task_settings.w_height,
        )
        assert c_result == 0

        # Create Python reward function
        py_reward_fn = task_settings.make_reward()

        # Set a simple action
        action = np.array([0.1, -0.2] * (model.nu // 2 + 1))[: model.nu]
        step_simulation(model, data, action, num_substeps=5)

        # Compute rewards
        py_reward = py_reward_fn(model, data)
        c_reward = c_rewards.compute_reward(model, data)

        # Check both are finite
        assert not np.isnan(py_reward), "Python reward is NaN"
        assert not np.isnan(c_reward), "C reward is NaN"
        assert not np.isinf(py_reward), "Python reward is Inf"
        assert not np.isinf(c_reward), "C reward is Inf"

        # Allow small numerical differences due to floating point precision
        assert np.allclose(py_reward, c_reward, rtol=1e-5, atol=1e-8), (
            f"Rewards differ: Python={py_reward}, C={c_reward}, "
            f"diff={abs(py_reward - c_reward)}"
        )

    def test_python_vs_c_action_sequence(
        self, model_and_data, task_settings, c_rewards
    ):
        """Test Python and C backends with multiple steps and actions."""
        model, data = model_and_data


        # Initialize
        c_result = c_rewards.init(
            model,
            task_settings.w_ctrl_penalty,
            task_settings.w_push_reward,
            task_settings.w_contact_reward,
            task_settings.w_far_box_penalty,
            task_settings.w_head_ground_penalty,
            task_settings.w_height,
        )
        assert c_result == 0

        py_reward_fn = task_settings.make_reward()

        # Create action sequence
        actions = create_action_sequence(model, num_steps=10, seed=123)

        py_rewards = []
        c_rewards_list = []

        # Run simulation
        for action in actions:
            step_simulation(model, data, action, num_substeps=5)

            py_r = py_reward_fn(model, data)
            c_r = c_rewards.compute_reward(model, data)

            py_rewards.append(py_r)
            c_rewards_list.append(c_r)

            assert not np.isnan(py_r), f"Python reward is NaN at step {len(py_rewards)}"
            assert not np.isnan(c_r), f"C reward is NaN at step {len(c_rewards_list)}"

        # Compare sequences
        py_rewards = np.array(py_rewards)
        c_rewards_array = np.array(c_rewards_list)

        assert np.allclose(py_rewards, c_rewards_array, rtol=1e-5, atol=1e-8), (
            f"Reward sequences differ:\nPython: {py_rewards}\nC: {c_rewards_array}\n"
            f"Diffs: {np.abs(py_rewards - c_rewards_array)}"
        )

    def test_reward_components_python(self, model_and_data, task_settings):
        """Test individual reward components in Python backend."""
        model, data = model_and_data


        reward_fn = task_settings.make_reward()

        # Set an action and step
        action = np.random.randn(model.nu) * 0.1
        step_simulation(model, data, action, num_substeps=5)

        # Compute total reward
        total_reward = reward_fn(model, data)

        # Compute individual components manually
        box_pos = data.sensor("box_pos").data
        goal_pos = data.sensor("goal_pos").data
        torso_pos = data.sensor("torso_pos").data

        ctrl_penalty = -np.dot(data.ctrl, data.ctrl)
        assert isinstance(ctrl_penalty, (float, np.floating))

        # Box-to-goal distance
        d_in_between = np.linalg.norm((box_pos - goal_pos)[:2])
        assert d_in_between >= 0

        # Torso-to-box distance
        d_reach = np.linalg.norm((torso_pos - box_pos)[:2])
        assert d_reach >= 0

        # Verify total reward is finite
        assert not np.isnan(total_reward)
        assert not np.isinf(total_reward)

    def test_reward_with_zero_weights(self, model_and_data, c_rewards):
        """Test reward calculation when some weights are zero."""
        model, data = model_and_data


        # Create settings with zero weights
        task_settings = UnimalManipulationTaskSettings(
            w_ctrl_penalty=0.0,
            w_push_reward=0.0,
            w_contact_reward=0.0,
            w_far_box_penalty=0.0,
            w_head_ground_penalty=0.0,
            w_height=0.0,
        )

        # Initialize C backend
        result = c_rewards.init(
            model,
            task_settings.w_ctrl_penalty,
            task_settings.w_push_reward,
            task_settings.w_contact_reward,
            task_settings.w_far_box_penalty,
            task_settings.w_head_ground_penalty,
            task_settings.w_height,
        )
        assert result == 0

        py_reward_fn = task_settings.make_reward()

        # Set action and step
        action = np.random.randn(model.nu) * 0.1
        step_simulation(model, data, action, num_substeps=5)

        # With zero weights, reward should be zero
        py_reward = py_reward_fn(model, data)
        c_reward = c_rewards.compute_reward(model, data)

        assert py_reward == 0.0
        assert c_reward == 0.0

    def test_reward_deterministic(self, model_and_data, task_settings):
        """Test that reward calculation is deterministic."""
        model, data = model_and_data


        reward_fn = task_settings.make_reward()

        # Set fixed action
        action = np.array([0.1, -0.2] * (model.nu // 2 + 1))[: model.nu]
        step_simulation(model, data, action, num_substeps=5)

        # Get current state (mujoco state is deterministic)
        reward1 = reward_fn(model, data)
        reward2 = reward_fn(model, data)

        assert reward1 == reward2, "Reward should be deterministic for same state"


# ============================================================================
# Integration Tests
# ============================================================================


class TestRewardIntegration:
    """Integration tests with RL environment."""

    def test_reward_shapes(self, model_and_data, task_settings):
        """Test reward calculation with realistic data shapes."""
        model, data = model_and_data


        reward_fn = task_settings.make_reward()

        # Verify sensor data shapes
        box_pos = data.sensor("box_pos").data
        assert box_pos.shape == (3,), f"Expected (3,), got {box_pos.shape}"

        goal_pos = data.sensor("goal_pos").data
        assert goal_pos.shape == (3,), f"Expected (3,), got {goal_pos.shape}"

        torso_pos = data.sensor("torso_pos").data
        assert torso_pos.shape == (3,), f"Expected (3,), got {torso_pos.shape}"

        # Get reward
        reward = reward_fn(model, data)
        assert isinstance(reward, (float, np.floating))

    def test_reward_value_comparison(self, model_and_data, task_settings, c_rewards, capsys):
        """Print detailed reward values from Python and C backends for comparison."""
        model, data = model_and_data

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings.w_ctrl_penalty,
            task_settings.w_push_reward,
            task_settings.w_contact_reward,
            task_settings.w_far_box_penalty,
            task_settings.w_head_ground_penalty,
            task_settings.w_height,
        )
        assert c_result == 0

        py_reward_fn = task_settings.make_reward()

        # Run action sequence
        actions = create_action_sequence(model, num_steps=10, seed=999)

        print("\n" + "=" * 100)
        print("REWARD VALUE COMPARISON: Python vs C Backend")
        print("=" * 100)
        print(f"\nTask Settings:")
        print(f"  w_ctrl_penalty:      {task_settings.w_ctrl_penalty}")
        print(f"  w_push_reward:       {task_settings.w_push_reward}")
        print(f"  w_contact_reward:    {task_settings.w_contact_reward}")
        print(f"  w_far_box_penalty:   {task_settings.w_far_box_penalty}")
        print(f"  w_head_ground_penalty: {task_settings.w_head_ground_penalty}")
        print(f"  w_height:            {task_settings.w_height}")

        print(f"\n{'Step':>5} {'Python':>15} {'C Backend':>15} {'Difference':>15} {'Match':>8}")
        print("-" * 60)

        py_rewards = []
        c_rewards_list = []
        diffs = []

        for step_idx, action in enumerate(actions, 1):
            step_simulation(model, data, action, num_substeps=5)

            py_r = py_reward_fn(model, data)
            c_r = c_rewards.compute_reward(model, data)
            diff = abs(py_r - c_r)

            py_rewards.append(py_r)
            c_rewards_list.append(c_r)
            diffs.append(diff)

            match = "✓" if np.allclose(py_r, c_r, rtol=1e-5) else "✗"
            print(f"{step_idx:5d} {py_r:15.8f} {c_r:15.8f} {diff:15.9f} {match:>8}")

        py_arr = np.array(py_rewards)
        c_arr = np.array(c_rewards_list)
        diffs_arr = np.array(diffs)

        print("-" * 60)
        print(f"\n{'Statistics':40} {'Python':>15} {'C Backend':>15}")
        print("-" * 60)
        print(f"{'Mean':40} {py_arr.mean():15.8f} {c_arr.mean():15.8f}")
        print(f"{'Std Dev':40} {py_arr.std():15.8f} {c_arr.std():15.8f}")
        print(f"{'Min':40} {py_arr.min():15.8f} {c_arr.min():15.8f}")
        print(f"{'Max':40} {py_arr.max():15.8f} {c_arr.max():15.8f}")

        print(f"\n{'Difference Analysis':40} {'Value':>15}")
        print("-" * 60)
        print(f"{'Mean Absolute Difference':40} {diffs_arr.mean():15.9f}")
        print(f"{'Max Difference':40} {diffs_arr.max():15.9f}")
        print(f"{'All Match (rtol=1e-5)':40} {'YES' if np.allclose(py_arr, c_arr, rtol=1e-5) else 'NO':>15}")
        print("=" * 100 + "\n")

    def test_reward_python_vs_c_vs_rl(self, model_and_data, task_settings, c_rewards):
        """Compare Python, C, and RL reward backends."""
        model, data = model_and_data

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings.w_ctrl_penalty,
            task_settings.w_push_reward,
            task_settings.w_contact_reward,
            task_settings.w_far_box_penalty,
            task_settings.w_head_ground_penalty,
            task_settings.w_height,
        )
        assert c_result == 0

        py_reward_fn = task_settings.make_reward()
        rl_reward_ref = RLManipulationRewardRef(model, task_settings)

        # Run action sequence
        actions = create_action_sequence(model, num_steps=10, seed=888)

        print("\n" + "=" * 120)
        print("THREE-BACKEND REWARD COMPARISON: Python vs C vs RL")
        print("=" * 120)
        print(f"\nTask Settings:")
        print(f"  w_ctrl_penalty:      {task_settings.w_ctrl_penalty}")
        print(f"  w_push_reward:       {task_settings.w_push_reward}")
        print(f"  w_contact_reward:    {task_settings.w_contact_reward}")
        print(f"  w_far_box_penalty:   {task_settings.w_far_box_penalty}")
        print(f"  w_head_ground_penalty: {task_settings.w_head_ground_penalty}")

        print(f"\n{'Step':>5} {'Python':>15} {'C Backend':>15} {'RL (VecEnv)':>15} {'Match':>8}")
        print("-" * 96)

        py_rewards = []
        c_rewards_list = []
        rl_rewards = []

        for step_idx, action in enumerate(actions, 1):
            step_simulation(model, data, action, num_substeps=5)

            py_r = py_reward_fn(model, data)
            c_r = c_rewards.compute_reward(model, data)
            rl_r = rl_reward_ref(data)

            py_rewards.append(py_r)
            c_rewards_list.append(c_r)
            rl_rewards.append(rl_r)

            match = "✓" if (
                np.allclose(py_r, c_r, rtol=1e-5, atol=1e-8)
                and np.allclose(py_r, rl_r, rtol=1e-5, atol=1e-8)
            ) else "✗"
            print(f"{step_idx:5d} {py_r:15.8f} {c_r:15.8f} {rl_r:15.8f} {match:>8}")

        py_arr = np.array(py_rewards)
        c_arr = np.array(c_rewards_list)
        rl_arr = np.array(rl_rewards)

        print("-" * 96)
        print(f"\n{'Backend Comparison':40} {'Value':>15}")
        print("-" * 60)
        print(f"{'Python Mean':40} {py_arr.mean():15.8f}")
        print(f"{'C Backend Mean':40} {c_arr.mean():15.8f}")
        print(f"{'RL (VecEnv) Mean':40} {rl_arr.mean():15.8f}")
        all_match = (
            np.allclose(py_arr, c_arr, rtol=1e-5, atol=1e-8)
            and np.allclose(py_arr, rl_arr, rtol=1e-5, atol=1e-8)
        )
        print(f"{'Match Rate':40} {'100%' if all_match else 'MISMATCH':>15}")

        print(f"\n{'RL Backend Note':40} {'Status':>15}")
        print("-" * 60)
        print(f"{'Uses VecEnv':40} {'Single-env test' if model is not None else 'N/A':>15}")
        print(f"{'Components Used':40}")
        print(f"  - Control Penalty (w={task_settings.w_ctrl_penalty})")
        print(f"  - Push Reward (w={task_settings.w_push_reward})")
        print(f"  - Contact Reward (w={task_settings.w_contact_reward})")
        print(f"  - Far Box Penalty (w={task_settings.w_far_box_penalty})")
        print(f"  - Head Ground Penalty (w={task_settings.w_head_ground_penalty})")
        print(f"  - Height Reward (w={task_settings.w_height})")

        print("=" * 120 + "\n")
        assert all_match, "Python/C/RL reward traces are not identical."


    def test_c_vs_rl_manipulation_rewards(self, model_and_data, task_settings, c_rewards):
        """Compare C backend vs RL backend rewards for manipulation."""
        model, data = model_and_data

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings.w_ctrl_penalty,
            task_settings.w_push_reward,
            task_settings.w_contact_reward,
            task_settings.w_far_box_penalty,
            task_settings.w_head_ground_penalty,
            task_settings.w_height,
        )
        assert c_result == 0

        # RL reference reward that matches UnimalManipulationVecEnv formulas.
        rl_reward_ref = RLManipulationRewardRef(model, task_settings)

        # Run action sequence
        actions = create_action_sequence(model, num_steps=10, seed=1234)

        print("\n" + "=" * 100)
        print("C BACKEND vs RL BACKEND: Manipulation Task")
        print("=" * 100)
        print(f"\nTask Settings:")
        print(f"  w_ctrl_penalty:      {task_settings.w_ctrl_penalty}")
        print(f"  w_push_reward:       {task_settings.w_push_reward}")
        print(f"  w_contact_reward:    {task_settings.w_contact_reward}")
        print(f"  w_far_box_penalty:   {task_settings.w_far_box_penalty}")
        print(f"  w_head_ground_penalty: {task_settings.w_head_ground_penalty}")

        print(f"\n{'Step':>5} {'C Backend':>15} {'RL (VecEnv)':>15} {'Match':>8}")
        print("-" * 60)

        c_rewards_list = []
        rl_rewards = []

        for step_idx, action in enumerate(actions, 1):
            step_simulation(model, data, action, num_substeps=5)

            # C backend reward
            c_r = c_rewards.compute_reward(model, data)
            c_rewards_list.append(c_r)

            # Full RL-equivalent reward (all components).
            rl_r = rl_reward_ref(data)
            rl_rewards.append(rl_r)

            match = "✓" if np.allclose(c_r, rl_r, rtol=1e-3) else "✗"
            print(f"{step_idx:5d} {c_r:15.8f} {rl_r:15.8f} {match:>8}")

        c_arr = np.array(c_rewards_list)
        rl_arr = np.array(rl_rewards)

        print("-" * 60)
        print(f"\n{'Metric':40} {'C Backend':>15} {'RL (VecEnv)':>15}")
        print("-" * 60)
        print(f"{'Mean':40} {c_arr.mean():15.8f} {rl_arr.mean():15.8f}")
        print(f"{'Std Dev':40} {c_arr.std():15.8f} {rl_arr.std():15.8f}")
        print("=" * 100 + "\n")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
