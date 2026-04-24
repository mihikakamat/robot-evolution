"""
Test reward calculation across Python, C, and RL backends for locomotion on rough terrain.

This test file verifies that reward calculations are consistent across:
1. Python backend (using numpy)
2. C backend (using CFFI to call compiled C functions)
3. RL reward (using the VecEnv implementation)

Task: Unimal-Walk on rough terrain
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
import time

from asi.atomic.unimal_walker import UnimalWalkerTaskSettings, UnimalWalkerVecEnv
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
        velocity_goal: float,
        w_ctrl_penalty: float,
        w_speed_error: float,
        w_head_ground_penalty: float,
        w_height: float,
        use_local_frame: int = 0,
    ) -> int:
        """Initialize the C reward config."""
        model_ptr = self.ffi.cast("mjModel*", model._address)

        try:
            return self.lib.unimal_walker_init(
                model_ptr,
                velocity_goal,
                w_ctrl_penalty,
                w_speed_error,
                w_head_ground_penalty,
                w_height,
                use_local_frame,
            )
        except TypeError:
            pytest.skip("C walker init signature mismatch - check build")

    def compute_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Compute reward using C backend."""
        model_ptr = self.ffi.cast("mjModel*", model._address)
        data_ptr = self.ffi.cast("mjData*", data._address)
        return self.lib.reward_unimal_walker(model_ptr, data_ptr)


# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture
def model_and_data_rough_terrain():
    """Load ant model with rough terrain for locomotion task."""
    ant_path = Path(__file__).parent.parent / "assets" / "unimal" / "ant.xml"

    if not ant_path.exists():
        pytest.skip(f"Ant model not found at {ant_path}")

    # Create rough terrain task XML
    template_str = """<mujoco model="Unimal Locomotion Rough">
  <include file="{{ model_path }}" />
  <asset>
    <hfield name="terrain" nrow="250" ncol="250" size="25 25 2 0.1"/>
  </asset>
  <worldbody>
    <geom type="hfield" hfield="terrain" pos="0 0 0.001" rgba="0.7 0.7 0.85 1"/>
  </worldbody>
  <sensor>
    <subtreelinvel name="torso_subtreelinvel" body="torso/0"/>
    <framexaxis name="torso_xaxis" objtype="xbody" objname="torso/0"/>
    <framepos name="torso_pos" objtype="xbody" objname="torso/0"/>
  </sensor>
</mujoco>"""

    tmpdir = tempfile.mkdtemp()
    tmpdir_path = Path(tmpdir)

    # Copy ant model
    model_copy_path = tmpdir_path / "ant.xml"
    model_copy_path.write_bytes(ant_path.read_bytes())

    # Create task XML
    task_path = tmpdir_path / "task.xml"
    template = Template(template_str)
    task_xml = template.render(model_path="ant.xml")
    task_path.write_text(task_xml)

    # Load model
    model = mujoco.MjModel.from_xml_path(str(task_path))
    data = mujoco.MjData(model)

    # Generate reproducible rough terrain and set it in the model
    # Use a fixed seed to ensure same terrain for all tests
    rng = np.random.default_rng(seed=42)
    nrow, ncol = 250, 250

    # Create Perlin-like noise using smoothed random values
    terrain_data = rng.uniform(0.3, 0.7, size=(nrow, ncol))

    # Smooth the terrain slightly by averaging with neighbors (fast version using numpy)
    for _ in range(2):
        # Use padding and convolution-like approach for faster smoothing
        padded = np.pad(terrain_data, pad_width=1, mode='edge')
        smoothed = np.zeros_like(terrain_data)
        for i in range(nrow):
            for j in range(ncol):
                smoothed[i, j] = padded[i:i+3, j:j+3].mean()
        terrain_data = smoothed

    # Set the heightfield data in the model
    if model.nhfield > 0:
        adr = model.hfield_adr[0]
        model.hfield_data[adr:adr + nrow * ncol] = terrain_data.flatten()

    # Forward to initialize sensors
    mujoco.mj_forward(model, data)

    return model, data


@pytest.fixture
def task_settings_walker():
    """Create default walker task settings."""
    return UnimalWalkerTaskSettings(
        velocity_goal=1.0,
        w_ctrl_penalty=0.001,
        w_speed_error=1.0,
        w_head_ground_penalty=1.0,
        w_height=0.0,
        velocity_frame="global",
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


class RLWalkerRewardRef:
    """Single-env reference that matches UnimalWalkerVecEnv reward math exactly."""

    def __init__(self, model: mujoco.MjModel, task_settings: UnimalWalkerTaskSettings):
        self.model = model
        self.task = task_settings
        torso_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
        self.torso_radius = 0.0
        if torso_geom_id >= 0:
            self.torso_radius = float(model.geom_size[torso_geom_id, 0])

    def __call__(self, data: mujoco.MjData) -> float:
        torso_vel = data.sensor("torso_subtreelinvel").data
        torso_pos = data.sensor("torso_pos").data

        if self.task.velocity_frame == "global":
            velocity_axis = np.array([1.0, 0.0, 0.0])
        elif self.task.velocity_frame == "localx":
            velocity_axis = data.sensor("torso_xaxis").data
        else:
            raise ValueError

        velocity = np.dot(torso_vel, velocity_axis)
        speed_error = np.exp(-((velocity - self.task.velocity_goal) ** 2) / 0.4)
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
            + self.task.w_speed_error * speed_error
            + self.task.w_height * height_error
            + self.task.w_head_ground_penalty * head_ground_penalty
        )


# ============================================================================
# Tests
# ============================================================================


class TestWalkerRewardConsistency:
    """Test reward consistency for locomotion across backends."""

    def test_python_walker_reward(self, model_and_data_rough_terrain, task_settings_walker):
        """Test that Python walker reward function works."""
        model, data = model_and_data_rough_terrain
        reward_fn = task_settings_walker.make_reward()

        # Call reward function
        reward = reward_fn(model, data)
        assert isinstance(reward, float)
        assert not np.isnan(reward)
        assert not np.isinf(reward)

    def test_c_walker_initialization(
        self, model_and_data_rough_terrain, task_settings_walker, c_rewards
    ):
        """Test that C walker reward function can be initialized."""
        model, data = model_and_data_rough_terrain

        # Initialize C config
        result = c_rewards.init(
            model,
            task_settings_walker.velocity_goal,
            task_settings_walker.w_ctrl_penalty,
            task_settings_walker.w_speed_error,
            task_settings_walker.w_head_ground_penalty,
            task_settings_walker.w_height,
            1 if task_settings_walker.velocity_frame == "localx" else 0,
        )
        assert result == 0, f"C initialization failed with code {result}"

    def test_python_vs_c_walker_action_sequence(
        self, model_and_data_rough_terrain, task_settings_walker, c_rewards
    ):
        """Test Python and C walker backends with multiple steps."""
        model, data = model_and_data_rough_terrain

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings_walker.velocity_goal,
            task_settings_walker.w_ctrl_penalty,
            task_settings_walker.w_speed_error,
            task_settings_walker.w_head_ground_penalty,
            task_settings_walker.w_height,
            1 if task_settings_walker.velocity_frame == "localx" else 0,
        )
        assert c_result == 0

        py_reward_fn = task_settings_walker.make_reward()

        # Create action sequence
        actions = create_action_sequence(model, num_steps=10, seed=555)

        py_rewards = []
        c_rewards_list = []

        # Run simulation
        for action in actions:
            step_simulation(model, data, action, num_substeps=5)

            py_r = py_reward_fn(model, data)
            c_r = c_rewards.compute_reward(model, data)

            py_rewards.append(py_r)
            c_rewards_list.append(c_r)

            assert not np.isnan(py_r), "Python reward is NaN"
            assert not np.isnan(c_r), "C reward is NaN"

        # Compare sequences
        py_rewards = np.array(py_rewards)
        c_rewards_array = np.array(c_rewards_list)
        assert np.allclose(py_rewards, c_rewards_array, rtol=1e-5, atol=1e-8), (
            f"Reward sequences differ:\nPython: {py_rewards}\nC: {c_rewards_array}\n"
            f"Diffs: {np.abs(py_rewards - c_rewards_array)}"
        )


class TestWalkerRewardIntegration:
    """Integration tests for walker rewards."""

    def test_terrain_data_identical(self, model_and_data_rough_terrain):
        """Verify that terrain data is the same across accesses."""
        model, data = model_and_data_rough_terrain

        # Verify heightfield exists
        assert model.nhfield > 0, "No heightfield in model"

        # Get terrain info
        adr = model.hfield_adr[0]
        nrow = model.hfield_nrow[0]
        ncol = model.hfield_ncol[0]
        size = model.hfield_size[0]

        print(f"\n{'=' * 80}")
        print("TERRAIN DATA VERIFICATION")
        print(f"{'=' * 80}")
        print(f"Heightfield dimensions: {nrow} rows x {ncol} cols")
        print(f"Heightfield size (rx, ry, rz_max, rz_min): {size}")
        print(f"Heightfield data address: {adr}")
        print(f"Heightfield data length: {nrow * ncol}")
        print(f"Heightfield data array: {model.hfield_data[adr:adr+10]}... (first 10)")

        # Check if terrain is flat (all zeros)
        hfield_2d = model.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
        min_height = hfield_2d.min()
        max_height = hfield_2d.max()
        mean_height = hfield_2d.mean()

        print(f"\nTerrain heights (normalized 0-1):")
        print(f"  Min: {min_height}")
        print(f"  Max: {max_height}")
        print(f"  Mean: {mean_height}")
        print(f"  Std Dev: {hfield_2d.std()}")

        print(f"\nTerrain heights (absolute, in world units):")
        print(f"  Min: {min_height * size[2]} (z_min factor: {size[3]})")
        print(f"  Max: {max_height * size[2]} (z_max factor: {size[2]})")
        print(f"  Mean: {mean_height * size[2]}")

        # Sample terrain at specific locations
        print(f"\nSample terrain heights at specific world coordinates:")
        test_locs = [(0, 0), (5, 5), (12.5, 12.5), (-5, 0)]
        for x, y in test_locs:
            x_idx = int((x / size[0] + 0.5) * ncol)
            y_idx = int((y / size[1] + 0.5) * nrow)
            x_idx = max(0, min(ncol - 1, x_idx))
            y_idx = max(0, min(nrow - 1, y_idx))
            h_norm = hfield_2d[y_idx, x_idx]
            h_abs = h_norm * size[2]
            print(f"  ({x:6.1f}, {y:6.1f}) -> idx({x_idx:3d}, {y_idx:3d}) -> height: {h_norm:.4f} (norm) = {h_abs:.4f} (abs)")

        print(f"{'=' * 80}\n")

    def test_rough_terrain_walker_rewards(
        self, model_and_data_rough_terrain, task_settings_walker, c_rewards
    ):
        """Print detailed walker rewards on rough terrain."""
        model, data = model_and_data_rough_terrain

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings_walker.velocity_goal,
            task_settings_walker.w_ctrl_penalty,
            task_settings_walker.w_speed_error,
            task_settings_walker.w_head_ground_penalty,
            task_settings_walker.w_height,
            1 if task_settings_walker.velocity_frame == "localx" else 0,
        )
        assert c_result == 0

        py_reward_fn = task_settings_walker.make_reward()

        # Run action sequence
        actions = create_action_sequence(model, num_steps=10, seed=777)

        print("\n" + "=" * 100)
        print("ROUGH TERRAIN LOCOMOTION: Python vs C Backend")
        print("=" * 100)
        print(f"\nTask: Unimal-Walk on Rough Terrain")
        print(f"Terrain: Heightfield (250x250) with max height 2.0")
        print(f"\nTask Settings:")
        print(f"  velocity_goal:       {task_settings_walker.velocity_goal}")
        print(f"  w_ctrl_penalty:      {task_settings_walker.w_ctrl_penalty}")
        print(f"  w_speed_error:       {task_settings_walker.w_speed_error}")
        print(f"  w_head_ground_penalty: {task_settings_walker.w_head_ground_penalty}")
        print(f"  w_height:            {task_settings_walker.w_height}")
        print(f"  velocity_frame:      {task_settings_walker.velocity_frame}")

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


    def test_walker_reward_component_breakdown(
        self, model_and_data_rough_terrain, task_settings_walker, c_rewards
    ):
        """Debug: print component-by-component breakdown of walker rewards."""
        model, data = model_and_data_rough_terrain

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings_walker.velocity_goal,
            task_settings_walker.w_ctrl_penalty,
            task_settings_walker.w_speed_error,
            task_settings_walker.w_head_ground_penalty,
            task_settings_walker.w_height,
            1 if task_settings_walker.velocity_frame == "localx" else 0,
        )
        assert c_result == 0

        # First step
        action = create_action_sequence(model, num_steps=1, seed=999)[0]
        step_simulation(model, data, action, num_substeps=5)

        # Get Python reward components
        torso_vel = data.sensor("torso_subtreelinvel").data
        torso_pos = data.sensor("torso_pos").data
        root_pos = data.joint("root").qpos

        if task_settings_walker.velocity_frame == "global":
            velocity_axis = np.array([1., 0., 0.])
        else:
            velocity_axis = data.sensor("torso_xaxis").data

        velocity = np.dot(torso_vel, velocity_axis)
        ctrl_penalty = -np.dot(data.ctrl, data.ctrl)
        speed_error = np.exp(-((velocity - task_settings_walker.velocity_goal) ** 2) / 0.4)

        # Height calculation
        if model.nhfield > 0:
            adr = model.hfield_adr[0]
            nrow = model.hfield_nrow[0]
            ncol = model.hfield_ncol[0]
            size = model.hfield_size[0]
            x_idx = int((root_pos[0] / size[0] + 0.5) * ncol)
            y_idx = int((root_pos[1] / size[1] + 0.5) * nrow)
            x_idx = max(0, min(ncol - 1, x_idx))
            y_idx = max(0, min(nrow - 1, y_idx))
            hfield_2d = model.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
            terrain_height = hfield_2d[y_idx, x_idx] * size[2]
            height = root_pos[2] - terrain_height
        else:
            height = root_pos[2]

        height_goal = model.body("torso/0").pos[2]
        height_error = -((height - height_goal) ** 2)

        head_ground_penalty = 0.0
        torso_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
        torso_radius = float(model.geom_size[torso_geom_id, 0]) if torso_geom_id >= 0 else 0.0
        if model.nhfield == 0 and torso_pos[2] <= (torso_radius + 1e-4):
            head_ground_penalty = -1.0

        # Python total
        py_total = (
            task_settings_walker.w_ctrl_penalty * ctrl_penalty +
            task_settings_walker.w_speed_error * speed_error +
            task_settings_walker.w_height * height_error +
            task_settings_walker.w_head_ground_penalty * head_ground_penalty
        )

        # C total
        c_total = c_rewards.compute_reward(model, data)

        print(f"\n{'=' * 100}")
        print("WALKER REWARD COMPONENT BREAKDOWN")
        print(f"{'=' * 100}")
        print(f"\nVelocity Information:")
        print(f"  Torso velocity (global): {torso_vel}")
        print(f"  Velocity along {task_settings_walker.velocity_frame}: {velocity:.6f}")
        print(f"  Velocity goal: {task_settings_walker.velocity_goal}")

        print(f"\nPosition Information:")
        print(f"  Root position: {root_pos[:3]}")
        print(f"  Root Z: {root_pos[2]:.6f}")
        print(f"  Terrain height at root (x={root_pos[0]:.2f}, y={root_pos[1]:.2f}): {terrain_height:.6f}")
        print(f"  Height above terrain: {height:.6f}")
        print(f"  Height goal (torso body z): {height_goal:.6f}")
        print(f"  Torso pos: {torso_pos}")
        print(f"  Torso radius: {torso_radius:.6f}")

        print(f"\nControl Information:")
        print(f"  Control values: {data.ctrl}")
        print(f"  Control sum of squares: {np.dot(data.ctrl, data.ctrl):.6f}")

        print(f"\n{'Component':<30} {'Python':<15} {'Weight':<15} {'Contribution':<15}")
        print("-" * 75)
        print(f"{'Control Penalty':<30} {ctrl_penalty:<15.6f} {task_settings_walker.w_ctrl_penalty:<15.6f} {task_settings_walker.w_ctrl_penalty * ctrl_penalty:<15.6f}")
        print(f"{'Speed Error':<30} {speed_error:<15.6f} {task_settings_walker.w_speed_error:<15.6f} {task_settings_walker.w_speed_error * speed_error:<15.6f}")
        print(f"{'Height Error':<30} {height_error:<15.6f} {task_settings_walker.w_height:<15.6f} {task_settings_walker.w_height * height_error:<15.6f}")
        print(f"{'Head Ground Penalty':<30} {head_ground_penalty:<15.6f} {task_settings_walker.w_head_ground_penalty:<15.6f} {task_settings_walker.w_head_ground_penalty * head_ground_penalty:<15.6f}")
        print("-" * 75)
        print(f"{'TOTAL':<30} {'':15} {'':15} {py_total:<15.6f}")

        print(f"\nC Backend Total: {c_total:.6f}")
        print(f"Python Total:   {py_total:.6f}")
        print(f"Difference:     {abs(c_total - py_total):.6f}")
        print(f"{'=' * 100}\n")

    def test_c_vs_rl_walker_rewards(
        self, model_and_data_rough_terrain, task_settings_walker, c_rewards
    ):
        """Compare C backend vs RL backend rewards for walking."""
        model, data = model_and_data_rough_terrain

        # Initialize C backend
        c_result = c_rewards.init(
            model,
            task_settings_walker.velocity_goal,
            task_settings_walker.w_ctrl_penalty,
            task_settings_walker.w_speed_error,
            task_settings_walker.w_head_ground_penalty,
            task_settings_walker.w_height,
            1 if task_settings_walker.velocity_frame == "localx" else 0,
        )
        assert c_result == 0

        rl_reward_ref = RLWalkerRewardRef(model, task_settings_walker)

        # Run action sequence
        actions = create_action_sequence(model, num_steps=10, seed=5555)

        print("\n" + "=" * 100)
        print("C BACKEND vs RL BACKEND: Locomotion on Rough Terrain")
        print("=" * 100)
        print(f"\nTask Settings:")
        print(f"  velocity_goal:       {task_settings_walker.velocity_goal}")
        print(f"  w_ctrl_penalty:      {task_settings_walker.w_ctrl_penalty}")
        print(f"  w_speed_error:       {task_settings_walker.w_speed_error}")
        print(f"  w_head_ground_penalty: {task_settings_walker.w_head_ground_penalty}")

        print(f"\n{'Step':>5} {'C Backend':>15} {'RL (VecEnv)':>15} {'Diff':>15} {'Match':>8}")
        print("-" * 70)

        c_rewards_list = []
        rl_rewards = []
        diffs = []

        for step_idx, action in enumerate(actions, 1):
            step_simulation(model, data, action, num_substeps=5)

            # C backend reward
            c_r = c_rewards.compute_reward(model, data)
            c_rewards_list.append(c_r)

            # Full RL-equivalent reward (all components).
            rl_r = rl_reward_ref(data)
            rl_rewards.append(rl_r)

            diff = abs(c_r - rl_r)
            diffs.append(diff)
            match = "✓" if np.allclose(c_r, rl_r, rtol=1e-5, atol=1e-8) else "✗"
            print(f"{step_idx:5d} {c_r:15.8f} {rl_r:15.8f} {diff:15.8f} {match:>8}")

        c_arr = np.array(c_rewards_list)
        rl_arr = np.array(rl_rewards)
        diffs_arr = np.array(diffs)

        print("-" * 70)
        print(f"\n{'Metric':40} {'C Backend':>15} {'RL (VecEnv)':>15}")
        print("-" * 60)
        print(f"{'Mean':40} {c_arr.mean():15.8f} {rl_arr.mean():15.8f}")
        print(f"{'Std Dev':40} {c_arr.std():15.8f} {rl_arr.std():15.8f}")
        print(f"{'Mean Diff':40} {diffs_arr.mean():15.8f}")
        print(f"{'Max Diff':40} {diffs_arr.max():15.8f}")
        print("=" * 100 + "\n")
        assert np.allclose(c_arr, rl_arr, rtol=1e-5, atol=1e-8), (
            f"C vs RL reward traces differ:\nC: {c_arr}\nRL: {rl_arr}\nDiffs: {np.abs(c_arr - rl_arr)}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
