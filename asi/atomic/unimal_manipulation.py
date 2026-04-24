import attrs
import numpy as np
import mujoco
from typing import Literal
from einops import rearrange, repeat
import torch
import warp as wp
import mujoco_warp as mjw

from asi.atomic.task import TaskSettings
from asi.algos.rl.unimal_vec_env import UnimalVecEnv

def _is_unimal_geom_name(name: str | None) -> bool:
    return bool(name) and (name.startswith("torso/") or name.startswith("limb/"))


def _avg_limb_length(model: mujoco.MjModel) -> float:
    lengths = []
    for i in range(model.ngeom):
        name = model.geom(i).name
        if not name or not name.startswith("limb/"):
            continue
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            continue
        half_len = float(model.geom_size[i, 1])
        if half_len > 0:
            lengths.append(2.0 * half_len)
    if not lengths:
        return 0.35
    return float(np.mean(lengths))


@attrs.define(frozen=True)
class UnimalManipulationTaskSettings(TaskSettings):

    info_str: str = "Unimal-Manipulation"
    velocity_goal: float = 1.0
    w_ctrl_penalty: float = 0.001 # TODO: rename w_0 and w_3 for clarity
    w_push_reward: float = 2.0
    w_contact_reward: float = 1.0
    w_far_box_penalty: float = 0.2
    w_head_ground_penalty: float = 0.2
    w_height: float = 0
    w_ctrl_penalty_score: float | None = 0.0
    w_push_reward_score: float | None = None
    w_contact_reward_score: float | None = None
    w_far_box_penalty_score: float | None = None
    w_head_ground_penalty_score: float | None = None
    w_height_score: float | None = None
    velocity_frame: Literal["global", "localx"] = "global"

    def for_morphology_scoring(self):
        return attrs.evolve(
            self,
            w_ctrl_penalty=self.w_ctrl_penalty if self.w_ctrl_penalty_score is None else self.w_ctrl_penalty_score,
            w_push_reward=self.w_push_reward if self.w_push_reward_score is None else self.w_push_reward_score,
            w_contact_reward=self.w_contact_reward if self.w_contact_reward_score is None else self.w_contact_reward_score,
            w_far_box_penalty=self.w_far_box_penalty if self.w_far_box_penalty_score is None else self.w_far_box_penalty_score,
            w_head_ground_penalty=self.w_head_ground_penalty if self.w_head_ground_penalty_score is None else self.w_head_ground_penalty_score,
            w_height=self.w_height if self.w_height_score is None else self.w_height_score,
        )

    def make_reward(self):
        prev_distance = None
        last_time = None
        torso_geom_id = None
        far_box_threshold = None
        torso_radius = None
        contact_proxy_distance = None

        def reward(model: mujoco.MjModel, data: mujoco.MjData) -> float:
            nonlocal prev_distance, last_time, torso_geom_id, far_box_threshold, torso_radius, contact_proxy_distance
            if last_time is None or data.time <= last_time:
                prev_distance = None
            last_time = data.time
            if far_box_threshold is None:
                far_box_threshold = 1.5 * _avg_limb_length(model)
            if torso_geom_id is None:
                torso_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
            if torso_radius is None:
                torso_radius = 0.0
                if torso_geom_id >= 0:
                    torso_radius = float(model.geom_size[torso_geom_id, 0])
            if contact_proxy_distance is None:
                contact_proxy_distance = torso_radius + 0.25

            height_goal = model.body("torso/0").pos[2]

            # Compute height above terrain
            root_pos = data.joint("root").qpos
            if model.nhfield > 0:
                # Get terrain height at root position
                adr = model.hfield_adr[0]
                nrow = model.hfield_nrow[0]
                ncol = model.hfield_ncol[0]
                size = model.hfield_size[0]  # [rx, ry, rz_max, rz_min]

                # Convert world coordinates to heightfield indices
                x_idx = int((root_pos[0] / size[0] + 0.5) * ncol)
                y_idx = int((root_pos[1] / size[1] + 0.5) * nrow)
                x_idx = max(0, min(ncol - 1, x_idx))
                y_idx = max(0, min(nrow - 1, y_idx))

                hfield_2d = model.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
                terrain_height = hfield_2d[y_idx, x_idx] * size[2]
                height = root_pos[2] - terrain_height
            else:
                # No heightfield, use absolute z position
                height = root_pos[2]

            # Get box and goal positions
            box_pos = data.sensor("box_pos").data
            goal_pos = data.sensor("goal_pos").data
            torso_pos = data.sensor("torso_pos").data
            d_in_between = np.linalg.norm((box_pos - goal_pos)[:2])  # only x, y components
            d_reach = np.linalg.norm((torso_pos - box_pos)[:2])  # only x, y components

            # Dense ratio-based shaping: positive if distance decreases, negative if it increases.
            if prev_distance is None:
                prev_distance = d_in_between
            eps = 1e-6
            exp_k = 0.1
            d_cap = 5.0
            ratio_term = np.log((prev_distance + eps) / (d_in_between + eps))
            distance_weight = np.exp(exp_k * min(prev_distance, d_cap))
            push_reward = distance_weight * ratio_term
            prev_distance = d_in_between

            contact_reward = 1.0 if d_reach <= contact_proxy_distance else 0.0
            far_box_penalty = -max(0.0, d_reach - far_box_threshold)

            #relevant residuals
            ctrl_penalty = -np.dot(data.ctrl, data.ctrl)
            height_error = -((height - height_goal)**2)
            head_ground_penalty = 0.0
            if model.nhfield == 0:
                torso_pos = data.sensor("torso_pos").data
                if torso_pos[2] <= (torso_radius + 1e-4):
                    head_ground_penalty = -1.0
            return float(
                self.w_height * height_error
                + self.w_ctrl_penalty * ctrl_penalty
                + self.w_push_reward * push_reward
                + self.w_contact_reward * contact_reward
                + self.w_far_box_penalty * far_box_penalty
                + self.w_head_ground_penalty * head_ground_penalty
            )
        
        return reward
    
    def make_warp_reward(self):
        import warp as wp
        import mujoco_warp as mjw

        def read_warp_sensor(sensor_name: str, data: mjw._src.types.Data, mjm: mujoco.MjModel) -> np.ndarray:
            sensor = mjm.sensor(sensor_name)
            sensor_adr = int(sensor.adr[0])
            sensor_dim = int(sensor.dim[0])

            return data.sensordata[:, sensor_adr : sensor_adr + sensor_dim].numpy()
        
        def reward(mjm: mujoco.MjModel, data: mjw._src.types.Data) -> np.ndarray: 
            """
            Returns a np.ndarray of shape (data.nworld,)
            """
            torso_vel = read_warp_sensor("torso_subtreelinvel", data, mjm)

            if self.velocity_frame == "global":
                velocity_axis = np.array([1., 0., 0.])    
            elif self.velocity_frame == "localx":
                velocity_axis = read_warp_sensor("torso_xaxis", data, mjm)
            else:
                raise ValueError
            
            velocity = (torso_vel * velocity_axis).sum(axis=1)

            ctrl_penalty = -(data.ctrl.numpy() ** 2).sum(axis=1)
            speed_error = np.exp(-((velocity - self.velocity_goal) ** 2) / (0.4))
            return self.w_ctrl_penalty * ctrl_penalty + self.w_speed_error * speed_error
        
        return reward
    
    @property
    def vec_env_cls(self):
        return UnimalManipulationVecEnv


def read_warp_sensor(sensor_name: str, data: mjw._src.types.Data, mjm: mujoco.MjModel) -> wp.array:
    sensor = mjm.sensor(sensor_name)
    sensor_adr = int(sensor.adr[0])
    sensor_dim = int(sensor.dim[0])
    return data.sensordata[:, sensor_adr : sensor_adr + sensor_dim]

def read_warp_joint_qpos(joint_name: str, data: mjw._src.types.Data, mjm: mujoco.MjModel) -> wp.array:
    joint = mjm.joint(joint_name)
    joint_adr = int(joint.qposadr[0])
    # FREE joint has 7 dims (3 pos + 4 quat), others typically have 1
    joint_dim = 7 if joint.type[0] == mujoco.mjtJoint.mjJNT_FREE else 1
    return data.qpos[:, joint_adr : joint_adr + joint_dim]


class UnimalManipulationVecEnv(UnimalVecEnv):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prev_box_goal_distance = None
        self._goal_body_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "goal"))
        self._goal_mocap_id = -1
        if self._goal_body_id >= 0:
            self._goal_mocap_id = int(self.mjm.body_mocapid[self._goal_body_id])
        self._goal_rng = np.random.default_rng(self.runner_cfg.seed)
        self._goal_min_box_distance = 3.0
        self._goal_xy_limit = 12.5
        self._box_spawn_xy = np.array([1.0, 0.0], dtype=np.float64)
        self._box_geom_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "box"))
        self._unimal_geom_ids = set()
        for gid in range(self.mjm.ngeom):
            if _is_unimal_geom_name(self.mjm.geom(gid).name):
                self._unimal_geom_ids.add(gid)
        self._torso_geom_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
        self._floor_geom_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        self._torso_radius = 0.0
        if self._torso_geom_id >= 0:
            self._torso_radius = float(self.mjm.geom_size[self._torso_geom_id, 0])
        self._contact_proxy_distance = self._torso_radius + 0.25
        self._far_box_threshold = 1.5 * _avg_limb_length(self.mjm)
        self.randomize_goals(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def get_reward(self):
        rew = self.get_ctrl_reward() + self.get_push_reward() + self.get_contact_reward() + self.get_far_box_penalty() + self.get_height_reward() + self.get_head_ground_penalty()
        self.check_nan(rew)
        return rew

    def read_ctrl(self) -> torch.Tensor:
        if self.use_warp:
            return wp.to_torch(self.d.ctrl)
        else:
            return torch.from_numpy(self.mjd.ctrl.astype(np.float32)).to(self.device).unsqueeze(0)

    def read_joint_qpos(self, joint_name: str) -> torch.Tensor:
        """Read joint qpos, compatible with both warp and non-warp backends."""
        if self.use_warp:
            return wp.to_torch(read_warp_joint_qpos(joint_name, self.d, self.mjm))
        else:
            joint = self.mjm.joint(joint_name)
            joint_adr = int(joint.qposadr[0])
            joint_dim = 7 if joint.type[0] == mujoco.mjtJoint.mjJNT_FREE else 1  # FREE joint has 7 dims (3 pos + 4 quat)
            return torch.from_numpy(self.mjd.qpos[joint_adr:joint_adr + joint_dim].astype(np.float32)).to(self.device).unsqueeze(0)

    def get_extras(self):
        return self.get_push_reward() + self.get_ctrl_reward()

    def calculate_initial_distance(self):
        """Calculate and store the previous box-to-goal distance per env (horizontal only)."""
        box_pos = self.read_sensor("box_pos")  # shape: (num_envs, 3)
        goal_pos = self.read_sensor("goal_pos")  # shape: (num_envs, 3)
        self.prev_box_goal_distance = torch.norm((box_pos - goal_pos)[:, :2], dim=1)  # Only x, y; shape: (num_envs,)
        return self.prev_box_goal_distance

    def _terrain_height_at_xy(self, x: float, y: float) -> float:
        if self.mjm.nhfield <= 0:
            return 0.0
        adr = int(self.mjm.hfield_adr[0])
        nrow = int(self.mjm.hfield_nrow[0])
        ncol = int(self.mjm.hfield_ncol[0])
        size = self.mjm.hfield_size[0]
        x_idx = int((x / size[0] + 0.5) * ncol)
        y_idx = int((y / size[1] + 0.5) * nrow)
        x_idx = max(0, min(ncol - 1, x_idx))
        y_idx = max(0, min(nrow - 1, y_idx))
        hfield_2d = self.mjm.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
        return float(hfield_2d[y_idx, x_idx] * size[2])

    def _sample_goal_pos(self) -> np.ndarray:
        while True:
            x = float(self._goal_rng.uniform(-self._goal_xy_limit, self._goal_xy_limit))
            y = float(self._goal_rng.uniform(-self._goal_xy_limit, self._goal_xy_limit))
            if np.linalg.norm(np.array([x, y]) - self._box_spawn_xy) >= self._goal_min_box_distance:
                break
        z = self._terrain_height_at_xy(x, y) + 0.001
        return np.array([x, y, z], dtype=np.float32)

    def randomize_goals(self, mask: torch.Tensor) -> None:
        if self._goal_mocap_id < 0:
            return
        if mask is None:
            return
        mask_cpu = mask.detach().cpu().numpy().astype(bool)
        if not np.any(mask_cpu):
            return

        idxs = np.where(mask_cpu)[0]
        positions = np.stack([self._sample_goal_pos() for _ in idxs], axis=0)

        if self.use_warp:
            mocap_pos = wp.to_torch(self.d.mocap_pos)
            positions_t = torch.from_numpy(positions).to(mocap_pos.device, dtype=mocap_pos.dtype)
            idxs_t = torch.as_tensor(idxs, device=mocap_pos.device, dtype=torch.long)
            mocap_pos[idxs_t, self._goal_mocap_id, :] = positions_t
        else:
            # Non-warp backend only supports num_envs == 1.
            if bool(mask_cpu[0]):
                self.mjd.mocap_pos[self._goal_mocap_id, :] = positions[0]
                mujoco.mj_forward(self.mjm, self.mjd)

    def get_push_reward(self):
        """Compute dense ratio-based push reward (horizontal only)."""
        if self.prev_box_goal_distance is None:
            self.calculate_initial_distance()

        box_pos = self.read_sensor("box_pos")  # shape: (num_envs, 3)
        goal_pos = self.read_sensor("goal_pos")  # shape: (num_envs, 3)
        d_in_between = torch.norm((box_pos - goal_pos)[:, :2], dim=1)  # only x, y components; shape: (num_envs,)

        eps = 1e-6
        exp_k = 0.1
        d_cap = 5.0
        ratio_term = torch.log((self.prev_box_goal_distance + eps) / (d_in_between + eps))
        distance_weight = torch.exp(exp_k * torch.clamp(self.prev_box_goal_distance, max=d_cap))
        push_reward = distance_weight * ratio_term
        self.prev_box_goal_distance = d_in_between
        return self.task_cfg.w_push_reward * push_reward

    def get_contact_reward(self):
        if self.use_warp:
            # Warp backend contact arrays are not currently surfaced per env; use a binary proximity proxy.
            box_pos = self.read_sensor("box_pos")
            torso_pos = self.read_sensor("torso_pos")
            d = torch.norm((torso_pos - box_pos)[:, :2], dim=1)
            contact = d <= self._contact_proxy_distance
            reward = torch.where(contact, torch.ones_like(d), torch.zeros_like(d))
            return self.task_cfg.w_contact_reward * reward

        box_pos = self.read_sensor("box_pos")
        torso_pos = self.read_sensor("torso_pos")
        d = torch.norm((torso_pos - box_pos)[:, :2], dim=1)
        contact = d <= self._contact_proxy_distance
        reward = torch.where(contact, torch.ones_like(d), torch.zeros_like(d))
        return self.task_cfg.w_contact_reward * reward

    def get_far_box_penalty(self):
        box_pos = self.read_sensor("box_pos")
        torso_pos = self.read_sensor("torso_pos")
        d = torch.norm((torso_pos - box_pos)[:, :2], dim=1)
        penalty = -torch.clamp(d - self._far_box_threshold, min=0.0)
        return self.task_cfg.w_far_box_penalty * penalty

    def reset(self, dones: torch.Tensor) -> None:
        super().reset(dones)
        self.randomize_goals(dones)
        if torch.any(dones):
            # Goal changed for some envs; recompute distance baseline lazily on next reward call.
            self.prev_box_goal_distance = None
            return
        if self.prev_box_goal_distance is None:
            return

    def get_ctrl_reward(self):
        ctrl_penalty = -(self.read_ctrl() ** 2).sum(dim=1)
        return self.task_cfg.w_ctrl_penalty * ctrl_penalty

    def head_ground_contact_mask(self) -> torch.Tensor:
        if self.mjm.nhfield > 0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        if self.use_warp:
            torso_pos = self.read_sensor("torso_pos")
            return torso_pos[:, 2] <= (self._torso_radius + 1e-4)

        torso_pos = self.read_sensor("torso_pos")
        return torso_pos[:, 2] <= (self._torso_radius + 1e-4)

    def get_head_ground_penalty(self):
        contact_mask = self.head_ground_contact_mask()
        penalty = torch.where(contact_mask, -torch.ones_like(contact_mask, dtype=torch.float32), torch.zeros_like(contact_mask, dtype=torch.float32))
        return self.task_cfg.w_head_ground_penalty * penalty
    
    def get_height_reward(self):
        height_goal = self.mjm.body("torso/0").pos[2]

        # Compute height above terrain
        root_pos = self.read_joint_qpos("root")  # Returns torch tensor with shape (num_envs, 7)

        if self.mjm.nhfield > 0:
            # Get terrain height at root position
            adr = self.mjm.hfield_adr[0]
            nrow = self.mjm.hfield_nrow[0]
            ncol = self.mjm.hfield_ncol[0]
            size = self.mjm.hfield_size[0]  # [rx, ry, rz_max, rz_min]

            # Convert world coordinates to heightfield indices (vectorized for all envs)
            x_idx = ((root_pos[:, 0] / size[0] + 0.5) * ncol).long()
            y_idx = ((root_pos[:, 1] / size[1] + 0.5) * nrow).long()

            # Clamp indices to valid range
            x_idx = torch.clamp(x_idx, 0, ncol - 1)
            y_idx = torch.clamp(y_idx, 0, nrow - 1)

            # Get heightfield data as torch tensor
            hfield_2d = torch.from_numpy(
                self.mjm.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
            ).to(self.device)

            # For simplicity, sample terrain height at the root position
            # (averaging over a grid would require more complex indexing)
            terrain_height = hfield_2d[y_idx, x_idx] * size[2]
            height = root_pos[:, 2] - terrain_height
        else:
            # No heightfield, use absolute z position
            height = root_pos[:, 2]

        height_error = -((height - height_goal)**2)
        return self.task_cfg.w_height * height_error
