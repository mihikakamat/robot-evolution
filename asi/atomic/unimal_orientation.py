import attrs
import numpy as np
import mujoco
import torch
import warp as wp
import mujoco_warp as mjw

from asi.atomic.task import TaskSettings
from asi.algos.rl.unimal_vec_env import UnimalVecEnv


def _quat_diff_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    """Compute angle of rotation between two quaternions (in radians).

    Args:
        q1, q2: quaternions as [w, x, y, z]

    Returns:
        Angle in radians [0, pi]
    """
    # Normalize
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    # Compute dot product
    dot = np.clip(np.dot(q1, q2), -1.0, 1.0)

    # Handle q vs -q ambiguity: we want the smaller angle
    if dot < 0:
        dot = -dot

    # Angle = 2 * acos(|dot|)
    return 2.0 * np.arccos(dot)


def _is_unimal_geom_name(name: str | None) -> bool:
    return bool(name) and (name.startswith("torso/") or name.startswith("limb/"))


@attrs.define(frozen=True)
class UnimalOrientationTaskSettings(TaskSettings):

    info_str: str = "Unimal-Orientation"
    w_ctrl_penalty: float = 0.001
    w_orientation_reward: float = 2.0
    w_contact_reward: float = 1.0
    w_distance_penalty: float = 0.2
    w_head_ground_penalty: float = 0.2
    fixed_goal_box_quat: tuple[float, float, float, float] | None = None
    w_ctrl_penalty_score: float | None = 0.0
    w_orientation_reward_score: float | None = None
    w_contact_reward_score: float | None = None
    w_distance_penalty_score: float | None = None
    w_head_ground_penalty_score: float | None = None

    def for_morphology_scoring(self):
        return attrs.evolve(
            self,
            w_ctrl_penalty=self.w_ctrl_penalty if self.w_ctrl_penalty_score is None else self.w_ctrl_penalty_score,
            w_orientation_reward=self.w_orientation_reward if self.w_orientation_reward_score is None else self.w_orientation_reward_score,
            w_contact_reward=self.w_contact_reward if self.w_contact_reward_score is None else self.w_contact_reward_score,
            w_distance_penalty=self.w_distance_penalty if self.w_distance_penalty_score is None else self.w_distance_penalty_score,
            w_head_ground_penalty=self.w_head_ground_penalty if self.w_head_ground_penalty_score is None else self.w_head_ground_penalty_score,
        )

    def make_reward(self):
        torso_geom_id = None

        def reward(model: mujoco.MjModel, data: mujoco.MjData) -> float:
            nonlocal torso_geom_id
            if torso_geom_id is None:
                torso_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))

            # Get orientations of both boxes
            box_quat = data.body("box").xquat  # [w, x, y, z]
            goal_box_quat = data.body("goal_box").xquat  # [w, x, y, z]

            # Compute angle difference between orientations
            angle_diff = _quat_diff_angle(box_quat, goal_box_quat)

            # Orientation reward: exponential decay of angle difference
            orientation_reward = np.exp(-3.0 * angle_diff)

            # Distance penalty: encourage box to be near the unimal
            box_pos = data.sensor("box_pos").data
            torso_pos = data.sensor("torso_pos").data
            d_reach = np.linalg.norm((torso_pos - box_pos)[:2])  # horizontal distance only
            distance_penalty = -max(0.0, d_reach - 0.5)  # penalty if too far

            # Match warp semantics: binary proximity proxy.
            torso_radius = 0.0
            if torso_geom_id >= 0:
                torso_radius = float(model.geom_size[torso_geom_id, 0])
            contact_proxy_distance = torso_radius + 0.25
            contact_reward = 1.0 if d_reach <= contact_proxy_distance else 0.0

            # Control penalty
            ctrl_penalty = -np.dot(data.ctrl, data.ctrl)

            # Match warp semantics: torso-height proxy on flat terrain.
            head_ground_penalty = 0.0
            if model.nhfield == 0:
                if torso_pos[2] <= (torso_radius + 1e-4):
                    head_ground_penalty = -1.0

            return float(
                self.w_orientation_reward * orientation_reward
                + self.w_ctrl_penalty * ctrl_penalty
                + self.w_contact_reward * contact_reward
                + self.w_distance_penalty * distance_penalty
                + self.w_head_ground_penalty * head_ground_penalty
            )

        return reward
    
    def make_warp_reward(self):
        def read_warp_sensor(sensor_name: str, data: mjw._src.types.Data, mjm: mujoco.MjModel) -> np.ndarray:
            sensor = mjm.sensor(sensor_name)
            sensor_adr = int(sensor.adr[0])
            sensor_dim = int(sensor.dim[0])
            return data.sensordata[:, sensor_adr : sensor_adr + sensor_dim].numpy()

        def read_warp_body_quat(body_name: str, data: mjw._src.types.Data, mjm: mujoco.MjModel) -> np.ndarray:
            """Read quaternion of a body. Returns array of shape (n_worlds, 4) with [w, x, y, z]."""
            body_id = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, body_name))
            # xquat is stored in data with shape (n_worlds, n_bodies, 4)
            return data.xquat[:, body_id, :].numpy()

        def reward(mjm: mujoco.MjModel, data: mjw._src.types.Data) -> np.ndarray:
            """Returns np.ndarray of shape (data.nworld,)"""
            torso_geom_id = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
            torso_radius = 0.0
            if torso_geom_id >= 0:
                torso_radius = float(mjm.geom_size[torso_geom_id, 0])
            contact_proxy_distance = torso_radius + 0.25

            # Get quaternions for both boxes
            box_quat = read_warp_body_quat("box", data, mjm)  # shape: (n_worlds, 4)
            goal_box_quat = read_warp_body_quat("goal_box", data, mjm)  # shape: (n_worlds, 4)

            # Normalize quaternions
            box_quat = box_quat / (np.linalg.norm(box_quat, axis=1, keepdims=True) + 1e-8)
            goal_box_quat = goal_box_quat / (np.linalg.norm(goal_box_quat, axis=1, keepdims=True) + 1e-8)

            # Compute dot product between quaternions
            dot = np.clip((box_quat * goal_box_quat).sum(axis=1), -1.0, 1.0)

            # Handle q vs -q ambiguity
            dot = np.abs(dot)

            # Angle = 2 * acos(|dot|)
            angle_diff = 2.0 * np.arccos(dot)

            # Orientation reward
            orientation_reward = np.exp(-3.0 * angle_diff)

            # Contact reward
            box_pos = read_warp_sensor("box_pos", data, mjm)  # shape: (n_worlds, 3)
            torso_pos = read_warp_sensor("torso_pos", data, mjm)  # shape: (n_worlds, 3)
            d_reach = np.linalg.norm((torso_pos - box_pos)[:, :2], axis=1)  # horizontal distance
            distance_penalty = -np.maximum(0.0, d_reach - 0.5)

            # Control penalty
            ctrl_penalty = -(data.ctrl.numpy() ** 2).sum(axis=1)

            # Contact reward proxy (same semantics as warp vec env path).
            contact_reward = np.where(
                d_reach <= contact_proxy_distance,
                np.ones_like(d_reach),
                np.zeros_like(d_reach),
            )

            # Head-ground penalty proxy on flat terrain.
            if mjm.nhfield == 0:
                head_ground_penalty = np.where(
                    torso_pos[:, 2] <= (torso_radius + 1e-4),
                    -np.ones_like(d_reach),
                    np.zeros_like(d_reach),
                )
            else:
                head_ground_penalty = np.zeros_like(d_reach)

            return (
                self.w_orientation_reward * orientation_reward
                + self.w_ctrl_penalty * ctrl_penalty
                + self.w_contact_reward * contact_reward
                + self.w_distance_penalty * distance_penalty
                + self.w_head_ground_penalty * head_ground_penalty
            )

        return reward
    
    @property
    def vec_env_cls(self):
        return UnimalOrientationVecEnv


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


class UnimalOrientationVecEnv(UnimalVecEnv):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Cache body IDs for quaternion reading
        self._box_body_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "box"))
        self._goal_box_body_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "goal_box"))
        # Cache geom IDs for contact checking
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
        self._goal_mocap_id = -1
        if self._goal_box_body_id >= 0:
            self._goal_mocap_id = int(self.mjm.body_mocapid[self._goal_box_body_id])
        self._goal_rng = np.random.default_rng(self.runner_cfg.seed)
        self.randomize_goal_orientations(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def get_reward(self):
        rew = self.get_orientation_reward() + self.get_ctrl_reward() + self.get_contact_reward() + self.get_distance_penalty() + self.get_head_ground_penalty()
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
        return self.get_orientation_reward() + self.get_ctrl_reward()

    def _read_warp_body_quat_torch(self, body_id: int) -> torch.Tensor:
        """Read body quaternion from warp data for both packed and unpacked layouts."""
        xquat = wp.to_torch(self.d.xquat)
        if xquat.ndim == 3:
            # (num_envs, nbody, 4)
            return xquat[:, body_id, :]
        if xquat.ndim == 2:
            # Some mjw versions expose (num_envs, nbody*4)
            nbody = int(self.mjm.nbody)
            expected = nbody * 4
            if xquat.shape[1] != expected:
                raise RuntimeError(
                    f"Unexpected warp xquat shape {tuple(xquat.shape)} (expected second dim {expected})."
                )
            start = 4 * body_id
            return xquat[:, start:start + 4]
        raise RuntimeError(f"Unexpected warp xquat rank: {xquat.ndim}")

    def get_orientation_reward(self) -> torch.Tensor:
        """Compute reward based on orientation matching."""
        if self.use_warp:
            # Warp backend: read quaternions directly
            box_quat = self._read_warp_body_quat_torch(self._box_body_id)
            goal_box_quat = self._read_warp_body_quat_torch(self._goal_box_body_id)
        else:
            # Non-warp backend
            box_quat = torch.from_numpy(self.mjd.xquat[self._box_body_id:self._box_body_id+1].astype(np.float32)).to(self.device)
            goal_box_quat = torch.from_numpy(self.mjd.xquat[self._goal_box_body_id:self._goal_box_body_id+1].astype(np.float32)).to(self.device)

        # Normalize
        box_quat = box_quat / (torch.norm(box_quat, dim=1, keepdim=True) + 1e-8)
        goal_box_quat = goal_box_quat / (torch.norm(goal_box_quat, dim=1, keepdim=True) + 1e-8)

        # Compute dot product
        dot = torch.clamp((box_quat * goal_box_quat).sum(dim=1), -1.0, 1.0)

        # Handle q vs -q ambiguity
        dot = torch.abs(dot)

        # Angle = 2 * acos(|dot|)
        angle_diff = 2.0 * torch.acos(dot)

        # Orientation reward
        orientation_reward = torch.exp(-3.0 * angle_diff)
        return self.task_cfg.w_orientation_reward * orientation_reward

    def get_contact_reward(self) -> torch.Tensor:
        """Reward for making contact with the box."""
        box_pos = self.read_sensor("box_pos")
        torso_pos = self.read_sensor("torso_pos")
        d = torch.norm((torso_pos - box_pos)[:, :2], dim=1)
        contact = d <= self._contact_proxy_distance
        reward = torch.where(contact, torch.ones_like(d), torch.zeros_like(d))
        return self.task_cfg.w_contact_reward * reward

    def get_distance_penalty(self) -> torch.Tensor:
        """Penalty for being too far from the box."""
        box_pos = self.read_sensor("box_pos")
        torso_pos = self.read_sensor("torso_pos")
        d = torch.norm((torso_pos - box_pos)[:, :2], dim=1)
        penalty = -torch.clamp(d - 0.5, min=0.0)
        return self.task_cfg.w_distance_penalty * penalty

    def get_ctrl_reward(self):
        ctrl_penalty = -(self.read_ctrl() ** 2).sum(dim=1)
        return self.task_cfg.w_ctrl_penalty * ctrl_penalty

    def head_ground_contact_mask(self) -> torch.Tensor:
        if self.mjm.nhfield > 0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        torso_pos = self.read_sensor("torso_pos")
        return torso_pos[:, 2] <= (self._torso_radius + 1e-4)

    def get_head_ground_penalty(self) -> torch.Tensor:
        """Penalty if torso is in contact with floor."""
        contact_mask = self.head_ground_contact_mask()
        penalty = torch.where(contact_mask, -torch.ones_like(contact_mask, dtype=torch.float32), torch.zeros_like(contact_mask, dtype=torch.float32))
        return self.task_cfg.w_head_ground_penalty * penalty

    def _sample_goal_quat(self) -> np.ndarray:
        if self.task_cfg.fixed_goal_box_quat is not None:
            q = np.asarray(self.task_cfg.fixed_goal_box_quat, dtype=np.float32)
            n = float(np.linalg.norm(q))
            if n <= 1e-12:
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            q = q / n
            if q[0] < 0:
                q = -q
            return q.astype(np.float32)

        q = self._goal_rng.normal(size=4).astype(np.float32)
        n = float(np.linalg.norm(q))
        if n <= 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        q = q / n
        if q[0] < 0:
            q = -q
        return q.astype(np.float32)

    def randomize_goal_orientations(self, mask: torch.Tensor) -> None:
        if self._goal_mocap_id < 0 or mask is None:
            return

        mask_cpu = mask.detach().cpu().numpy().astype(bool)
        if not np.any(mask_cpu):
            return

        idxs = np.where(mask_cpu)[0]
        quats = np.stack([self._sample_goal_quat() for _ in idxs], axis=0)

        if self.use_warp:
            mocap_quat = wp.to_torch(self.d.mocap_quat)
            quats_t = torch.from_numpy(quats).to(mocap_quat.device, dtype=mocap_quat.dtype)
            idxs_t = torch.as_tensor(idxs, device=mocap_quat.device, dtype=torch.long)
            if mocap_quat.ndim == 3:
                mocap_quat[idxs_t, self._goal_mocap_id, :] = quats_t
            elif mocap_quat.ndim == 2:
                nmocap = int(self.mjm.nmocap)
                expected = nmocap * 4
                if mocap_quat.shape[1] != expected:
                    raise RuntimeError(
                        f"Unexpected warp mocap_quat shape {tuple(mocap_quat.shape)} (expected second dim {expected})."
                    )
                s = 4 * self._goal_mocap_id
                mocap_quat[idxs_t, s:s + 4] = quats_t
            else:
                raise RuntimeError(f"Unexpected warp mocap_quat rank: {mocap_quat.ndim}")
        else:
            # Non-warp backend only supports num_envs == 1.
            if bool(mask_cpu[0]):
                self.mjd.mocap_quat[self._goal_mocap_id, :] = quats[0]
                mujoco.mj_forward(self.mjm, self.mjd)

    def reset(self, dones: torch.Tensor) -> None:
        super().reset(dones)
        self.randomize_goal_orientations(dones)
