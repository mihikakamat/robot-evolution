import attrs
import numpy as np
import mujoco
from typing import Literal
import torch
import warp as wp
import mujoco_warp as mjw

from asi.atomic.task import TaskSettings
from asi.algos.rl.settings import RunnerSettings
from asi.algos.rl.unimal_vec_env import UnimalVecEnv

@attrs.define(frozen=True)
class UnimalWalkerTaskSettings(TaskSettings):

    info_str: str = "Unimal-Walk"
    velocity_goal: float = 1.0
    w_ctrl_penalty: float = 0.001 # TODO: rename w_0 and w_3 for clarity
    w_speed_error: float = 1.0
    w_head_ground_penalty: float = 1.0
    w_height: float = 0
    w_ctrl_penalty_score: float | None = 0.0
    w_speed_error_score: float | None = None
    w_head_ground_penalty_score: float | None = None
    w_height_score: float | None = None
    velocity_frame: Literal["global", "localx"] = "global"

    def for_morphology_scoring(self):
        return attrs.evolve(
            self,
            w_ctrl_penalty=self.w_ctrl_penalty if self.w_ctrl_penalty_score is None else self.w_ctrl_penalty_score,
            w_speed_error=self.w_speed_error if self.w_speed_error_score is None else self.w_speed_error_score,
            w_head_ground_penalty=self.w_head_ground_penalty if self.w_head_ground_penalty_score is None else self.w_head_ground_penalty_score,
            w_height=self.w_height if self.w_height_score is None else self.w_height_score,
        )

    def make_reward(self):
        torso_geom_id = None
        torso_radius = None

        def reward(model: mujoco.MjModel, data: mujoco.MjData) -> float:
            nonlocal torso_geom_id, torso_radius
            if torso_geom_id is None:
                torso_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
            if torso_radius is None:
                torso_radius = 0.0
                if torso_geom_id >= 0:
                    torso_radius = float(model.geom_size[torso_geom_id, 0])

            height_goal = model.body("torso/0").pos[2]
            torso_vel = data.sensor("torso_subtreelinvel").data
            torso_pos = data.sensor("torso_pos").data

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

            if self.velocity_frame == "global":
                velocity_axis = np.array([1., 0., 0.])
            elif self.velocity_frame == "localx":
                velocity_axis = data.sensor("torso_xaxis").data
            else:
                raise ValueError

            velocity = np.dot(torso_vel, velocity_axis)

            #relevant residuals
            ctrl_penalty = -np.dot(data.ctrl, data.ctrl)
            speed_error = np.exp(-((velocity - self.velocity_goal) ** 2) / (0.4))
            height_error = -((height - height_goal)**2)
            head_ground_penalty = 0.0
            if model.nhfield == 0 and torso_pos[2] <= (torso_radius + 1e-4):
                head_ground_penalty = -1.0
            return float(
                self.w_height * height_error
                + self.w_ctrl_penalty * ctrl_penalty
                + self.w_speed_error * speed_error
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
            torso_geom_id = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
            torso_radius = 0.0
            if torso_geom_id >= 0:
                torso_radius = float(mjm.geom_size[torso_geom_id, 0])

            torso_vel = read_warp_sensor("torso_subtreelinvel", data, mjm)
            torso_pos = read_warp_sensor("torso_pos", data, mjm)

            if self.velocity_frame == "global":
                velocity_axis = np.array([1., 0., 0.])    
            elif self.velocity_frame == "localx":
                velocity_axis = read_warp_sensor("torso_xaxis", data, mjm)
            else:
                raise ValueError
            
            velocity = (torso_vel * velocity_axis).sum(axis=1)

            ctrl_penalty = -(data.ctrl.numpy() ** 2).sum(axis=1)
            speed_error = np.exp(-((velocity - self.velocity_goal) ** 2) / (0.4))
            height_goal = mjm.body("torso/0").pos[2]
            root_qpos = read_warp_joint_qpos("root", data, mjm).numpy()

            if mjm.nhfield > 0:
                adr = mjm.hfield_adr[0]
                nrow = mjm.hfield_nrow[0]
                ncol = mjm.hfield_ncol[0]
                size = mjm.hfield_size[0]

                x_idx = ((root_qpos[:, 0] / size[0] + 0.5) * ncol).astype(np.int64)
                y_idx = ((root_qpos[:, 1] / size[1] + 0.5) * nrow).astype(np.int64)
                x_idx = np.clip(x_idx, 0, ncol - 1)
                y_idx = np.clip(y_idx, 0, nrow - 1)
                hfield_2d = mjm.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol)
                terrain_height = hfield_2d[y_idx, x_idx] * size[2]
                height = root_qpos[:, 2] - terrain_height
            else:
                height = root_qpos[:, 2]

            height_error = -((height - height_goal) ** 2)
            if mjm.nhfield == 0:
                head_ground_penalty = np.where(
                    torso_pos[:, 2] <= (torso_radius + 1e-4),
                    -np.ones_like(speed_error),
                    np.zeros_like(speed_error),
                )
            else:
                head_ground_penalty = np.zeros_like(speed_error)
            return (
                self.w_ctrl_penalty * ctrl_penalty
                + self.w_speed_error * speed_error
                + self.w_height * height_error
                + self.w_head_ground_penalty * head_ground_penalty
            )
        
        return reward
    
    @property
    def vec_env_cls(self):
        return UnimalWalkerVecEnv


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


class UnimalWalkerVecEnv(UnimalVecEnv):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._torso_geom_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "torso/0"))
        self._floor_geom_id = int(mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        self._torso_radius = 0.0
        if self._torso_geom_id >= 0:
            self._torso_radius = float(self.mjm.geom_size[self._torso_geom_id, 0])

    def get_reward(self):
        rew = (
            self.get_ctrl_reward()
            + self.get_vel_reward()
            + self.get_height_reward()
            + self.get_head_ground_penalty()
        )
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
        return self.get_vel_reward() + self.get_ctrl_reward()


    def get_vel_reward(self):
        torso_vel = self.read_sensor("torso_subtreelinvel")

        if self.task_cfg.velocity_frame == "global":
            velocity_axis = torch.tensor([1., 0., 0.], device=self.device)    
        elif self.task_cfg.velocity_frame == "localx":
            velocity_axis = self.read_sensor("torso_xaxis")
        else:
            raise ValueError

        velocity = (torso_vel * velocity_axis).sum(dim=1)
        speed_error = torch.exp(-((velocity - self.task_cfg.velocity_goal) ** 2) / (0.4))
        return self.task_cfg.w_speed_error * speed_error

    def get_ctrl_reward(self):
        ctrl_penalty = -(self.read_ctrl() ** 2).sum(dim=1)
        return self.task_cfg.w_ctrl_penalty * ctrl_penalty

    def head_ground_contact_mask(self) -> torch.Tensor:
        """Detect torso/0 touching flat ground for each env."""
        if self.mjm.nhfield > 0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        if self.use_warp:
            # Warp backend: approximate contact by sphere penetration against z=0 floor.
            torso_pos = self.read_sensor("torso_pos")
            return torso_pos[:, 2] <= (self._torso_radius + 1e-4)

        # Python backend: exact contact pair check against floor geom.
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
