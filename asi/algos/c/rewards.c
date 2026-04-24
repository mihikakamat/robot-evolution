/* Reward functions for predictive sampling. */

#include "rewards.h"
#include <string.h>
#include <math.h>

/* Global config for unimal walker */
UnimalWalkerConfig unimal_walker_config = {
    .velocity_goal = 1.0,
    .w_ctrl_penalty = 0.0,
    .w_speed_error = 1.0,
    .w_head_ground_penalty = 1.0,
    .w_height = 0.0,
    .use_local_frame = 0,
    .torso_linvel_adr = -1,
    .torso_xaxis_adr = -1,
    .torso_pos_adr = -1,
    .torso_geom_id = -1,
    .torso_body_id = -1,
    .root_joint_qpos_adr = -1,
    .torso_radius = 0.0,
};

/* Global config for unimal manipulation */
UnimalManipulationConfig unimal_manipulation_config = {
    .w_ctrl_penalty = 0.001,
    .w_push_reward = 2.0,
    .w_contact_reward = 1.0,
    .w_far_box_penalty = 0.2,
    .w_head_ground_penalty = 0.2,
    .w_height = 0.0,
    .box_pos_adr = -1,
    .goal_pos_adr = -1,
    .torso_pos_adr = -1,
    .torso_geom_id = -1,
    .torso_body_id = -1,
    .root_joint_qpos_adr = -1,
    .torso_radius = 0.0,
    .contact_proxy_distance = 0.25,
    .far_box_threshold = 0.35,
    .prev_distance = 0.0,
    .prev_distance_set = 0,
    .last_time = 0.0,
    .has_last_time = 0,
};

/* Global config for unimal orientation */
UnimalOrientationConfig unimal_orientation_config = {
    .w_ctrl_penalty = 0.001,
    .w_orientation_reward = 2.0,
    .w_contact_reward = 1.0,
    .w_distance_penalty = 0.2,
    .w_head_ground_penalty = 0.2,
    .box_body_id = -1,
    .goal_box_body_id = -1,
    .box_geom_id = -1,
    .torso_geom_id = -1,
    .torso_body_id = -1,
    .box_pos_adr = -1,
    .torso_pos_adr = -1,
    .contact_proxy_distance = 0.25,
    .torso_radius = 0.0,
};

/* Helper: find sensor address by name */
static int find_sensor_adr(const mjModel* m, const char* name) {
    int sensor_id = mj_name2id(m, mjOBJ_SENSOR, name);
    if (sensor_id < 0) {
        return -1;
    }
    return m->sensor_adr[sensor_id];
}

/* Sample terrain height at an XY location using hfield 0, matching Python reward logic. */
static double terrain_height_at_xy(const mjModel* m, double x, double y) {
    if (m->nhfield <= 0) {
        return 0.0;
    }

    int hid = 0;
    int adr = m->hfield_adr[hid];
    int nrow = m->hfield_nrow[hid];
    int ncol = m->hfield_ncol[hid];

    double rx = m->hfield_size[4 * hid + 0];
    double ry = m->hfield_size[4 * hid + 1];
    double rz_max = m->hfield_size[4 * hid + 2];

    int x_idx = (int)((x / rx + 0.5) * ncol);
    int y_idx = (int)((y / ry + 0.5) * nrow);

    if (x_idx < 0) x_idx = 0;
    if (x_idx >= ncol) x_idx = ncol - 1;
    if (y_idx < 0) y_idx = 0;
    if (y_idx >= nrow) y_idx = nrow - 1;

    return m->hfield_data[adr + y_idx * ncol + x_idx] * rz_max;
}

/* Initialize unimal walker config */
int unimal_walker_init(const mjModel* m, double velocity_goal,
                       double w_ctrl_penalty, double w_speed_error, double w_head_ground_penalty, double w_height,
                       int use_local_frame) {
    unimal_walker_config.velocity_goal = velocity_goal;
    unimal_walker_config.w_ctrl_penalty = w_ctrl_penalty;
    unimal_walker_config.w_speed_error = w_speed_error;
    unimal_walker_config.w_head_ground_penalty = w_head_ground_penalty;
    unimal_walker_config.w_height = w_height;
    unimal_walker_config.use_local_frame = use_local_frame;

    /* Find torso_subtreelinvel sensor */
    unimal_walker_config.torso_linvel_adr = find_sensor_adr(m, "torso_subtreelinvel");
    if (unimal_walker_config.torso_linvel_adr < 0) {
        return -1;  /* sensor not found */
    }

    /* Find torso_xaxis sensor if using local frame */
    if (use_local_frame) {
        unimal_walker_config.torso_xaxis_adr = find_sensor_adr(m, "torso_xaxis");
        if (unimal_walker_config.torso_xaxis_adr < 0) {
            return -2;  /* sensor not found */
        }
    }

    /* Find torso_pos sensor for proxy head-ground penalty. */
    unimal_walker_config.torso_pos_adr = find_sensor_adr(m, "torso_pos");
    if (unimal_walker_config.torso_pos_adr < 0) {
        return -3;  /* sensor not found */
    }

    unimal_walker_config.torso_geom_id = mj_name2id(m, mjOBJ_GEOM, "torso/0");
    unimal_walker_config.torso_body_id = mj_name2id(m, mjOBJ_BODY, "torso/0");
    if (unimal_walker_config.torso_body_id < 0) {
        return -4;  /* body not found */
    }
    int root_joint_id = mj_name2id(m, mjOBJ_JOINT, "root");
    if (root_joint_id < 0) {
        return -5;  /* joint not found */
    }
    unimal_walker_config.root_joint_qpos_adr = m->jnt_qposadr[root_joint_id];
    if (unimal_walker_config.torso_geom_id >= 0) {
        unimal_walker_config.torso_radius = m->geom_size[3 * unimal_walker_config.torso_geom_id + 0];
    } else {
        unimal_walker_config.torso_radius = 0.0;
    }

    return 0;  /* success */
}

/* Unimal walker reward function */
double reward_unimal_walker(const mjModel* m, const mjData* d) {
    /* Get torso velocity from sensor data (3D vector) */
    const double* torso_vel = &d->sensordata[unimal_walker_config.torso_linvel_adr];

    /* Compute velocity along axis */
    double velocity;
    if (unimal_walker_config.use_local_frame) {
        /* Use local x-axis from sensor */
        const double* xaxis = &d->sensordata[unimal_walker_config.torso_xaxis_adr];
        velocity = torso_vel[0] * xaxis[0] +
                   torso_vel[1] * xaxis[1] +
                   torso_vel[2] * xaxis[2];
    } else {
        /* Global frame: velocity along world x-axis */
        velocity = torso_vel[0];
    }

    /* Control penalty: -sum(ctrl^2) */
    double ctrl_penalty = 0.0;
    for (int i = 0; i < m->nu; i++) {
        ctrl_penalty -= d->ctrl[i] * d->ctrl[i];
    }

    /* Speed error matches Python walker reward. */
    double speed_diff = velocity - unimal_walker_config.velocity_goal;
    double speed_error = exp(-(speed_diff * speed_diff) / 0.4);

    /* Height reward: terrain-aware root height error. */
    double height_goal = m->body_pos[3 * unimal_walker_config.torso_body_id + 2];
    int root_qpos_adr = unimal_walker_config.root_joint_qpos_adr;
    double root_x = d->qpos[root_qpos_adr + 0];
    double root_y = d->qpos[root_qpos_adr + 1];
    double root_z = d->qpos[root_qpos_adr + 2];
    double height = root_z;
    if (m->nhfield > 0) {
        height -= terrain_height_at_xy(m, root_x, root_y);
    }
    double height_error = -((height - height_goal) * (height - height_goal));

    /* Head-ground penalty proxy matches Python walker vec env/task reward. */
    const double* torso_pos = &d->sensordata[unimal_walker_config.torso_pos_adr];
    double head_ground_penalty = 0.0;
    if (m->nhfield == 0 && torso_pos[2] <= (unimal_walker_config.torso_radius + 1e-4)) {
        head_ground_penalty = -1.0;
    }

    /* Combined reward */
    return unimal_walker_config.w_ctrl_penalty * ctrl_penalty +
           unimal_walker_config.w_speed_error * speed_error +
           unimal_walker_config.w_height * height_error +
           unimal_walker_config.w_head_ground_penalty * head_ground_penalty;
}

/* Reward forward velocity (x-direction of root body) */
double reward_forward_velocity(const mjModel* m, const mjData* d) {
    return d->qvel[0];
}

/* Reward height of root body */
double reward_height(const mjModel* m, const mjData* d) {
    /* xpos is 3 * nbody, body 0 is world, body 1 is root */
    return d->xpos[1 * 3 + 2];  /* z coordinate of body 1 */
}

/* Penalize control effort (negative reward) */
double reward_control_cost(const mjModel* m, const mjData* d) {
    double cost = 0.0;
    for (int i = 0; i < m->nu; i++) {
        cost += d->ctrl[i] * d->ctrl[i];
    }
    return -0.01 * cost;
}

/* Initialize unimal manipulation config */
int unimal_manipulation_init(const mjModel* m, double w_ctrl_penalty,
                            double w_push_reward, double w_contact_reward, double w_far_box_penalty, double w_head_ground_penalty, double w_height) {
    unimal_manipulation_config.w_ctrl_penalty = w_ctrl_penalty;
    unimal_manipulation_config.w_push_reward = w_push_reward;
    unimal_manipulation_config.w_contact_reward = w_contact_reward;
    unimal_manipulation_config.w_far_box_penalty = w_far_box_penalty;
    unimal_manipulation_config.w_head_ground_penalty = w_head_ground_penalty;
    unimal_manipulation_config.w_height = w_height;
    unimal_manipulation_config.prev_distance_set = 0;
    unimal_manipulation_config.has_last_time = 0;

    /* Find box_pos sensor */
    unimal_manipulation_config.box_pos_adr = find_sensor_adr(m, "box_pos");
    if (unimal_manipulation_config.box_pos_adr < 0) {
        return -1;  /* sensor not found */
    }

    /* Find goal_pos sensor */
    unimal_manipulation_config.goal_pos_adr = find_sensor_adr(m, "goal_pos");
    if (unimal_manipulation_config.goal_pos_adr < 0) {
        return -2;  /* sensor not found */
    }

    /* Find torso_pos sensor */
    unimal_manipulation_config.torso_pos_adr = find_sensor_adr(m, "torso_pos");
    if (unimal_manipulation_config.torso_pos_adr < 0) {
        return -3;  /* sensor not found */
    }

    unimal_manipulation_config.torso_geom_id = mj_name2id(m, mjOBJ_GEOM, "torso/0");
    unimal_manipulation_config.torso_body_id = mj_name2id(m, mjOBJ_BODY, "torso/0");
    if (unimal_manipulation_config.torso_body_id < 0) {
        return -4;  /* torso body not found */
    }

    int root_joint_id = mj_name2id(m, mjOBJ_JOINT, "root");
    if (root_joint_id < 0) {
        return -5;  /* root joint not found */
    }
    unimal_manipulation_config.root_joint_qpos_adr = m->jnt_qposadr[root_joint_id];

    unimal_manipulation_config.torso_radius = 0.0;
    if (unimal_manipulation_config.torso_geom_id >= 0) {
        unimal_manipulation_config.torso_radius = m->geom_size[3 * unimal_manipulation_config.torso_geom_id + 0];
    }
    unimal_manipulation_config.contact_proxy_distance = unimal_manipulation_config.torso_radius + 0.25;

    /* Estimate avg limb length for far-from-box threshold. */
    double length_sum = 0.0;
    int length_count = 0;
    for (int i = 0; i < m->ngeom; i++) {
        const char* gname = mj_id2name(m, mjOBJ_GEOM, i);
        if (gname == NULL) {
            continue;
        }
        if (strncmp(gname, "limb/", 5) != 0) {
            continue;
        }
        if (m->geom_type[i] != mjGEOM_CAPSULE) {
            continue;
        }
        double half_len = m->geom_size[i * 3 + 1];
        if (half_len > 0.0) {
            length_sum += 2.0 * half_len;
            length_count += 1;
        }
    }
    if (length_count > 0) {
        unimal_manipulation_config.far_box_threshold = 1.5 * (length_sum / (double)length_count);
    } else {
        unimal_manipulation_config.far_box_threshold = 1.5 * 0.35;
    }

    return 0;  /* success */
}

/* Unimal manipulation reward function */
double reward_unimal_manipulation(const mjModel* m, const mjData* d) {
    /* Reset push baseline at rollout boundaries (non-increasing simulation time). */
    if (!unimal_manipulation_config.has_last_time ||
        d->time <= unimal_manipulation_config.last_time) {
        unimal_manipulation_config.prev_distance_set = 0;
        unimal_manipulation_config.has_last_time = 1;
    }
    unimal_manipulation_config.last_time = d->time;

    /* Get box and goal positions from sensors (3D vectors) */
    const double* box_pos = &d->sensordata[unimal_manipulation_config.box_pos_adr];
    const double* goal_pos = &d->sensordata[unimal_manipulation_config.goal_pos_adr];
    const double* torso_pos = &d->sensordata[unimal_manipulation_config.torso_pos_adr];

    /* Calculate horizontal distance (x, y only) */
    double dx = box_pos[0] - goal_pos[0];
    double dy = box_pos[1] - goal_pos[1];
    double d_current = sqrt(dx * dx + dy * dy);
    double dx_reach = torso_pos[0] - box_pos[0];
    double dy_reach = torso_pos[1] - box_pos[1];
    double d_reach = sqrt(dx_reach * dx_reach + dy_reach * dy_reach);

    /* Initialize previous distance on first call */
    if (!unimal_manipulation_config.prev_distance_set) {
        unimal_manipulation_config.prev_distance = d_current;
        unimal_manipulation_config.prev_distance_set = 1;
    }

    /* Dense ratio-based shaping with distance-aware exponential weighting. */
    double epsilon = 1e-6;
    double exp_k = 0.1;
    double d_cap = 5.0;
    double d_prev = unimal_manipulation_config.prev_distance;
    double ratio_term = log((d_prev + epsilon) / (d_current + epsilon));
    double clipped_prev = d_prev < d_cap ? d_prev : d_cap;
    double distance_weight = exp(exp_k * clipped_prev);
    double push_reward = distance_weight * ratio_term;
    unimal_manipulation_config.prev_distance = d_current;

    /* Match Python vector env proxy contact reward. */
    double contact_reward = (d_reach <= unimal_manipulation_config.contact_proxy_distance) ? 1.0 : 0.0;

    double far_box_penalty = -(d_reach - unimal_manipulation_config.far_box_threshold);
    if (far_box_penalty > 0.0) {
        far_box_penalty = 0.0;
    }

    /* Control penalty: -sum(ctrl^2) */
    double ctrl_penalty = 0.0;
    for (int i = 0; i < m->nu; i++) {
        ctrl_penalty -= d->ctrl[i] * d->ctrl[i];
    }

    /* Match Python vector env height reward (terrain-aware if hfield present). */
    double height_goal = m->body_pos[3 * unimal_manipulation_config.torso_body_id + 2];
    int root_qpos_adr = unimal_manipulation_config.root_joint_qpos_adr;
    double root_x = d->qpos[root_qpos_adr + 0];
    double root_y = d->qpos[root_qpos_adr + 1];
    double root_z = d->qpos[root_qpos_adr + 2];
    double height = root_z;
    if (m->nhfield > 0) {
        height -= terrain_height_at_xy(m, root_x, root_y);
    }
    double height_error = -((height - height_goal) * (height - height_goal));

    double head_ground_penalty = 0.0;
    if (m->nhfield == 0 && torso_pos[2] <= (unimal_manipulation_config.torso_radius + 1e-4)) {
        head_ground_penalty = -1.0;
    }

    /* Combined reward */
    return unimal_manipulation_config.w_ctrl_penalty * ctrl_penalty +
           unimal_manipulation_config.w_push_reward * push_reward +
           unimal_manipulation_config.w_contact_reward * contact_reward +
           unimal_manipulation_config.w_far_box_penalty * far_box_penalty +
           unimal_manipulation_config.w_head_ground_penalty * head_ground_penalty +
           unimal_manipulation_config.w_height * height_error;
}

/* Helper: compute angle between two quaternions [w, x, y, z] */
static double quat_diff_angle(const double* q1, const double* q2) {
    /* Normalize quaternions */
    double q1_norm = sqrt(q1[0]*q1[0] + q1[1]*q1[1] + q1[2]*q1[2] + q1[3]*q1[3]);
    double q2_norm = sqrt(q2[0]*q2[0] + q2[1]*q2[1] + q2[2]*q2[2] + q2[3]*q2[3]);

    if (q1_norm < 1e-10 || q2_norm < 1e-10) {
        return 0.0;  /* degenerate quaternion */
    }

    double q1_n[4] = {q1[0]/q1_norm, q1[1]/q1_norm, q1[2]/q1_norm, q1[3]/q1_norm};
    double q2_n[4] = {q2[0]/q2_norm, q2[1]/q2_norm, q2[2]/q2_norm, q2[3]/q2_norm};

    /* Dot product */
    double dot = q1_n[0]*q2_n[0] + q1_n[1]*q2_n[1] + q1_n[2]*q2_n[2] + q1_n[3]*q2_n[3];

    /* Clamp to [-1, 1] */
    if (dot > 1.0) dot = 1.0;
    if (dot < -1.0) dot = -1.0;

    /* Handle q vs -q ambiguity: take absolute value */
    if (dot < 0.0) dot = -dot;

    /* Angle = 2 * acos(|dot|) */
    return 2.0 * acos(dot);
}

/* Initialize unimal orientation config */
int unimal_orientation_init(const mjModel* m, double w_ctrl_penalty,
                           double w_orientation_reward, double w_contact_reward,
                           double w_distance_penalty, double w_head_ground_penalty) {
    unimal_orientation_config.w_ctrl_penalty = w_ctrl_penalty;
    unimal_orientation_config.w_orientation_reward = w_orientation_reward;
    unimal_orientation_config.w_contact_reward = w_contact_reward;
    unimal_orientation_config.w_distance_penalty = w_distance_penalty;
    unimal_orientation_config.w_head_ground_penalty = w_head_ground_penalty;

    /* Find body IDs */
    unimal_orientation_config.box_body_id = mj_name2id(m, mjOBJ_BODY, "box");
    if (unimal_orientation_config.box_body_id < 0) {
        return -1;  /* box body not found */
    }

    unimal_orientation_config.goal_box_body_id = mj_name2id(m, mjOBJ_BODY, "goal_box");
    if (unimal_orientation_config.goal_box_body_id < 0) {
        return -2;  /* goal_box body not found */
    }

    /* Find geom IDs */
    unimal_orientation_config.box_geom_id = mj_name2id(m, mjOBJ_GEOM, "box");
    unimal_orientation_config.torso_geom_id = mj_name2id(m, mjOBJ_GEOM, "torso/0");

    unimal_orientation_config.torso_body_id = mj_name2id(m, mjOBJ_BODY, "torso/0");
    if (unimal_orientation_config.torso_body_id < 0) {
        return -3;  /* torso body not found */
    }

    /* Find sensor addresses */
    unimal_orientation_config.box_pos_adr = find_sensor_adr(m, "box_pos");
    if (unimal_orientation_config.box_pos_adr < 0) {
        return -4;  /* box_pos sensor not found */
    }

    unimal_orientation_config.torso_pos_adr = find_sensor_adr(m, "torso_pos");
    if (unimal_orientation_config.torso_pos_adr < 0) {
        return -5;  /* torso_pos sensor not found */
    }

    /* Set contact proxy distance */
    if (unimal_orientation_config.torso_geom_id >= 0) {
        unimal_orientation_config.torso_radius = m->geom_size[3 * unimal_orientation_config.torso_geom_id + 0];
    } else {
        unimal_orientation_config.torso_radius = 0.0;
    }
    unimal_orientation_config.contact_proxy_distance = unimal_orientation_config.torso_radius + 0.25;

    return 0;  /* success */
}

/* Unimal orientation reward function */
double reward_unimal_orientation(const mjModel* m, const mjData* d) {
    /* Get quaternions for box and goal_box from xquat array */
    /* xquat is stored as [nquat, 4] where nquat == nbody */
    const double* box_quat = &d->xquat[4 * unimal_orientation_config.box_body_id];
    const double* goal_box_quat = &d->xquat[4 * unimal_orientation_config.goal_box_body_id];

    /* Compute angle between quaternions */
    double angle_diff = quat_diff_angle(box_quat, goal_box_quat);

    /* Orientation reward: exponential decay */
    double orientation_reward = exp(-3.0 * angle_diff);

    /* Control penalty: -sum(ctrl^2) */
    double ctrl_penalty = 0.0;
    for (int i = 0; i < m->nu; i++) {
        ctrl_penalty -= d->ctrl[i] * d->ctrl[i];
    }

    /* Contact reward: proximity proxy */
    const double* box_pos = &d->sensordata[unimal_orientation_config.box_pos_adr];
    const double* torso_pos = &d->sensordata[unimal_orientation_config.torso_pos_adr];
    double dx = torso_pos[0] - box_pos[0];
    double dy = torso_pos[1] - box_pos[1];
    double d_reach = sqrt(dx*dx + dy*dy);
    double contact_reward = (d_reach <= unimal_orientation_config.contact_proxy_distance) ? 1.0 : 0.0;

    /* Distance penalty: penalty if too far */
    double distance_penalty = -(d_reach - 0.5);
    if (distance_penalty > 0.0) {
        distance_penalty = 0.0;
    }

    /* Head ground penalty */
    double head_ground_penalty = 0.0;
    if (m->nhfield == 0 && torso_pos[2] <= (unimal_orientation_config.torso_radius + 1e-4)) {
        head_ground_penalty = -1.0;
    }

    /* Combined reward */
    return unimal_orientation_config.w_orientation_reward * orientation_reward +
           unimal_orientation_config.w_ctrl_penalty * ctrl_penalty +
           unimal_orientation_config.w_contact_reward * contact_reward +
           unimal_orientation_config.w_distance_penalty * distance_penalty +
           unimal_orientation_config.w_head_ground_penalty * head_ground_penalty;
}
