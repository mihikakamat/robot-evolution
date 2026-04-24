/* Reward functions for predictive sampling.
 *
 * The reward function signature must be:
 *   double reward_func(const mjModel* m, const mjData* d);
 */

#ifndef REWARDS_H
#define REWARDS_H

#include <mujoco/mujoco.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unimal walker reward configuration */
typedef struct {
    double velocity_goal;
    double w_ctrl_penalty;
    double w_speed_error;
    double w_head_ground_penalty;
    double w_height;
    int use_local_frame;      /* 0 = global, 1 = localx */
    int torso_linvel_adr;     /* sensor address for torso_subtreelinvel */
    int torso_xaxis_adr;      /* sensor address for torso_xaxis (if use_local_frame) */
    int torso_pos_adr;        /* sensor address for torso_pos */
    int torso_geom_id;        /* geom id for torso/0 */
    int torso_body_id;        /* body id for torso/0 */
    int root_joint_qpos_adr;  /* qpos address for root joint */
    double torso_radius;      /* radius of torso/0 geom */
} UnimalWalkerConfig;

/* Unimal manipulation reward configuration */
typedef struct {
    double w_ctrl_penalty;
    double w_push_reward;
    double w_contact_reward;
    double w_far_box_penalty;
    double w_head_ground_penalty;
    double w_height;
    int box_pos_adr;          /* sensor address for box_pos */
    int goal_pos_adr;         /* sensor address for goal_pos */
    int torso_pos_adr;        /* sensor address for torso_pos */
    int torso_geom_id;        /* geom id for torso/0 */
    int torso_body_id;        /* body id for torso/0 */
    int root_joint_qpos_adr;  /* qpos address for root joint */
    double torso_radius;      /* radius of torso/0 geom */
    double contact_proxy_distance; /* torso_radius + 0.25 */
    double far_box_threshold; /* distance threshold for linear far penalty */
    double prev_distance;     /* previous box-to-goal distance */
    int prev_distance_set;    /* flag: has previous distance been set? */
    double last_time;         /* last simulation time seen by reward function */
    int has_last_time;        /* flag: has last_time been initialized? */
} UnimalManipulationConfig;

/* Unimal orientation reward configuration */
typedef struct {
    double w_ctrl_penalty;
    double w_orientation_reward;
    double w_contact_reward;
    double w_distance_penalty;
    double w_head_ground_penalty;
    int box_body_id;          /* body id for box */
    int goal_box_body_id;     /* body id for goal_box */
    int box_geom_id;          /* geom id for box */
    int torso_geom_id;        /* geom id for torso/0 */
    int torso_body_id;        /* body id for torso/0 */
    int box_pos_adr;          /* sensor address for box_pos */
    int torso_pos_adr;        /* sensor address for torso_pos */
    double contact_proxy_distance; /* torso_radius + 0.25 */
    double torso_radius;      /* radius of torso/0 geom */
} UnimalOrientationConfig;

/* Global configs - must be set before calling reward functions */
extern UnimalWalkerConfig unimal_walker_config;
extern UnimalManipulationConfig unimal_manipulation_config;
extern UnimalOrientationConfig unimal_orientation_config;

/* Initialize unimal walker config by finding sensor addresses */
int unimal_walker_init(const mjModel* m, double velocity_goal,
                       double w_ctrl_penalty, double w_speed_error, double w_head_ground_penalty, double w_height,
                       int use_local_frame);

/* Unimal walker reward function */
double reward_unimal_walker(const mjModel* m, const mjData* d);

/* Initialize unimal manipulation config by finding sensor addresses */
int unimal_manipulation_init(const mjModel* m, double w_ctrl_penalty,
                            double w_push_reward, double w_contact_reward, double w_far_box_penalty, double w_head_ground_penalty, double w_height);

/* Unimal manipulation reward function */
double reward_unimal_manipulation(const mjModel* m, const mjData* d);

/* Initialize unimal orientation config by finding body and sensor addresses */
int unimal_orientation_init(const mjModel* m, double w_ctrl_penalty,
                           double w_orientation_reward, double w_contact_reward,
                           double w_distance_penalty, double w_head_ground_penalty);

/* Unimal orientation reward function */
double reward_unimal_orientation(const mjModel* m, const mjData* d);

/* Simple reward functions */
double reward_forward_velocity(const mjModel* m, const mjData* d);
double reward_height(const mjModel* m, const mjData* d);
double reward_control_cost(const mjModel* m, const mjData* d);

#ifdef __cplusplus
}
#endif

#endif /* REWARDS_H */
