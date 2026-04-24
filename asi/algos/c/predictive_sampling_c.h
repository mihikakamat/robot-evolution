/* Copyright 2023 DeepMind Technologies Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef PREDICTIVE_SAMPLING_C_H
#define PREDICTIVE_SAMPLING_C_H

#include <mujoco/mujoco.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Policy structure */
typedef struct {
    int naction;
    int nspline;
    double splinestep;
    double horizon;
    double* parameters;  /* naction x nspline matrix (row-major) */
    double* times;       /* nspline array */
    char interp[16];     /* "zero", "linear", or "cubic" */
    double* limits;      /* naction x 2 matrix (row-major), can be NULL */
} Policy;

/* Reward function type - must be implemented in C by the user */
typedef double (*RewardFunc)(const mjModel* m, const mjData* d);

/* Planner structure */
typedef struct {
    mjModel* model;
    mjData* data;
    RewardFunc reward;
    double horizon;
    int nsample;
    double noise_scale;
    int nimprove;
    Policy* policy;
} Planner;

/* Policy functions */
Policy* policy_create(int naction, double horizon, double splinestep,
                      const char* interp, const double* limits);
void policy_destroy(Policy* policy);
void policy_action(const Policy* policy, double time, double* action_out);
void policy_resample(Policy* policy, double time);
void policy_add_noise(Policy* policy, double scale);
Policy* policy_noisy_copy(const Policy* policy, double scale);
void policy_clamp(const Policy* policy, const double* action_in, double* action_out);

/* Rollout function */
double rollout(const double* qpos, const double* qvel, const double* act,
               double time, const double* mocap_pos, const double* mocap_quat,
               mjModel* model, mjData* data, RewardFunc reward,
               const Policy* policy, double horizon);

/* Planner functions */
Planner* planner_create(mjModel* model, RewardFunc reward,
                        double horizon, double splinestep, double planstep,
                        int nsample, double noise_scale, int nimprove,
                        const char* interp, int use_limits, unsigned int seed);
void planner_destroy(Planner* planner);
void planner_improve_policy(Planner* planner, const double* qpos, const double* qvel,
                            const double* act, double time, const double* mocap_pos,
                            const double* mocap_quat);
void planner_action_from_policy(const Planner* planner, double time, double* action_out);

#ifdef __cplusplus
}
#endif

#endif /* PREDICTIVE_SAMPLING_C_H */
