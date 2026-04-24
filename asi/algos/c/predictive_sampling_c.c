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

#include "predictive_sampling_c.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* Deterministic planner-local RNG state */
static unsigned int g_rng_state = 1u;
static int g_randn_has_spare = 0;
static double g_randn_spare = 0.0;

static void rng_seed(unsigned int seed) {
    g_rng_state = (seed == 0u) ? 1u : seed;
    g_randn_has_spare = 0;
    g_randn_spare = 0.0;
}

static unsigned int xorshift32(void) {
    unsigned int x = g_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_state = x;
    return x;
}

/* Uniform in (0, 1). */
static double randu01(void) {
    return ((double)xorshift32() + 1.0) / 4294967297.0;
}

/* Gaussian random number via Box-Muller. */
static double randn(void) {
    if (g_randn_has_spare) {
        g_randn_has_spare = 0;
        return g_randn_spare;
    }

    g_randn_has_spare = 1;
    double u, v, s;
    do {
        u = 2.0 * randu01() - 1.0;
        v = 2.0 * randu01() - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);

    s = sqrt(-2.0 * log(s) / s);
    g_randn_spare = v * s;
    return u * s;
}

/* Binary search helper */
static int bisect_right(const double* sequence, int length, double value) {
    int left = 0;
    int right = length;

    while (left < right) {
        int mid = (left + right) / 2;
        if (value < sequence[mid]) {
            right = mid;
        } else {
            left = mid + 1;
        }
    }

    return left;
}

/* Find interval containing value */
static void find_interval(const double* sequence, int length, double value,
                         int* lower, int* upper) {
    int u = bisect_right(sequence, length, value);
    int l = u - 1;

    if (l < 0) {
        *lower = 0;
        *upper = 0;
        return;
    }
    if (l > length - 1) {
        *lower = length - 1;
        *upper = length - 1;
        return;
    }

    *lower = (l < 0) ? 0 : l;
    *upper = (u > length - 1) ? length - 1 : u;
}

/* Compute slope at a given time value */
static void compute_slope(const Policy* policy, double value, double* slope_out) {
    int lower, upper;
    find_interval(policy->times, policy->nspline, value, &lower, &upper);

    int times_length = policy->nspline;

    /* Lower out of bounds */
    if (lower == 0 && upper == 0) {
        if (times_length > 2) {
            double dt = policy->times[upper + 1] - policy->times[upper];
            for (int i = 0; i < policy->naction; i++) {
                int idx0 = i * policy->nspline + upper;
                int idx1 = i * policy->nspline + upper + 1;
                slope_out[i] = (policy->parameters[idx1] - policy->parameters[idx0]) / dt;
            }
        } else {
            for (int i = 0; i < policy->naction; i++) {
                slope_out[i] = 0.0;
            }
        }
        return;
    }

    /* Upper out of bounds */
    if (lower == times_length - 1 && upper == times_length - 1) {
        if (times_length > 2) {
            double dt = policy->times[lower] - policy->times[lower - 1];
            for (int i = 0; i < policy->naction; i++) {
                int idx0 = i * policy->nspline + lower - 1;
                int idx1 = i * policy->nspline + lower;
                slope_out[i] = (policy->parameters[idx1] - policy->parameters[idx0]) / dt;
            }
        } else {
            for (int i = 0; i < policy->naction; i++) {
                slope_out[i] = 0.0;
            }
        }
        return;
    }

    /* Lower boundary */
    if (lower == 0) {
        double dt = policy->times[upper] - policy->times[lower];
        for (int i = 0; i < policy->naction; i++) {
            int idx0 = i * policy->nspline + lower;
            int idx1 = i * policy->nspline + upper;
            slope_out[i] = (policy->parameters[idx1] - policy->parameters[idx0]) / dt;
        }
        return;
    }

    /* Internal interval */
    double dt0 = policy->times[upper] - policy->times[lower];
    double dt1 = policy->times[lower] - policy->times[lower - 1];
    for (int i = 0; i < policy->naction; i++) {
        int idx_prev = i * policy->nspline + lower - 1;
        int idx_curr = i * policy->nspline + lower;
        int idx_next = i * policy->nspline + upper;
        slope_out[i] = 0.5 * (policy->parameters[idx_next] - policy->parameters[idx_curr]) / dt0
                     + 0.5 * (policy->parameters[idx_curr] - policy->parameters[idx_prev]) / dt1;
    }
}

/* Policy creation */
Policy* policy_create(int naction, double horizon, double splinestep,
                      const char* interp, const double* limits) {
    Policy* policy = (Policy*)malloc(sizeof(Policy));
    if (!policy) return NULL;

    policy->naction = naction;
    policy->splinestep = splinestep;
    policy->horizon = horizon;
    policy->nspline = (int)(horizon / splinestep) + 1;

    /* Allocate parameters */
    policy->parameters = (double*)calloc(naction * policy->nspline, sizeof(double));
    if (!policy->parameters) {
        free(policy);
        return NULL;
    }

    /* Allocate times */
    policy->times = (double*)malloc(policy->nspline * sizeof(double));
    if (!policy->times) {
        free(policy->parameters);
        free(policy);
        return NULL;
    }

    /* Initialize times */
    for (int i = 0; i < policy->nspline; i++) {
        policy->times[i] = i * splinestep;
    }

    /* Set interpolation type */
    strncpy(policy->interp, interp ? interp : "zero", 15);
    policy->interp[15] = '\0';

    /* Set limits */
    if (limits) {
        policy->limits = (double*)malloc(naction * 2 * sizeof(double));
        if (!policy->limits) {
            free(policy->times);
            free(policy->parameters);
            free(policy);
            return NULL;
        }
        memcpy(policy->limits, limits, naction * 2 * sizeof(double));
    } else {
        policy->limits = NULL;
    }

    return policy;
}

/* Policy destruction */
void policy_destroy(Policy* policy) {
    if (!policy) return;
    free(policy->parameters);
    free(policy->times);
    if (policy->limits) free(policy->limits);
    free(policy);
}

/* Clamp action within limits */
void policy_clamp(const Policy* policy, const double* action_in, double* action_out) {
    if (policy->limits) {
        for (int i = 0; i < policy->naction; i++) {
            double val = action_in[i];
            double lower = policy->limits[i * 2];
            double upper = policy->limits[i * 2 + 1];
            action_out[i] = fmin(fmax(val, lower), upper);
        }
    } else {
        memcpy(action_out, action_in, policy->naction * sizeof(double));
    }
}

/* Get action from policy at time */
void policy_action(const Policy* policy, double time, double* action_out) {
    int lower, upper;
    find_interval(policy->times, policy->nspline, time, &lower, &upper);

    /* Boundary case */
    if (lower == upper) {
        for (int i = 0; i < policy->naction; i++) {
            action_out[i] = policy->parameters[i * policy->nspline + lower];
        }
        policy_clamp(policy, action_out, action_out);
        return;
    }

    /* Normalized time */
    double t = (time - policy->times[lower]) / (policy->times[upper] - policy->times[lower]);

    if (strcmp(policy->interp, "cubic") == 0) {
        /* Cubic interpolation */
        double t2 = t * t;
        double t3 = t2 * t;
        double c0 = 2.0 * t3 - 3.0 * t2 + 1.0;
        double c1 = (t3 - 2.0 * t2 + t) * (policy->times[upper] - policy->times[lower]);
        double c2 = -2.0 * t3 + 3.0 * t2;
        double c3 = (t3 - t2) * (policy->times[upper] - policy->times[lower]);

        double* m0 = (double*)malloc(policy->naction * sizeof(double));
        double* m1 = (double*)malloc(policy->naction * sizeof(double));
        compute_slope(policy, policy->times[lower], m0);
        compute_slope(policy, policy->times[upper], m1);

        for (int i = 0; i < policy->naction; i++) {
            int idx0 = i * policy->nspline + lower;
            int idx1 = i * policy->nspline + upper;
            action_out[i] = c0 * policy->parameters[idx0] + c1 * m0[i]
                          + c2 * policy->parameters[idx1] + c3 * m1[i];
        }

        free(m0);
        free(m1);
        policy_clamp(policy, action_out, action_out);

    } else if (strcmp(policy->interp, "linear") == 0) {
        /* Linear interpolation */
        for (int i = 0; i < policy->naction; i++) {
            int idx0 = i * policy->nspline + lower;
            int idx1 = i * policy->nspline + upper;
            action_out[i] = (1.0 - t) * policy->parameters[idx0]
                          + t * policy->parameters[idx1];
        }
        policy_clamp(policy, action_out, action_out);

    } else {  /* zero-order hold */
        for (int i = 0; i < policy->naction; i++) {
            action_out[i] = policy->parameters[i * policy->nspline + lower];
        }
        policy_clamp(policy, action_out, action_out);
    }
}

/* Resample policy starting from time */
void policy_resample(Policy* policy, double time) {
    double* new_times = (double*)malloc(policy->nspline * sizeof(double));
    double* new_parameters = (double*)malloc(policy->naction * policy->nspline * sizeof(double));
    double* action_temp = (double*)malloc(policy->naction * sizeof(double));

    for (int i = 0; i < policy->nspline; i++) {
        new_times[i] = i * policy->splinestep + time;
        policy_action(policy, new_times[i], action_temp);
        for (int j = 0; j < policy->naction; j++) {
            new_parameters[j * policy->nspline + i] = action_temp[j];
        }
    }

    memcpy(policy->times, new_times, policy->nspline * sizeof(double));
    memcpy(policy->parameters, new_parameters, policy->naction * policy->nspline * sizeof(double));

    free(new_times);
    free(new_parameters);
    free(action_temp);
}

/* Add noise to policy */
void policy_add_noise(Policy* policy, double scale) {
    for (int i = 0; i < policy->naction * policy->nspline; i++) {
        policy->parameters[i] += scale * randn();
    }

    /* Clamp all parameters */
    double* temp = (double*)malloc(policy->naction * sizeof(double));
    for (int j = 0; j < policy->nspline; j++) {
        for (int i = 0; i < policy->naction; i++) {
            temp[i] = policy->parameters[i * policy->nspline + j];
        }
        policy_clamp(policy, temp, temp);
        for (int i = 0; i < policy->naction; i++) {
            policy->parameters[i * policy->nspline + j] = temp[i];
        }
    }
    free(temp);
}

/* Create noisy copy of policy */
Policy* policy_noisy_copy(const Policy* policy, double scale) {
    Policy* new_policy = policy_create(policy->naction, policy->horizon,
                                       policy->splinestep, policy->interp,
                                       policy->limits);
    if (!new_policy) return NULL;

    memcpy(new_policy->parameters, policy->parameters,
           policy->naction * policy->nspline * sizeof(double));
    memcpy(new_policy->times, policy->times,
           policy->nspline * sizeof(double));

    policy_add_noise(new_policy, scale);

    return new_policy;
}

/* Rollout function */
double rollout(const double* qpos, const double* qvel, const double* act,
               double time, const double* mocap_pos, const double* mocap_quat,
               mjModel* model, mjData* data, RewardFunc reward,
               const Policy* policy, double horizon) {
    int steps = (int)(horizon / model->opt.timestep);

    /* Reset data */
    mj_resetData(model, data);

    /* Initialize state */
    mju_copy(data->qpos, qpos, model->nq);
    mju_copy(data->qvel, qvel, model->nv);
    mju_copy(data->act, act, model->na);
    data->time = time;

    if (model->nmocap > 0) {
        mju_copy(data->mocap_pos, mocap_pos, 3 * model->nmocap);
        mju_copy(data->mocap_quat, mocap_quat, 4 * model->nmocap);
    }

    /* Initialize reward */
    double total_reward = 0.0;

    /* Allocate action buffer */
    double* action_buffer = (double*)malloc(model->nu * sizeof(double));

    /* Simulate */
    for (int t = 0; t < steps; t++) {
        /* Get action from policy */
        policy_action(policy, data->time, action_buffer);
        mju_copy(data->ctrl, action_buffer, model->nu);

        /* Step dynamics */
        mj_step(model, data);
        double r = reward(model, data);
        total_reward += r;
    }

    /* Terminal reward */
    mju_zero(data->ctrl, model->nu);
    double r = reward(model, data);
    total_reward += r;

    free(action_buffer);

    /* Normalize by number of steps */
    total_reward = total_reward / (steps + 1);

    return total_reward;
}

/* Planner creation */
Planner* planner_create(mjModel* model, RewardFunc reward,
                        double horizon, double splinestep, double planstep,
                        int nsample, double noise_scale, int nimprove,
                        const char* interp, int use_limits, unsigned int seed) {
    Planner* planner = (Planner*)malloc(sizeof(Planner));
    if (!planner) return NULL;

    /* Copy model and modify timestep */
    planner->model = mj_copyModel(NULL, model);
    if (!planner->model) {
        free(planner);
        return NULL;
    }
    planner->model->opt.timestep = planstep;

    /* Create data */
    planner->data = mj_makeData(planner->model);
    if (!planner->data) {
        mj_deleteModel(planner->model);
        free(planner);
        return NULL;
    }

    planner->reward = reward;
    planner->horizon = horizon;
    planner->nsample = nsample;
    planner->noise_scale = noise_scale;
    planner->nimprove = nimprove;

    /* Create policy */
    double* limits = NULL;
    if (use_limits) {
        limits = planner->model->actuator_ctrlrange;
    }

    planner->policy = policy_create(planner->model->nu, horizon, splinestep,
                                    interp, limits);
    if (!planner->policy) {
        mj_deleteData(planner->data);
        mj_deleteModel(planner->model);
        free(planner);
        return NULL;
    }

    /* Seed deterministic internal random number generator */
    rng_seed(seed);

    return planner;
}

/* Planner destruction */
void planner_destroy(Planner* planner) {
    if (!planner) return;
    policy_destroy(planner->policy);
    mj_deleteData(planner->data);
    mj_deleteModel(planner->model);
    free(planner);
}

/* Get action from planner's policy */
void planner_action_from_policy(const Planner* planner, double time, double* action_out) {
    policy_action(planner->policy, time, action_out);
}

/* Improve policy via iterative sampling */
void planner_improve_policy(Planner* planner, const double* qpos, const double* qvel,
                            const double* act, double time, const double* mocap_pos,
                            const double* mocap_quat) {
    /* Resample policy */
    policy_resample(planner->policy, time);

    Policy* best_policy = planner->policy;
    double best_reward;

    for (int iter = 0; iter < planner->nimprove; iter++) {
        /* Evaluate nominal policy */
        best_reward = rollout(qpos, qvel, act, time, mocap_pos, mocap_quat,
                             planner->model, planner->data, planner->reward,
                             best_policy, planner->horizon);

        Policy* initial_policy = best_policy;

        /* Sample noisy policies */
        for (int sample = 0; sample < planner->nsample; sample++) {
            Policy* noisy_policy = policy_noisy_copy(initial_policy, planner->noise_scale);

            double noisy_result = rollout(qpos, qvel, act, time, mocap_pos, mocap_quat,
                                         planner->model, planner->data, planner->reward,
                                         noisy_policy, planner->horizon);

            /* Check if better */
            if (noisy_result > best_reward) {
                best_reward = noisy_result;
                /* Free old best if it's not the planner's original policy */
                if (best_policy != planner->policy && best_policy != initial_policy) {
                    policy_destroy(best_policy);
                }
                best_policy = noisy_policy;
            } else {
                policy_destroy(noisy_policy);
            }
        }

        /* Clean up initial policy if it's not the best and not the planner's original */
        if (initial_policy != best_policy && initial_policy != planner->policy) {
            policy_destroy(initial_policy);
        }
    }

    /* Update planner's policy */
    if (best_policy != planner->policy) {
        /* Copy best policy to planner's policy */
        memcpy(planner->policy->parameters, best_policy->parameters,
               planner->policy->naction * planner->policy->nspline * sizeof(double));
        memcpy(planner->policy->times, best_policy->times,
               planner->policy->nspline * sizeof(double));
        policy_destroy(best_policy);
    }
}
