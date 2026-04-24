#!/usr/bin/env python

"""CFFI build script for predictive_sampling_c"""

from cffi import FFI
import glob
import os
import subprocess
import shutil
import mujoco
import sys

ffibuilder = FFI()

# Read the header file
header_path = os.path.join(os.path.dirname(__file__), "predictive_sampling_c.h")
with open(header_path, 'r') as f:
    header_content = f.read()

# Extract declarations for cffi (remove include guards and includes)
lines = []
in_extern_c = False
for line in header_content.split('\n'):
    if line.strip().startswith('#'):
        continue
    if 'extern "C"' in line:
        in_extern_c = True
        continue
    if in_extern_c and '}' in line and 'extern' not in line:
        in_extern_c = False
        continue
    if line.strip() and not line.strip().startswith('/*') and not line.strip().startswith('*'):
        lines.append(line)

# Define the C declarations
ffibuilder.cdef("""
    /* Opaque structures */
    typedef struct mjModel_ mjModel;
    typedef struct mjData_ mjData;

    /* Policy structure */
    typedef struct {
        int naction;
        int nspline;
        double splinestep;
        double horizon;
        double* parameters;
        double* times;
        char interp[16];
        double* limits;
    } Policy;

    /* Reward function type - implemented in C */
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

    /* Reward functions */
    int unimal_walker_init(const mjModel* m, double velocity_goal,
                           double w_ctrl_penalty, double w_speed_error, double w_head_ground_penalty, double w_height,
                           int use_local_frame);
    double reward_unimal_walker(const mjModel* m, const mjData* d);
    int unimal_manipulation_init(const mjModel* m, double w_ctrl_penalty,
                                double w_push_reward, double w_contact_reward, double w_far_box_penalty, double w_head_ground_penalty, double w_height);
    double reward_unimal_manipulation(const mjModel* m, const mjData* d);
    int unimal_orientation_init(const mjModel* m, double w_ctrl_penalty,
                                double w_orientation_reward, double w_contact_reward,
                                double w_distance_penalty, double w_head_ground_penalty);
    double reward_unimal_orientation(const mjModel* m, const mjData* d);
    double reward_forward_velocity(const mjModel* m, const mjData* d);
    double reward_height(const mjModel* m, const mjData* d);
    double reward_control_cost(const mjModel* m, const mjData* d);
""")

# Get MuJoCo path from command line
def get_mujoco_path():
    """Get MuJoCo path from command line argument"""

    mujoco_path = os.path.dirname(mujoco.__file__)
    if not os.path.exists(mujoco_path):
        raise RuntimeError(f"Specified MuJoCo path does not exist: {mujoco_path}")

    # Validate the path has required files
    has_mujoco_h = (os.path.exists(os.path.join(mujoco_path, 'mujoco.h')) or
                    os.path.exists(os.path.join(mujoco_path, 'include', 'mujoco', 'mujoco.h')))

    if not has_mujoco_h:
        raise RuntimeError(
            f"Invalid MuJoCo path: {mujoco_path}\n"
            f"Could not find mujoco.h. Please provide the path to the MuJoCo installation.\n"
            f"This is typically the site-packages/mujoco directory where the Python package is installed."
        )

    return mujoco_path

mujoco_path = get_mujoco_path()
print(f"Using MuJoCo at: {mujoco_path}")

# Determine include and library paths
if os.path.exists(os.path.join(mujoco_path, 'include')):
    include_dirs = [os.path.join(mujoco_path, 'include')]
    # Check if lib subdirectory exists, otherwise use mujoco_path directly
    if os.path.exists(os.path.join(mujoco_path, 'lib')):
        lib_dirs = [os.path.join(mujoco_path, 'lib')]
    else:
        lib_dirs = [mujoco_path]
else:
    # Assume mujoco_path points to site-packages/mujoco
    # On macOS/Linux pip install, the dylib is directly in the package directory
    include_dirs = [mujoco_path]
    lib_dirs = [mujoco_path]  # Library is in the mujoco directory itself

# Find the actual mujoco library (handles versioned dylibs like libmujoco.3.3.7.dylib)
mujoco_lib_name = 'mujoco'
mujoco_lib_path = None
if sys.platform == 'darwin':
    dylibs = glob.glob(os.path.join(mujoco_path, 'libmujoco*.dylib'))
    if dylibs:
        # On macOS, link directly to the full path of the dylib
        mujoco_lib_path = dylibs[0]

# Add current directory for our header
c_dir = os.path.abspath(os.path.dirname(__file__))
include_dirs.insert(0, c_dir)

# Use source paths relative to cwd to avoid malformed object paths (e.g. ./home/...)
# in some distutils/cffi environments.
source_files_abs = [
    os.path.join(c_dir, "predictive_sampling_c.c"),
    os.path.join(c_dir, "rewards.c"),
]
source_files = [os.path.relpath(path, os.getcwd()) for path in source_files_abs]

# Prepare compiler and linker arguments
extra_compile_args = []
extra_link_args = []

if sys.platform != 'win32':
    extra_compile_args = ['-std=c99']

# Use system compiler to avoid conda's LTO issues
libraries = [mujoco_lib_name]
if sys.platform == 'darwin':
    os.environ['CC'] = '/usr/bin/gcc'
    # Add rpath so the library can be found at runtime
    extra_link_args = [f'-Wl,-rpath,{mujoco_path}']
    # If we have a versioned dylib, link to it directly via extra_link_args
    if mujoco_lib_path:
        extra_link_args.append(mujoco_lib_path)
        libraries = []  # Don't use -l flag
elif sys.platform.startswith('linux'):
    # On Linux, use -lmujoco with library dirs/rpath; this is generally
    # more robust than passing a versioned .so path directly.
    extra_link_args = [
        f'-Wl,-rpath,{mujoco_path}',
        f'-Wl,-rpath-link,{mujoco_path}',
    ]
    so_files = sorted(glob.glob(os.path.join(mujoco_path, 'libmujoco*.so*')))
    unversioned = os.path.join(mujoco_path, 'libmujoco.so')
    if not os.path.exists(unversioned) and so_files:
        # Some wheels ship only versioned files (e.g. libmujoco.so.3.3.7).
        # Create a local unversioned symlink so -lmujoco resolves reliably.
        local_unversioned = os.path.join(c_dir, 'libmujoco.so')
        try:
            if os.path.lexists(local_unversioned):
                os.remove(local_unversioned)
            os.symlink(so_files[0], local_unversioned)
            lib_dirs.insert(0, c_dir)
            extra_link_args.append(f'-Wl,-rpath,{c_dir}')
            print(f"Created MuJoCo symlink for linker: {local_unversioned} -> {so_files[0]}")
        except OSError as e:
            print(f"Warning: could not create MuJoCo symlink at {local_unversioned}: {e}")
            # Fall back to direct .so link if symlink creation fails.
            extra_link_args.append(so_files[0])
            libraries = []

    # Explicit system libs avoid toolchain-dependent unresolved references.
    # MuJoCo is a C++ library, so libstdc++ is required when linking via gcc.
    # Keep these even when we fall back to direct shared-library linking.
    if libraries:
        libraries.extend(['m', 'dl', 'pthread', 'stdc++'])
    else:
        extra_link_args.extend(['-lm', '-ldl', '-lpthread', '-lstdc++'])

ffibuilder.set_source(
    "asi.algos.c._predictive_sampling_c",
    """
    #include "predictive_sampling_c.h"
    #include "rewards.h"
    """,
    sources=source_files,
    include_dirs=include_dirs,
    library_dirs=lib_dirs,
    libraries=libraries,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

if __name__ == "__main__":
    c_dir = os.path.dirname(__file__)
    # Force clean rebuild to avoid stale/incompatible extension artifacts
    # being reused across images/platforms.
    stale_patterns = [
        os.path.join(c_dir, "_predictive_sampling_c*.so"),
        os.path.join(c_dir, "_predictive_sampling_c*.pyd"),
        os.path.join(c_dir, "_predictive_sampling_c.o"),
    ]
    for pattern in stale_patterns:
        for path in glob.glob(pattern):
            try:
                os.remove(path)
                print(f"Removed stale artifact: {path}")
            except OSError:
                pass

    for build_dir in [os.path.join(os.getcwd(), "build"), os.path.join(c_dir, "build")]:
        if os.path.isdir(build_dir):
            shutil.rmtree(build_dir, ignore_errors=True)
            print(f"Removed stale build dir: {build_dir}")

    # Just compile - cffi will handle paths correctly if run from project root
    print(f"Building from directory: '{os.getcwd()}'")
    ffibuilder.compile(verbose=True)

    # MuJoCo wheels on macOS often ship libmujoco with install name:
    # @rpath/mujoco.framework/Versions/A/libmujoco.X.Y.Z.dylib
    # Rewrite that dependency to the concrete dylib path so this extension
    # imports reliably under plain python/conda run.
    if sys.platform == "darwin" and mujoco_lib_path:
        built_exts = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "_predictive_sampling_c*.so")))
        if built_exts:
            target_ext = built_exts[-1]
            subprocess.run(
                [
                    "install_name_tool",
                    "-change",
                    "@rpath/mujoco.framework/Versions/A/" + os.path.basename(mujoco_lib_path),
                    mujoco_lib_path,
                    target_ext,
                ],
                check=True,
            )
            print(f"Patched MuJoCo dylib reference in: {target_ext}")
