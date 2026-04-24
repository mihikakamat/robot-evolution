#!/bin/bash
# TensorBoard launcher for RL Walk experiments
#
# This script launches TensorBoard to visualize all RL walk experiments
# including the rl5-1e-3-ctrl control run

echo "Starting TensorBoard for RL Walk experiments..."
echo "TensorBoard will be available at: http://localhost:6006"
echo ""

tensorboard \
  --logdir_spec=\
rl5-1e-3-ctrl:experiments/2026-01/20260118-rl5-1e-3-ctrl,\
rl6-1e-2-ctrl:experiments/2026-01/20260118-rl6-1e-2-ctrl,\
rl7-1e-1-ctrl:experiments/2026-01/20260118-rl7-1e-1-ctrl \
  --port=6006 \
  --reload_interval=30

# Alternative: Simple logdir pointing to parent (TensorBoard auto-discovers subdirs)
# tensorboard --logdir=experiments/2026-01 --logdir=results --port=6006
