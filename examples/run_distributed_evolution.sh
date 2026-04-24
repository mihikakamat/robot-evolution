#!/bin/bash
# Example script to run evolution with multi-GPU distributed training using torchrun
#
# Usage:
#   bash run_distributed_evolution.sh [num_gpus]
#
# Example for 4 GPUs:
#   bash run_distributed_evolution.sh 4

NUM_GPUS=${1:-4}

echo "Running distributed evolution with $NUM_GPUS GPUs"

# torchrun will set RANK, WORLD_SIZE, and other environment variables automatically
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=$NUM_GPUS \
    -m asi.evolution.evolution \
    Unimal-Walk \
    --use-gpu \
    --evo.init-population-size 576 \
    --evo.num-generations 20 \
    --evo.score-with rl \
    --out-dir /tmp/evolution_distributed_test

echo "Distributed evolution complete!"
