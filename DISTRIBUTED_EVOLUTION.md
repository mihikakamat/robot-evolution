# Distributed Evolution with Multi-GPU Support

This document describes how to use the evolution system with multi-GPU distributed training using `torch.distributed`.

## Overview

The evolution system now supports distributed training across multiple GPUs using PyTorch's distributed training utilities. This allows you to:

1. **Scale population evaluation**: Each GPU handles a subset of the population
2. **Efficient resource usage**: Distribute RL training across multiple GPUs
3. **Synchronized evolution**: All GPUs share morphologies between generations

## How It Works

### Initial Population Creation

- The initial population is divided equally among all GPUs
- Each GPU creates `init_population_size / world_size` morphologies
- Rank 0 performs deduplication across all morphologies after creation
- The final population is stored in the shared `out_dir/xml` directory

### Per-Generation Workflow

For each generation:

1. **Gather**: All morphologies from all GPUs are gathered to rank 0 using `torch.distributed.all_gather_object`
2. **Shuffle**: Rank 0 shuffles the complete population using its RNG
3. **Broadcast**: Rank 0 creates slices and broadcasts them to all ranks using `torch.distributed.broadcast_object_list`
4. **Evaluate**: Each GPU evaluates its local slice using its assigned GPU device
5. **Reproduce**: Each GPU creates children from its best performers
6. **Repeat**: Children replace oldest members in the local population

This approach is more efficient than having all ranks shuffle independently, as it ensures:
- Only rank 0 needs to handle the full population list
- No need for synchronized RNG seeds across ranks
- Reduced memory usage on non-rank-0 processes

### GPU Assignment

- Each rank is assigned to GPU `cuda:rank`
- For 4 GPUs: Rank 0 → `cuda:0`, Rank 1 → `cuda:1`, etc.
- Each GPU runs RL training independently on its morphologies

## Usage

### Command Line with torchrun

```bash
# Run with 4 GPUs
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=4 \
    -m asi.evolution.evolution \
    Unimal-Walk \
    --use-gpu \
    --evo.init-population-size 576 \
    --evo.num-generations 20 \
    --evo.score-with rl \
    --out-dir /tmp/evolution_distributed
```

### Using the Example Script

```bash
# Run with 4 GPUs (default)
bash examples/run_distributed_evolution.sh

# Run with 8 GPUs
bash examples/run_distributed_evolution.sh 8
```

### Parameters

- `--nproc_per_node`: Number of GPUs to use (world size)
- `--use-gpu`: Enable GPU training
- `--evo.init-population-size`: Total population size across all GPUs
- `--evo.num-generations`: Number of evolution generations
- `--evo.score-with`: Use "rl" for RL training, "ps" for policy search

## Implementation Details

### New Files

1. **`asi/evolution/distributed.py`**: Utilities for distributed operations
   - `setup_distributed()`: Initialize distributed process group
   - `get_rank()`, `get_world_size()`: Query distributed state
   - `all_gather_uids()`: Gather UIDs from all processes to rank 0
   - `broadcast_shuffle_and_slice()`: Rank 0 shuffles and broadcasts slices to all ranks
   - `get_local_population_size()`: Calculate per-GPU population size

### Modified Files

1. **`asi/evolution/evolution.py`**:
   - Initialize distributed environment
   - Divide initial population by world size
   - Gather/shuffle/slice morphologies each generation
   - Cleanup distributed environment on exit

2. **`asi/evolution/evo_utils.py`**:
   - `create_init_unimals()`: Divide creation across GPUs
   - Add rank-based ID offsets to ensure unique morphology IDs
   - Barrier synchronization for deduplication

3. **`asi/evolution/selection.py`**:
   - `grouped_rank_and_select_rl()`: Assign GPU based on rank
   - Update logger to only write from rank 0
   - Support `None` log parameter for non-rank-0 processes

## Requirements

- PyTorch with distributed support
- Multiple CUDA-capable GPUs
- Shared filesystem accessible by all processes (for morphology XMLs)

## Logging and Output

- Only rank 0 writes to the CSV log
- All ranks write morphology files to the shared `out_dir` directory
- Progress bars and print statements are limited to rank 0 to reduce clutter

## Non-Distributed Mode

The code is backward compatible. If you run without `torchrun`, it will:
- Detect that distributed is not initialized
- Fall back to single-GPU or CPU mode
- Behave exactly as before

## Troubleshooting

### Common Issues

1. **"Address already in use"**: Another distributed process is running. Kill it or change the port.
2. **"NCCL timeout"**: Check that all GPUs can communicate. May need to increase timeout.
3. **Hanging at barrier**: One process crashed. Check logs from all ranks.

### Debug Mode

Set environment variables for verbose logging:
```bash
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export NCCL_DEBUG=INFO
```

## Performance Considerations

- **Population size**: Should be divisible by number of GPUs for balanced load
- **RL training**: The bottleneck is typically RL training time per morphology
- **I/O overhead**: Shared filesystem must handle concurrent XML file access
- **Memory**: Each GPU needs enough memory for its RL environments

## Example Configuration

For 4 GPUs with 2048 environments per GPU:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=4 \
    -m asi.evolution.evolution Unimal-Walk \
    --use-gpu \
    --evo.init-population-size 576 \
    --evo.num-participants 4 \
    --evo.num-processes 2048 \
    --evo.num-generations 50 \
    --evo.score-with rl \
    --rl.num-envs 2048 \
    --out-dir results/distributed_evolution
```

This will:
- Create 576 initial morphologies (144 per GPU)
- Run 50 generations
- Each GPU evaluates ~144 morphologies per generation
- Each morphology trains with 2048 parallel environments
