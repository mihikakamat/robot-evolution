# Evolution with Predictive Sampling

This document describes how to use the evolution system with parallelized evolution with predictive sampling used for evaluation.

## How It Works

### Initial Population Creation

- The initial population creation is divided equally among all parallel processes.
- 10x as many required designs are commissioned.
- Designs deemed too similar too each other are discarded.
- The final population is stored in the shared `out_dir/xml` directory

### Per-Generation Workflow

For each generation:

1. **Evaluate**: Designs are evaluated across n parallel processes with multiprocessing
3. **Shuffle and Group**: Designs are shuffled and grouped into random groups of 4
4. **Select**: The top design is added to a list of selected designs
5. **Reproduce**: The selected designs are cloned and mutated
6. **Repeat**: Children replace oldest members in the local population

## Usage

### Command Line 
in README.md