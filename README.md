# ASI

## Setup

```
conda create -n asi python=3.11
conda activate asi
conda install conda-forge::ffmpeg
pip intall -e .
```

```
git clone https://github.com/mihikakamat/mujoco_warp
pip install -e .
```

## Example Notebook

Use the kernel from the `asi` conda env, and click run-all in `examples/20251126.ipynb`.
Drag and drop `tmp/model.xml` into the Mujoco mac app (not mjpc).

## Useful bash commands

Sweep scores with PS for example ant task
```
for x in `seq 20`; do python asi/atomic/solve_atomic.py Unimal-Walk --ps.model-path "/Users/mk/DEV/src/mine/asi/assets/unimal/task.xml" --ps.replan-interval 32 --ps.backend c --ps.planner.horizon 0.8 --ps.seed "$x" --ps.episode-length-s 15 --output-path "tmp/ant/$x"; done
```

Evaluate with PS for example manipulation task
```
mjpython asi/atomic/solve_atomic.py Unimal-Manipulation   --ps.model-path "assets/manipulation_task_xmls/assets/manipulation/49/best/0-0-15-25-02-22-41/task.xml"   --ps.backend c   --ps.terrain flat   --ps.replan-interval 32   --ps.episode-length-s 15   --ps.viewer  --ps.seed 1
```

## Evolution commands

Flat
```
python -m robot-evolution.evolution.evolution Unimal-Walk  --dangerously-allow-the-folder-to-be-overwritten --evo.num-processes 32 --evo.num-generations 50 --evo.score-with ps --ps.terrain flat --ps.backend c --out-dir /home/robot-evolution/experiments/ps-evolution-flat --rng-seed 1 --task.w-head-ground-penalty 0
```

Rough
```
python -m robot-evolution.evolution.evolution Unimal-Walk  --dangerously-allow-the-folder-to-be-overwritten --evo.num-processes 32 --evo.num-generations 50 --evo.score-with ps --ps.terrain rough --ps.backend c --task.w-height 0.2 --out-dir /home/robot-evolution/experiments/ps-evolution-rough --rng-seed 1 
```

Manipulation
```
python -m robot-evolution.evolution.evolution Unimal-Manipulation --dangerously-allow-the-folder-to-be-overwritten --evo.num-processes 32 --evo.num-generations 50 --evo.score-with ps --ps.terrain flat --ps.backend c --task.w-height 0.2 --out-dir /home/robot-evolution/experiments/ps-evolution-manipulation --rng-seed 1 
```

Orientation
```
python -m robot-evolution.evolution.evolution Unimal-Orientation --dangerously-allow-the-folder-to-be-overwritten --evo.num-processes 32 --evo.num-generations 50 --evo.score-with ps --ps.terrain flat --ps.backend c --task.w-height 0.2 --out-dir /home/robot-evolution/experiments/2026-02/16/ps-evolution-orientation-1-final-1 --rng-seed 1
```
