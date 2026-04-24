#!/usr/bin/env python3
"""Run manipulation score rollouts and evaluate final/initial distance ratio threshold.

For each design under results/2026-02/24/manipulation/*/* containing
(config.json, model_*.pt), this script runs Y trials with different seeds
(to randomize goal placement), computes ratio = final_distance / initial_distance,
and checks ratio < X.
"""

from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, get_type_hints

import attrs
import mujoco
import pandas as pd
import torch
import tyro
from tqdm import tqdm

from asi.atomic.unimal_manipulation import (
    UnimalManipulationTaskSettings,
    UnimalManipulationVecEnv,
)
from asi.atomic.solve_rl import RLSettings
from asi.utils.video_writer import FFmpegVideoWriter
from rsl_rl.utils import resolve_callable


@attrs.define(frozen=True)
class RatioEvalSettings:
    results_dir: Path = Path("results/2026-02/24/manipulation")
    ratio_threshold_x: float = 0.5
    num_trials_y: int = 5
    nsteps: int = 7500
    base_seed: int = 42
    device: str = "cuda"
    num_envs: int = 1
    output_csv: Path = Path("results/2026-02/24/manipulation_ratio_eval.csv")
    # Number of worker processes; 1 disables multiprocessing.
    num_workers: int = max(1, (os.cpu_count() or 2) // 2)
    show_progress: bool = True
    record_video: bool = False
    video_dir: Path = Path("results/2026-02/24/manipulation_videos")
    # 0 => use simulation Hz (capture every sim step, max smoothness).
    video_fps: int = 0
    # Match last-frame rendering resolution profile (4K UHD).
    video_width: int = 3840
    video_height: int = 2160
    video_bitrate: str = "120M"
    video_codec: str = "libx264"
    video_camera: str | None = None


def nested_attrs_load(data: dict[str, Any], cls: type):
    resolved: dict[str, Any] = {}
    hints = get_type_hints(cls)
    for key, value in data.items():
        attr_type = hints[key]
        if isinstance(value, dict) and attrs.has(attr_type):
            resolved[key] = nested_attrs_load(value, attr_type)
        elif attr_type in [Path, float, int, list, tuple, str]:
            resolved[key] = attr_type(value)
        else:
            resolved[key] = value
    return cls(**resolved)


def find_designs(results_dir: Path) -> list[tuple[int, str, Path, Path]]:
    """Return (morphology_id, category, config_path, checkpoint_path)."""
    designs: list[tuple[int, str, Path, Path]] = []
    seen: set[tuple[int, str, str]] = set()
    for morph_dir in sorted(results_dir.glob("*")):
        if not morph_dir.is_dir():
            continue
        try:
            morphology_id = int(morph_dir.name)
        except ValueError:
            continue

        # Support direct morphology checkpoint layout:
        # results/.../{morphology}/config.json + model_*.pt
        root_cfg = morph_dir / "config.json"
        root_ckpts = sorted(morph_dir.glob("model_*.pt"))
        if root_cfg.exists() and root_ckpts:
            key = (morphology_id, "root", str(root_ckpts[0]))
            if key not in seen:
                designs.append((morphology_id, "root", root_cfg, root_ckpts[0]))
                seen.add(key)

        for cat_dir in sorted(morph_dir.glob("*")):
            if not cat_dir.is_dir():
                continue
            config_path = cat_dir / "config.json"
            if not config_path.exists():
                continue
            ckpts = sorted(cat_dir.glob("model_*.pt"))
            if not ckpts:
                continue
            key = (morphology_id, cat_dir.name, str(ckpts[0]))
            if key not in seen:
                designs.append((morphology_id, cat_dir.name, config_path, ckpts[0]))
                seen.add(key)
    return designs


def run_single_trial(
    config_path: Path,
    checkpoint_path: Path,
    morphology_id: int,
    category: str,
    trial: int,
    seed: int,
    nsteps: int,
    device: str,
    num_envs: int,
    record_video: bool,
    video_dir: Path,
    video_fps: int,
    video_width: int,
    video_height: int,
    video_bitrate: str,
    video_codec: str,
    video_camera: str | None,
) -> tuple[float, float, float, str | None]:
    """Run one rollout and return (mean_reward, initial_distance, final_distance, min_distance, video_path)."""
    with config_path.open("r") as f:
        data = json.load(f)

    task_info = data.get("task", {}).get("info_str")
    if task_info != "Unimal-Manipulation":
        raise RuntimeError(
            f"Expected Unimal-Manipulation task, got info_str={task_info!r} in {config_path}"
        )

    rl = nested_attrs_load(data["rl"], RLSettings)
    task = nested_attrs_load(data["task"], UnimalManipulationTaskSettings)
    task = task.for_morphology_scoring()

    # Ensure one uninterrupted rollout for ratio computation.
    # nsteps are control steps (each step advances timestep*spline_interval seconds).
    if nsteps >= rl.max_episode_length:
        required_episode_s = int(math.ceil((nsteps + 1) * rl.timestep * rl.spline_interval))
        rl = attrs.evolve(rl, episode_length_s=required_episode_s)

    # Seed controls goal randomization in UnimalManipulationVecEnv.
    rl = attrs.evolve(rl, runner=attrs.evolve(rl.runner, seed=seed))

    env = UnimalManipulationVecEnv(
        num_envs=num_envs,
        model_path=rl.model_path,
        max_episode_length=rl.max_episode_length,
        runner_cfg=rl.runner,
        task_cfg=task,
        device=device,
        timestep=rl.timestep,
        spline_interp=rl.spline_interp,
        spline_interval=rl.spline_interval,
        use_warp=False,
    )

    checkpoint_state = torch.load(checkpoint_path, map_location=device)
    policy_cfg = env.cfg["policy"].copy()
    obs = env.get_observations()
    actor_critic_class = resolve_callable(policy_cfg.pop("class_name"))
    actor_critic = actor_critic_class(
        obs, env.cfg["obs_groups"], env.num_actions, **policy_cfg
    ).to(device)
    actor_critic.load_state_dict(checkpoint_state["model_state_dict"])

    sim_hz = round(1 / rl.timestep)
    effective_video_fps = sim_hz if video_fps <= 0 else min(video_fps, sim_hz)
    frame_interval = max(1, sim_hz // max(1, effective_video_fps))
    writer = None
    renderer = None
    video_path: Path | None = None
    if record_video:
        video_dir.mkdir(parents=True, exist_ok=True)
        video_name = (
            f"m{morphology_id}_{category}_trial{trial}_seed{seed}_"
            f"nsteps{nsteps}.mp4"
        )
        video_path = video_dir / video_name
        renderer = mujoco.Renderer(
            env.mjm, height=video_height, width=video_width
        )
        writer = FFmpegVideoWriter(
            video_path,
            width=video_width,
            height=video_height,
            fps=effective_video_fps,
            codec=video_codec,
            bitrate=video_bitrate,
        )
        if video_camera is None:
            renderer.update_scene(env.mjd)
        else:
            renderer.update_scene(env.mjd, camera=video_camera)
        writer.write_frame(renderer.render())

    box_pos0 = env.read_sensor("box_pos")
    goal_pos0 = env.read_sensor("goal_pos")
    initial_distance = torch.norm((box_pos0 - goal_pos0)[:, :2], dim=1).mean().item()
    min_distance = initial_distance

    total_reward = 0.0
    obs = env.get_observations()
    try:
        with torch.no_grad():
            for step in range(nsteps):
                action = actor_critic.act_inference(obs)
                # Manual rollout without auto-reset to keep one continuous trajectory.
                for substep in range(env.spline_interval):
                    if env.spline_interp == "linear":
                        t = (substep + 1) / env.spline_interval
                        u = env.last_actions_buf * (1 - t) + action * t
                    else:
                        u = action
                    u = env.clamp(u)
                    env.substep(u)

                obs = env.get_observations()
                rews = env.get_reward()
                total_reward += rews.mean().item()
                box_pos_t = env.read_sensor("box_pos")
                goal_pos_t = env.read_sensor("goal_pos")
                d_t = torch.norm((box_pos_t - goal_pos_t)[:, :2], dim=1).mean().item()
                if d_t < min_distance:
                    min_distance = d_t
                env.last_actions_buf[:] = action
                if writer is not None and renderer is not None and ((step + 1) % frame_interval == 0):
                    if video_camera is None:
                        renderer.update_scene(env.mjd)
                    else:
                        renderer.update_scene(env.mjd, camera=video_camera)
                    writer.write_frame(renderer.render())
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    box_posf = env.read_sensor("box_pos")
    goal_posf = env.read_sensor("goal_pos")
    final_distance = torch.norm((box_posf - goal_posf)[:, :2], dim=1).mean().item()

    return total_reward / nsteps, initial_distance, final_distance, min_distance, (str(video_path) if video_path else None)


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    morphology_id = int(job["morphology_id"])
    category = str(job["category"])
    config_path = Path(job["config_path"])
    checkpoint_path = Path(job["checkpoint_path"])
    trial = int(job["trial"])
    seed = int(job["seed"])
    ratio_threshold_x = float(job["ratio_threshold_x"])
    try:
        # Read XML/model path from saved RL config for CSV output.
        with Path(job["config_path"]).open("r") as f:
            cfg_data = json.load(f)
        xml_path = str(cfg_data["rl"]["model_path"])

        mean_reward, initial_distance, final_distance, min_distance, video_path = run_single_trial(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            morphology_id=morphology_id,
            category=category,
            trial=trial,
            seed=seed,
            nsteps=int(job["nsteps"]),
            device=str(job["device"]),
            num_envs=int(job["num_envs"]),
            record_video=bool(job["record_video"]),
            video_dir=Path(job["video_dir"]),
            video_fps=int(job["video_fps"]),
            video_width=int(job["video_width"]),
            video_height=int(job["video_height"]),
            video_bitrate=str(job["video_bitrate"]),
            video_codec=str(job["video_codec"]),
            video_camera=job["video_camera"],
        )
        ratio = final_distance / max(initial_distance, 1e-8)
        min_ratio = min_distance / max(initial_distance, 1e-8)
        passed = ratio < ratio_threshold_x
        return {
            "Unimal-ID": morphology_id,
            "XML_Path": xml_path,
            "Trial": trial + 1,
            "Success": int(passed),
            "morphology": morphology_id,
            "category": category,
            "seed": seed,
            "trial": trial,
            "checkpoint": str(checkpoint_path),
            "mean_reward": mean_reward,
            "initial_distance": initial_distance,
            "final_distance": final_distance,
            "min_distance": min_distance,
            "ratio_final_over_initial": ratio,
            "min_ratio": min_ratio,
            "threshold_x": ratio_threshold_x,
            "pass": passed,
            "video_path": video_path,
        }
    except Exception as exc:
        return {
            "Unimal-ID": morphology_id,
            "XML_Path": "",
            "Trial": trial + 1,
            "Success": 0,
            "morphology": morphology_id,
            "category": category,
            "seed": seed,
            "trial": trial,
            "checkpoint": str(checkpoint_path),
            "error": str(exc),
            "pass": False,
        }


def main() -> None:
    s = tyro.cli(RatioEvalSettings)
    effective_num_workers = s.num_workers

    designs = find_designs(s.results_dir)
    if not designs:
        raise RuntimeError(f"No designs found under: {s.results_dir}")

    if s.record_video and s.num_workers > 1:
        print(
            "Video rendering with MuJoCo is unstable under multiprocessing in this setup; "
            "forcing --num-workers=1 while recording videos."
        )
        effective_num_workers = 1

    rows: list[dict[str, Any]] = []
    print(f"Found {len(designs)} design checkpoints")
    print(f"Using {effective_num_workers} worker process(es)")

    jobs: list[dict[str, Any]] = []
    for morphology_id, category, config_path, ckpt_path in designs:
        for trial in range(s.num_trials_y):
            jobs.append(
                {
                    "morphology_id": morphology_id,
                    "category": category,
                    "config_path": config_path,
                    "checkpoint_path": ckpt_path,
                    "trial": trial,
                    "seed": s.base_seed + trial,
                    "ratio_threshold_x": s.ratio_threshold_x,
                    "nsteps": s.nsteps,
                    "device": s.device,
                    "num_envs": s.num_envs,
                    "record_video": s.record_video,
                    "video_dir": s.video_dir,
                    "video_fps": s.video_fps,
                    "video_width": s.video_width,
                    "video_height": s.video_height,
                    "video_bitrate": s.video_bitrate,
                    "video_codec": s.video_codec,
                    "video_camera": s.video_camera,
                }
            )

    if effective_num_workers <= 1:
        for job in tqdm(
            jobs,
            desc="Trials",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=True,
            disable=not s.show_progress,
        ):
            rows.append(run_job(job))
    else:
        with ProcessPoolExecutor(max_workers=effective_num_workers) as ex:
            futures = [ex.submit(run_job, job) for job in jobs]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Trials",
                file=sys.stdout,
                dynamic_ncols=True,
                leave=True,
                disable=not s.show_progress,
            ):
                rows.append(fut.result())

    df = pd.DataFrame(rows)
    s.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_cols = ["Unimal-ID", "XML_Path", "Trial", "Success"]
    df[out_cols].to_csv(s.output_csv, index=False)

    valid = df[df.get("error").isna()] if "error" in df.columns else df
    total = len(valid)
    passed = int(valid["Success"].sum()) if total else 0
    rate = passed / total if total else 0.0

    print("\nRatio evaluation complete")
    print(f"  Threshold X: {s.ratio_threshold_x}")
    print(f"  Trials per design Y: {s.num_trials_y}")
    print(f"  Valid trials: {total}")
    print(f"  Pass count: {passed}")
    print(f"  Pass rate: {100.0 * rate:.1f}%")
    print(f"  CSV: {s.output_csv}")


if __name__ == "__main__":
    main()
