"""Retract a dense pull field onto a topology-safe stationary-velocity path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter, map_coordinates


from .jacobian_utils import jacobian_determinant, jacobian_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", required=True)
    parser.add_argument("--moving", required=True)
    parser.add_argument("--moving_label", required=True)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--scaling_steps", type=int, default=6)
    parser.add_argument("--max_iterations", type=int, default=8)
    parser.add_argument("--detj_floor", type=float, default=0.01)
    parser.add_argument("--minimum_step", type=float, default=0.03125)
    return parser.parse_args()


def identity_grid(shape: tuple[int, int, int]) -> tuple[np.ndarray, ...]:
    return tuple(
        np.meshgrid(
            *(np.arange(size, dtype=np.float32) for size in shape),
            indexing="ij",
        )
    )


def sample_array(
    array: np.ndarray,
    displacement: np.ndarray,
    grid: tuple[np.ndarray, ...],
    *,
    order: int,
) -> np.ndarray:
    coordinates = np.stack(
        [grid[axis] + displacement[..., axis] for axis in range(3)], axis=0
    )
    return map_coordinates(
        array,
        coordinates,
        order=order,
        mode="nearest",
        prefilter=False,
    )


def compose_self(
    displacement: np.ndarray, grid: tuple[np.ndarray, ...]
) -> np.ndarray:
    sampled = np.stack(
        [
            sample_array(displacement[..., axis], displacement, grid, order=1)
            for axis in range(3)
        ],
        axis=-1,
    )
    return (displacement + sampled).astype(np.float32)


def exp_velocity(
    velocity: np.ndarray,
    grid: tuple[np.ndarray, ...],
    scaling_steps: int,
) -> np.ndarray:
    displacement = (velocity / float(2**scaling_steps)).astype(np.float32)
    for _ in range(scaling_steps):
        displacement = compose_self(displacement, grid)
    return displacement


def field_state(
    displacement: np.ndarray, target: np.ndarray, detj_floor: float = 0.01
) -> dict[str, float]:
    determinant = jacobian_determinant(displacement)
    folding, sigma_logj = jacobian_stats(displacement)
    return {
        "rmse_to_target": float(np.sqrt(np.mean((displacement - target) ** 2))),
        "folding_percent": float(100.0 * folding),
        "sigma_logj": float(sigma_logj),
        "minimum_detj": float(determinant.min()),
        "detj_floor_violation_percent": float(
            100.0 * np.mean(determinant < detj_floor)
        ),
    }


def save_stage(
    directory: Path,
    iteration: int,
    velocity: np.ndarray,
    displacement: np.ndarray,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / f"iteration_{iteration:02d}_velocity.npy", velocity)
    np.save(directory / f"iteration_{iteration:02d}_displacement.npy", displacement)


def project_field(
    target: np.ndarray,
    *,
    scaling_steps: int,
    max_iterations: int,
    detj_floor: float,
    minimum_step: float,
    intermediate_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    grid = identity_grid(target.shape[:3])
    velocity = target.astype(np.float32, copy=True)
    current = exp_velocity(velocity, grid, scaling_steps)
    initial_state = field_state(current, target, detj_floor)
    initialization_trials = [
        {"strategy": "raw_target_velocity", **initial_state}
    ]
    if initial_state["minimum_detj"] < detj_floor:
        for sigma in [0.5, 0.75, 1.0, 1.5]:
            proposed_velocity = np.stack(
                [gaussian_filter(target[..., axis], sigma) for axis in range(3)],
                axis=-1,
            ).astype(np.float32)
            proposed_displacement = exp_velocity(
                proposed_velocity, grid, scaling_steps
            )
            proposed_state = field_state(
                proposed_displacement, target, detj_floor
            )
            initialization_trials.append(
                {
                    "strategy": "gaussian_velocity_fallback",
                    "sigma": sigma,
                    **proposed_state,
                }
            )
            if proposed_state["minimum_detj"] >= detj_floor:
                velocity = proposed_velocity
                current = proposed_displacement
                initial_state = proposed_state
                break

    initial_accepted = initial_state["minimum_detj"] >= detj_floor
    history = [
        {
            "iteration": 0,
            "accepted": initial_accepted,
            **initial_state,
            "initialization_trials": initialization_trials,
            "trials": [],
        }
    ]
    save_stage(intermediate_dir, 0, velocity, current)
    if not initial_accepted:
        history[0]["stop_reason"] = "initialization_fallbacks_exhausted"
        return velocity, current, history

    for iteration in range(1, max_iterations + 1):
        residual = target - current
        baseline_rmse = history[-1]["rmse_to_target"]
        step = 1.0
        trials = []
        accepted = None
        while step + 1e-12 >= minimum_step:
            proposed_velocity = (velocity + step * residual).astype(np.float32)
            proposed_displacement = exp_velocity(
                proposed_velocity, grid, scaling_steps
            )
            state = field_state(proposed_displacement, target, detj_floor)
            trials.append({"step": step, **state})
            if (
                state["minimum_detj"] >= detj_floor
                and state["rmse_to_target"] < baseline_rmse - 1e-6
            ):
                accepted = (proposed_velocity, proposed_displacement, state, step)
                break
            step *= 0.5

        if accepted is None:
            history.append(
                {
                    "iteration": iteration,
                    "accepted": False,
                    "stop_reason": "backtracking_exhausted",
                    "trials": trials,
                }
            )
            break
        velocity, current, state, step = accepted
        history.append(
            {
                "iteration": iteration,
                "accepted": True,
                "accepted_step": step,
                **state,
                "trials": trials,
            }
        )
        save_stage(intermediate_dir, iteration, velocity, current)
    return velocity, current, history


def write_image(array: np.ndarray, reference: sitk.Image, path: Path) -> None:
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path))


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = np.load(input_dir / "composed_displacement.npy").astype(np.float32)
    velocity, displacement, history = project_field(
        target,
        scaling_steps=args.scaling_steps,
        max_iterations=args.max_iterations,
        detj_floor=args.detj_floor,
        minimum_step=args.minimum_step,
        intermediate_dir=out_dir / "intermediates",
    )

    fixed_image = sitk.ReadImage(args.fixed, sitk.sitkFloat32)
    moving_image = sitk.Resample(
        sitk.ReadImage(args.moving, sitk.sitkFloat32),
        fixed_image,
        sitk.Transform(),
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )
    moving_label = sitk.Resample(
        sitk.ReadImage(args.moving_label),
        fixed_image,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkInt32,
    )
    moving_array = sitk.GetArrayFromImage(moving_image)
    moving_label_array = sitk.GetArrayFromImage(moving_label)
    grid = identity_grid(displacement.shape[:3])
    warped_image = sample_array(moving_array, displacement, grid, order=1)
    warped_label = sample_array(moving_label_array, displacement, grid, order=0)

    np.save(out_dir / "stationary_velocity.npy", velocity)
    np.save(out_dir / "composed_displacement.npy", displacement)
    write_image(
        warped_image.astype(np.float32),
        fixed_image,
        out_dir / "moving_warped_to_fixed.nii.gz",
    )
    write_image(
        warped_label.astype(np.int32),
        fixed_image,
        out_dir / "moving_label_warped_to_fixed.nii.gz",
    )
    determinant = jacobian_determinant(displacement)
    write_image(
        determinant.astype(np.float32), fixed_image, out_dir / "jacobian.nii.gz"
    )
    debug = {
        "args": vars(args),
        "algorithm": (
            "stationary-velocity exponential with topology-constrained "
            "backtracking retraction toward the input pull field"
        ),
        "labels_used_for_projection": False,
        "input_state": field_state(target, target, args.detj_floor),
        "final_state": field_state(displacement, target, args.detj_floor),
        "history": history,
    }
    (out_dir / "debug.json").write_text(
        json.dumps(debug, indent=2), encoding="utf-8"
    )
    print(json.dumps(debug, indent=2))


if __name__ == "__main__":
    main()
