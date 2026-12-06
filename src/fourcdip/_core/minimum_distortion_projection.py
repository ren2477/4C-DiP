"""Minimum-distortion free-vector projection under the 10-stencil certificate."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.ndimage import binary_dilation



from .digital_certificate_polish import (
    torch_digital_determinants,
)
from .digital_certificate_repair import (
    DIGITAL_KEYS,
    digital_certificate,
)
from .log_domain_retraction import (
    identity_grid,
    sample_array,
    write_image,
)
from .jacobian_utils import jacobian_determinant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", required=True)
    parser.add_argument("--moving", required=True)
    parser.add_argument("--moving_label", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--feasible_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--detj_floor", type=float, default=0.01)
    parser.add_argument("--search_margin", type=float, default=0.002)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--learning_rate", type=float, default=0.02)
    parser.add_argument("--barrier_weight", type=float, default=2500.0)
    parser.add_argument("--smooth_weight", type=float, default=0.04)
    parser.add_argument("--support_dilation", type=int, default=2)
    parser.add_argument("--active_threshold", type=float, default=1e-4)
    parser.add_argument("--evaluation_interval", type=int, default=5)
    return parser.parse_args()


def correction_smoothness(correction: torch.Tensor) -> torch.Tensor:
    result = torch.zeros((), device=correction.device)
    for axis in range(2, 5):
        first = [slice(None)] * 5
        second = [slice(None)] * 5
        first[axis] = slice(1, None)
        second[axis] = slice(None, -1)
        result = result + (
            correction[tuple(first)] - correction[tuple(second)]
        ).square().mean()
    return result


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    target_dir = Path(args.target_dir)
    feasible_dir = Path(args.feasible_dir)
    target = np.load(target_dir / "composed_displacement.npy").astype(np.float32)
    feasible = np.load(feasible_dir / "composed_displacement.npy").astype(np.float32)
    initial_state, initial_violating, _ = digital_certificate(
        feasible, args.detj_floor, device="cpu"
    )
    if np.any(initial_violating):
        raise RuntimeError("The initialization must be CPU-certified")

    _, target_violating, _ = digital_certificate(target, args.detj_floor, device="cpu")
    correction_initial = feasible - target
    changed = np.linalg.norm(correction_initial, axis=-1) > args.active_threshold
    support = binary_dilation(
        target_violating | changed, iterations=args.support_dilation
    )
    device = torch.device("cuda")
    target_t = torch.from_numpy(target).permute(3, 0, 1, 2)[None].to(device)
    support_t = torch.from_numpy(support)[None, None].to(device)
    correction = torch.nn.Parameter(
        torch.from_numpy(correction_initial).permute(3, 0, 1, 2)[None].to(device)
    )
    optimizer = torch.optim.Adam([correction], lr=args.learning_rate)

    best = feasible.copy()
    best_iteration = 0
    best_rmse = float(np.sqrt(np.mean(np.square(correction_initial))))
    history = []
    started = time.perf_counter()
    for iteration in range(1, args.iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        bounded = correction * support_t
        field = target_t + bounded
        determinants = torch_digital_determinants(field)
        barrier = torch.zeros((), device=device)
        active_constraints = 0
        minimum = torch.tensor(float("inf"), device=device)
        for key in DIGITAL_KEYS:
            value = determinants[key]
            violation = torch.relu(args.detj_floor + args.search_margin - value)
            barrier = barrier + violation.square().mean()
            active_constraints += int((violation.detach() > 0).sum().cpu())
            minimum = torch.minimum(minimum, value.min())
        fidelity = bounded.square().mean()
        smoothness = correction_smoothness(bounded)
        loss = (
            fidelity
            + args.smooth_weight * smoothness
            + args.barrier_weight * barrier
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([correction], 5.0)
        optimizer.step()
        with torch.no_grad():
            correction.masked_fill_(~support_t, 0.0)

        record = {
            "iteration": iteration,
            "loss": float(loss.detach().cpu()),
            "fidelity_mse": float(fidelity.detach().cpu()),
            "smoothness": float(smoothness.detach().cpu()),
            "barrier": float(barrier.detach().cpu()),
            "gpu_minimum_detj": float(minimum.detach().cpu()),
            "active_constraints": active_constraints,
        }
        if iteration % args.evaluation_interval == 0 or iteration == args.iterations:
            candidate_correction = (
                (correction * support_t)[0]
                .detach()
                .permute(1, 2, 3, 0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            candidate = target + candidate_correction
            state, violating, _ = digital_certificate(
                candidate, args.detj_floor, device="cpu"
            )
            rmse = float(np.sqrt(np.mean(np.square(candidate_correction))))
            record.update(
                {
                    "cpu_certified": not bool(np.any(violating)),
                    "cpu_minimum_detj": state["minimum_detj_10stencil"],
                    "rmse_to_target": rmse,
                    "changed_fraction": float(
                        np.mean(
                            np.linalg.norm(candidate_correction, axis=-1)
                            > args.active_threshold
                        )
                    ),
                }
            )
            if not np.any(violating) and rmse < best_rmse:
                best = candidate
                best_rmse = rmse
                best_iteration = iteration
        history.append(record)

    runtime = time.perf_counter() - started
    final_state, final_violating, digital_minimum = digital_certificate(
        best, args.detj_floor, device="cpu"
    )
    if np.any(final_violating):
        raise RuntimeError("The stored optimum lost certification")
    best_correction = best - target
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "composed_displacement.npy", best)
    np.save(out_dir / "correction.npy", best_correction)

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
    grid = identity_grid(best.shape[:3])
    warped = sample_array(sitk.GetArrayFromImage(moving_image), best, grid, order=1)
    warped_label = sample_array(
        sitk.GetArrayFromImage(moving_label), best, grid, order=0
    )
    write_image(warped.astype(np.float32), fixed_image, out_dir / "moving_warped_to_fixed.nii.gz")
    write_image(
        warped_label.astype(np.int32),
        fixed_image,
        out_dir / "moving_label_warped_to_fixed.nii.gz",
    )
    write_image(
        digital_minimum.astype(np.float32),
        fixed_image,
        out_dir / "digital_minimum_detj_10stencil.nii.gz",
    )
    write_image(
        jacobian_determinant(best).astype(np.float32),
        fixed_image,
        out_dir / "jacobian.nii.gz",
    )
    debug = {
        "args": vars(args),
        "algorithm": "free-vector minimum-distortion projection with active 10-stencil constraints",
        "labels_used_for_projection": False,
        "support_fraction": float(support.mean()),
        "runtime_seconds": runtime,
        "best_iteration": best_iteration,
        "initial_state": initial_state,
        "final_state": final_state,
        "initial_rmse_to_target": float(
            np.sqrt(np.mean(np.square(correction_initial)))
        ),
        "final_rmse_to_target": best_rmse,
        "initial_changed_fraction": float(changed.mean()),
        "final_changed_fraction": float(
            np.mean(
                np.linalg.norm(best_correction, axis=-1) > args.active_threshold
            )
        ),
        "history": history,
    }
    (out_dir / "debug.json").write_text(json.dumps(debug, indent=2), encoding="utf-8")
    print(json.dumps(debug, indent=2), flush=True)


if __name__ == "__main__":
    main()
