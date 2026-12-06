"""Variationally reduce a certified repair while retaining its CPU certificate."""

# Digital-Jacobian stencil provenance: adapted from Digital Diffeomorphism
# by Yihao Liu, frozen at upstream commit
# da59e2dcdbc1024aa3161b4db18f071a0e6cb699 (GPL-3.0).
# The upstream implementation and author notices are retained in
# fourcdip._vendor.digital_diffeomorphism; see THIRD_PARTY_NOTICES.md.

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F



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
    parser.add_argument("--repair_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--detj_floor", type=float, default=0.01)
    parser.add_argument("--search_margin", type=float, default=1e-4)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--barrier_weight", type=float, default=1000.0)
    parser.add_argument("--evaluation_interval", type=int, default=5)
    parser.add_argument("--active_threshold", type=float, default=1e-4)
    parser.add_argument("--initial_slack", type=float, default=0.0)
    return parser.parse_args()


def _kernels(device: torch.device) -> dict[str, torch.Tensor]:
    kwargs = {"dtype": torch.float32, "device": device}
    kernels = {
        "D0x": torch.tensor([-0.5, 0.0, 0.5], **kwargs).view(1, 1, 3, 1, 1),
        "D+x": torch.tensor([0.0, -1.0, 1.0], **kwargs).view(1, 1, 3, 1, 1),
        "D-x": torch.tensor([-1.0, 1.0, 0.0], **kwargs).view(1, 1, 3, 1, 1),
        "D0y": torch.tensor([-0.5, 0.0, 0.5], **kwargs).view(1, 1, 1, 3, 1),
        "D+y": torch.tensor([0.0, -1.0, 1.0], **kwargs).view(1, 1, 1, 3, 1),
        "D-y": torch.tensor([-1.0, 1.0, 0.0], **kwargs).view(1, 1, 1, 3, 1),
        "D0z": torch.tensor([-0.5, 0.0, 0.5], **kwargs).view(1, 1, 1, 1, 3),
        "D+z": torch.tensor([0.0, -1.0, 1.0], **kwargs).view(1, 1, 1, 1, 3),
        "D-z": torch.tensor([-1.0, 1.0, 0.0], **kwargs).view(1, 1, 1, 1, 3),
    }
    first = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]],
        **kwargs,
    )
    second = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        **kwargs,
    )
    for suffix, shape in [("xy", (1, 1, 3, 3, 1)), ("xz", (1, 1, 3, 1, 3)), ("yz", (1, 1, 1, 3, 3))]:
        kernels[f"1*{suffix}"] = first.reshape(shape)
        kernels[f"2*{suffix}"] = second.reshape(shape)
    return kernels


def torch_digital_determinants(field: torch.Tensor) -> dict[str, torch.Tensor]:
    """Match the official ten 3-D stencils while retaining autograd."""
    if field.ndim != 5 or field.shape[0] != 1 or field.shape[1] != 3:
        raise ValueError("Expected displacement shape (1, 3, H, W, D)")
    device = field.device
    _, _, height, width, depth = field.shape
    padded_field = F.pad(field, (1, 1, 1, 1, 1, 1), mode="replicate")
    coordinates = torch.meshgrid(
        torch.arange(-1, height + 1, dtype=torch.float32, device=device),
        torch.arange(-1, width + 1, dtype=torch.float32, device=device),
        torch.arange(-1, depth + 1, dtype=torch.float32, device=device),
        indexing="ij",
    )
    transformation = padded_field + torch.stack(coordinates, dim=0).unsqueeze(0)
    kernels = _kernels(device)
    weights = {
        "x": torch.cat([kernels[key] for key in ["D0x", "D+x", "D-x"]] * 3),
        "y": torch.cat([kernels[key] for key in ["D0y", "D+y", "D-y"]] * 3),
        "z": torch.cat([kernels[key] for key in ["D0z", "D+z", "D-z"]] * 3),
        "*xy": torch.cat([kernels[key] for key in ["1*xy", "2*xy"]] * 3),
        "*xz": torch.cat([kernels[key] for key in ["1*xz", "2*xz"]] * 3),
        "*yz": torch.cat([kernels[key] for key in ["1*yz", "2*yz"]] * 3),
    }
    partials = {
        "x": F.conv3d(transformation, weights["x"], groups=3)[:, :, :, 1:-1, 1:-1],
        "y": F.conv3d(transformation, weights["y"], groups=3)[:, :, 1:-1, :, 1:-1],
        "z": F.conv3d(transformation, weights["z"], groups=3)[:, :, 1:-1, 1:-1, :],
        "*xy": F.conv3d(transformation, weights["*xy"], groups=3)[:, :, :, :, 1:-1],
        "*xz": F.conv3d(transformation, weights["*xz"], groups=3)[:, :, :, 1:-1, :],
        "*yz": F.conv3d(transformation, weights["*yz"], groups=3)[:, :, 1:-1, :, :],
    }

    def determinant(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        jacobian = torch.stack((x, y, z), dim=-1).permute(0, 2, 3, 4, 1, 5)
        return torch.linalg.det(jacobian)[0]

    return {
        "000": determinant(partials["x"][:, ::3], partials["y"][:, ::3], partials["z"][:, ::3]),
        "+++": determinant(partials["x"][:, 1::3], partials["y"][:, 1::3], partials["z"][:, 1::3]),
        "++-": determinant(partials["x"][:, 1::3], partials["y"][:, 1::3], partials["z"][:, 2::3]),
        "+-+": determinant(partials["x"][:, 1::3], partials["y"][:, 2::3], partials["z"][:, 1::3]),
        "+--": determinant(partials["x"][:, 1::3], partials["y"][:, 2::3], partials["z"][:, 2::3]),
        "-++": determinant(partials["x"][:, 2::3], partials["y"][:, 1::3], partials["z"][:, 1::3]),
        "-+-": determinant(partials["x"][:, 2::3], partials["y"][:, 1::3], partials["z"][:, 2::3]),
        "--+": determinant(partials["x"][:, 2::3], partials["y"][:, 2::3], partials["z"][:, 1::3]),
        "---": determinant(partials["x"][:, 2::3], partials["y"][:, 2::3], partials["z"][:, 2::3]),
        "j1*": determinant(partials["*xy"][:, 0::2], partials["*xz"][:, 0::2], partials["*yz"][:, 0::2]),
        "j2*": determinant(partials["*xy"][:, 1::2], partials["*yz"][:, 1::2], partials["*xz"][:, 1::2]),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Certificate polishing requires CUDA")
    target = np.load(Path(args.target_dir) / "composed_displacement.npy").astype(np.float32)
    repair_dir = Path(args.repair_dir)
    repair_debug = json.loads((repair_dir / "debug.json").read_text())
    anchor = np.load(repair_dir / "selected_anchor.npy").astype(np.float32)
    initial_weight = np.load(repair_dir / "repair_weight.npy").astype(np.float32)
    initial_field = target + initial_weight[..., None] * (anchor - target)
    initial_state, initial_violating, _ = digital_certificate(initial_field, args.detj_floor)
    if np.any(initial_violating):
        raise RuntimeError("Polishing requires a CPU-certified initial repair")
    active = initial_weight > args.active_threshold
    optimization_weight = initial_weight.copy()
    optimization_weight[active] += args.initial_slack * (
        1.0 - optimization_weight[active]
    )
    optimization_field = target + optimization_weight[..., None] * (anchor - target)
    optimization_state, optimization_violating, _ = digital_certificate(
        optimization_field, args.detj_floor
    )
    if np.any(optimization_violating):
        raise RuntimeError("Initial slack did not produce a CPU-certified field")

    device = torch.device("cuda")
    target_t = torch.from_numpy(target).permute(3, 0, 1, 2).unsqueeze(0).to(device)
    delta_t = torch.from_numpy(anchor - target).permute(3, 0, 1, 2).unsqueeze(0).to(device)
    upper_t = torch.from_numpy(optimization_weight).unsqueeze(0).unsqueeze(0).to(device)
    active_t = torch.from_numpy(active).unsqueeze(0).unsqueeze(0).to(device)
    weight = torch.nn.Parameter(upper_t.clone())
    optimizer = torch.optim.Adam([weight], lr=args.learning_rate)

    best_field = initial_field.copy()
    best_weight = initial_weight.copy()
    best_rmse = float(np.sqrt(np.mean((initial_field - target) ** 2)))
    best_iteration = 0
    history = []
    start = time.perf_counter()
    for iteration in range(1, args.iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        bounded_weight = torch.minimum(torch.clamp(weight, min=0.0), upper_t)
        field_t = target_t + bounded_weight * delta_t
        determinants = torch_digital_determinants(field_t)
        barrier = torch.zeros((), dtype=torch.float32, device=device)
        minimum = torch.tensor(float("inf"), device=device)
        for key in DIGITAL_KEYS:
            determinant = determinants[key]
            barrier = barrier + torch.relu(
                args.detj_floor + args.search_margin - determinant
            ).square().sum()
            minimum = torch.minimum(minimum, determinant.min())
        fidelity = (bounded_weight * delta_t).square().mean()
        loss = fidelity + args.barrier_weight * barrier
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            weight.clamp_(min=0.0)
            weight.copy_(torch.minimum(weight, upper_t))
            weight.masked_fill_(~active_t, 0.0)

        record = {
            "iteration": iteration,
            "loss": float(loss.detach().cpu()),
            "fidelity_mse": float(fidelity.detach().cpu()),
            "barrier": float(barrier.detach().cpu()),
            "gpu_minimum_detj": float(minimum.detach().cpu()),
        }
        if iteration % args.evaluation_interval == 0 or iteration == args.iterations:
            candidate_weight = weight.detach()[0, 0].cpu().numpy().astype(np.float32)
            candidate = target + candidate_weight[..., None] * (anchor - target)
            state, violating, _ = digital_certificate(candidate, args.detj_floor)
            rmse = float(np.sqrt(np.mean((candidate - target) ** 2)))
            record.update(
                {
                    "cpu_minimum_detj": state["minimum_detj_10stencil"],
                    "cpu_certified": not bool(np.any(violating)),
                    "rmse_to_target": rmse,
                }
            )
            if not np.any(violating) and rmse < best_rmse:
                best_field = candidate.astype(np.float32)
                best_weight = candidate_weight
                best_rmse = rmse
                best_iteration = iteration
        history.append(record)
    runtime = time.perf_counter() - start

    final_state, final_violating, digital_minimum = digital_certificate(
        best_field, args.detj_floor
    )
    if np.any(final_violating):
        raise RuntimeError("Best polished candidate lost its CPU certificate")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
    grid = identity_grid(target.shape[:3])
    warped = sample_array(sitk.GetArrayFromImage(moving_image), best_field, grid, order=1)
    warped_label = sample_array(
        sitk.GetArrayFromImage(moving_label), best_field, grid, order=0
    )
    np.save(out_dir / "composed_displacement.npy", best_field)
    np.save(out_dir / "repair_weight.npy", best_weight)
    np.save(out_dir / "selected_anchor.npy", anchor)
    write_image(warped.astype(np.float32), fixed_image, out_dir / "moving_warped_to_fixed.nii.gz")
    write_image(
        warped_label.astype(np.int32),
        fixed_image,
        out_dir / "moving_label_warped_to_fixed.nii.gz",
    )
    write_image(best_weight, fixed_image, out_dir / "repair_weight.nii.gz")
    write_image(
        digital_minimum.astype(np.float32),
        fixed_image,
        out_dir / "digital_minimum_detj_10stencil.nii.gz",
    )
    write_image(
        jacobian_determinant(best_field).astype(np.float32),
        fixed_image,
        out_dir / "jacobian.nii.gz",
    )
    debug = {
        "args": vars(args),
        "algorithm": "CPU-certified variational repair-weight polishing",
        "route": f"{repair_debug['route']}_variational_polish",
        "selected_anchor": repair_debug["selected_anchor"],
        "labels_used_for_optimization": False,
        "runtime_seconds": runtime,
        "best_iteration": best_iteration,
        "initial_rmse_to_target": float(
            np.sqrt(np.mean((initial_field - target) ** 2))
        ),
        "optimization_start_rmse_to_target": float(
            np.sqrt(np.mean((optimization_field - target) ** 2))
        ),
        "final_rmse_to_target": best_rmse,
        "initial_changed_fraction": float(
            np.mean(initial_weight > args.active_threshold)
        ),
        "final_changed_fraction": float(
            np.mean(best_weight > args.active_threshold)
        ),
        "initial_digital_state": initial_state,
        "optimization_start_digital_state": optimization_state,
        "final_digital_state": final_state,
        "history": history,
    }
    (out_dir / "debug.json").write_text(
        json.dumps(debug, indent=2), encoding="utf-8"
    )
    print(json.dumps(debug, indent=2), flush=True)


if __name__ == "__main__":
    main()
