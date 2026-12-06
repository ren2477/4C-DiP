"""Repair a pull field under the 3-D digital diffeomorphism criterion."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy.ndimage import binary_dilation, gaussian_filter, label



from .._vendor.digital_diffeomorphism.jacobian_calculator_torch import calc_jacdets_3d
from .._vendor.digital_diffeomorphism.utils import identity_grid_like
from .log_domain_retraction import (
    field_state,
    identity_grid,
    sample_array,
    write_image,
)
from .jacobian_utils import jacobian_determinant


DIGITAL_KEYS = ["+++", "++-", "+-+", "+--", "j1*", "j2*", "-++", "-+-", "--+", "---"]
DIGITAL_REPOSITORY_COMMIT = "da59e2dcdbc1024aa3161b4db18f071a0e6cb699"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", required=True)
    parser.add_argument("--moving", required=True)
    parser.add_argument("--moving_label", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--log_anchor_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--detj_floor", type=float, default=0.01)
    parser.add_argument("--dilation_iterations", type=int, default=1)
    parser.add_argument("--weight_sigma", type=float, default=1.0)
    parser.add_argument("--active_step", type=float, default=0.05)
    parser.add_argument("--max_iterations", type=int, default=200)
    parser.add_argument("--certificate_refinement_steps", type=int, default=12)
    parser.add_argument("--component_prune_passes", type=int, default=0)
    parser.add_argument("--component_prune_threshold", type=float, default=1e-3)
    parser.add_argument("--component_prune_refinement_steps", type=int, default=6)
    parser.add_argument("--edge_aware_strength", type=float, default=0.0)
    parser.add_argument("--edge_aware_floor", type=float, default=0.10)
    parser.add_argument("--gaussian_sigmas", default="0.5,0.75,1,1.5,2,3,4,5,8")
    parser.add_argument(
        "--certificate_device", choices=["cpu", "cuda", "auto"], default="cpu"
    )
    parser.add_argument("--certificate_search_margin", type=float, default=0.0)
    parser.add_argument("--certificate_cpu_tail_voxels", type=int, default=0)
    return parser.parse_args()


def digital_determinants(
    field: np.ndarray, device: str | torch.device = "cpu"
) -> dict[str, np.ndarray]:
    transformation = field.astype(np.float32, copy=False) + identity_grid_like(field)
    return calc_jacdets_3d(transformation, torch.device(device))


def digital_certificate(
    field: np.ndarray,
    floor: float,
    device: str | torch.device = "cpu",
) -> tuple[dict, np.ndarray, np.ndarray]:
    determinants = digital_determinants(field, device=device)
    stack = np.stack([determinants[key] for key in DIGITAL_KEYS], axis=0)
    violating = np.any(stack < floor, axis=0)
    non_diffeomorphic = np.any(stack <= 0.0, axis=0)
    state = {
        "minimum_detj_10stencil": float(stack.min()),
        "detj_floor_violation_voxels": int(violating.sum()),
        "detj_floor_violation_percent": float(100.0 * violating.mean()),
        "non_diffeomorphic_voxels": int(non_diffeomorphic.sum()),
        "non_diffeomorphic_voxel_percent": float(100.0 * non_diffeomorphic.mean()),
        "per_stencil_minimum_detj": {
            key: float(determinants[key].min()) for key in DIGITAL_KEYS
        },
        "central_difference_minimum_detj": float(determinants["000"].min()),
    }
    return state, violating, stack.min(axis=0)


def select_anchor(
    target: np.ndarray,
    log_anchor: np.ndarray | None,
    *,
    sigmas: list[float],
    detj_floor: float,
    certificate_device: str | torch.device = "cpu",
) -> tuple[np.ndarray, str, list[dict]]:
    candidates = []
    if log_anchor is not None:
        candidates.append(("log_domain", log_anchor))
    for sigma in sigmas:
        candidates.append(
            (
                f"gaussian_sigma_{sigma:g}",
                np.stack(
                    [
                        gaussian_filter(target[..., axis], sigma=sigma, mode="nearest")
                        for axis in range(3)
                    ],
                    axis=-1,
                ).astype(np.float32),
            )
        )
    candidates.append(("identity", np.zeros_like(target)))

    best = None
    audit = []
    for name, candidate in candidates:
        state, violating, _ = digital_certificate(
            candidate, detj_floor, device=certificate_device
        )
        rmse = float(np.sqrt(np.mean((candidate - target) ** 2)))
        record = {"anchor": name, "rmse_to_target": rmse, **state}
        if np.any(violating):
            record["status"] = "rejected_uncertified_anchor"
        else:
            record["status"] = "certified_anchor_candidate"
            key = (rmse, name)
            if best is None or key < best[0]:
                best = (key, candidate, name)
        audit.append(record)
    if best is None:
        raise RuntimeError("Identity anchor unexpectedly failed digital certification")
    return best[1], best[2], audit


def repair_field(
    target: np.ndarray,
    anchor: np.ndarray,
    *,
    detj_floor: float,
    dilation_iterations: int,
    weight_sigma: float,
    active_step: float,
    max_iterations: int,
    certificate_refinement_steps: int,
    repair_priority: np.ndarray | None = None,
    certificate_device: str | torch.device = "cpu",
    certificate_cpu_tail_voxels: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[dict], str]:
    weight = np.zeros(target.shape[:3], dtype=np.float32)
    previous_weight = None
    history = []
    current_device = torch.device(certificate_device)
    for iteration in range(max_iterations + 1):
        repaired = target + weight[..., None] * (anchor - target)
        state, violating, _ = digital_certificate(
            repaired, detj_floor, device=current_device
        )
        if (
            current_device.type == "cuda"
            and certificate_cpu_tail_voxels > 0
            and 0 < int(violating.sum()) <= certificate_cpu_tail_voxels
        ):
            current_device = torch.device("cpu")
            state, violating, _ = digital_certificate(
                repaired, detj_floor, device=current_device
            )
        record = {
            "iteration": iteration,
            "certificate_device": current_device.type,
            **state,
            "rmse_to_target": float(np.sqrt(np.mean((repaired - target) ** 2))),
            "mean_repair_weight": float(weight.mean()),
            "changed_fraction": float(np.mean(weight > 1e-3)),
        }
        history.append(record)
        if not np.any(violating):
            if previous_weight is not None and certificate_refinement_steps:
                lower = previous_weight
                upper = weight
                unrefined_minimum = state["minimum_detj_10stencil"]
                for _ in range(certificate_refinement_steps):
                    midpoint = 0.5 * (lower + upper)
                    midpoint_field = target + midpoint[..., None] * (anchor - target)
                    midpoint_state, midpoint_violating, _ = digital_certificate(
                        midpoint_field, detj_floor, device=current_device
                    )
                    if np.any(midpoint_violating):
                        lower = midpoint
                    else:
                        upper = midpoint
                weight = upper
                repaired = target + weight[..., None] * (anchor - target)
                state, violating, _ = digital_certificate(
                    repaired, detj_floor, device=current_device
                )
                history[-1] = {
                    "iteration": iteration,
                    "certificate_device": current_device.type,
                    **state,
                    "rmse_to_target": float(
                        np.sqrt(np.mean((repaired - target) ** 2))
                    ),
                    "mean_repair_weight": float(weight.mean()),
                    "changed_fraction": float(np.mean(weight > 1e-3)),
                    "certificate_boundary_refinement": {
                        "steps": certificate_refinement_steps,
                        "unrefined_minimum_detj_10stencil": unrefined_minimum,
                    },
                }
            return repaired.astype(np.float32), weight, history, "digital_local_active_set"
        if iteration == max_iterations:
            break
        active = binary_dilation(violating, iterations=dilation_iterations)
        proposal = gaussian_filter(
            active.astype(np.float32), sigma=weight_sigma, mode="nearest"
        )
        proposal[active] = 1.0
        if repair_priority is not None:
            proposal *= repair_priority
        previous_weight = weight.copy()
        weight = weight + active_step * (1.0 - weight) * proposal

    anchor_state, anchor_violating, _ = digital_certificate(
        anchor, detj_floor, device=certificate_device
    )
    if np.any(anchor_violating):
        raise RuntimeError(f"Certified anchor became invalid: {anchor_state}")
    history.append(
        {
            "iteration": len(history),
            **anchor_state,
            "rmse_to_target": float(np.sqrt(np.mean((anchor - target) ** 2))),
            "mean_repair_weight": 1.0,
            "changed_fraction": 1.0,
            "fallback_reason": "active_set_exhausted",
        }
    )
    return anchor.copy(), np.ones(target.shape[:3], np.float32), history, "digital_anchor_fallback"


def prune_repair_components(
    target: np.ndarray,
    anchor: np.ndarray,
    weight: np.ndarray,
    *,
    detj_floor: float,
    passes: int,
    threshold: float,
    refinement_steps: int,
    certificate_device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Backtrack independent repair regions while retaining the certificate."""
    repaired = target + weight[..., None] * (anchor - target)
    if passes <= 0:
        return repaired.astype(np.float32), weight.astype(np.float32), []
    initial_state, initial_violating, _ = digital_certificate(
        repaired, detj_floor, device=certificate_device
    )
    if np.any(initial_violating):
        raise RuntimeError("Component pruning requires a certified input field")
    if not np.any(weight > threshold):
        return repaired.astype(np.float32), weight, []

    component_map, component_count = label(weight > threshold)
    delta_squared = np.sum((anchor - target) ** 2, axis=-1)
    component_ids = list(range(1, component_count + 1))
    component_ids.sort(
        key=lambda component_id: float(
            np.sum(
                delta_squared[component_map == component_id]
                * weight[component_map == component_id] ** 2
            )
        ),
        reverse=True,
    )

    audit = [
        {
            "stage": "before_component_pruning",
            "component_count": component_count,
            **initial_state,
            "rmse_to_target": float(np.sqrt(np.mean((repaired - target) ** 2))),
            "mean_repair_weight": float(weight.mean()),
            "changed_fraction": float(np.mean(weight > threshold)),
        }
    ]
    for pass_index in range(passes):
        pass_changed = False
        for component_id in component_ids:
            mask = component_map == component_id
            if not np.any(mask):
                continue
            original_component_weight = weight[mask].copy()
            if float(original_component_weight.max()) <= threshold:
                continue

            candidate_weight = weight.copy()
            candidate_weight[mask] = 0.0
            candidate_field = target + candidate_weight[..., None] * (anchor - target)
            candidate_state, candidate_violating, _ = digital_certificate(
                candidate_field, detj_floor, device=certificate_device
            )
            evaluations = 1
            if not np.any(candidate_violating):
                factor = 0.0
                accepted_state = candidate_state
            else:
                lower = 0.0
                upper = 1.0
                accepted_state = None
                for _ in range(refinement_steps):
                    midpoint = 0.5 * (lower + upper)
                    candidate_weight[mask] = original_component_weight * midpoint
                    candidate_field = target + candidate_weight[..., None] * (
                        anchor - target
                    )
                    midpoint_state, midpoint_violating, _ = digital_certificate(
                        candidate_field, detj_floor, device=certificate_device
                    )
                    evaluations += 1
                    if np.any(midpoint_violating):
                        lower = midpoint
                    else:
                        upper = midpoint
                        accepted_state = midpoint_state
                factor = upper
                candidate_weight[mask] = original_component_weight * factor
                candidate_field = target + candidate_weight[..., None] * (
                    anchor - target
                )
                if accepted_state is None:
                    accepted_state, accepted_violating, _ = digital_certificate(
                        candidate_field, detj_floor, device=certificate_device
                    )
                    evaluations += 1
                    if np.any(accepted_violating):
                        raise RuntimeError("Component backtracking lost certification")

            if factor < 1.0:
                pass_changed = True
                weight = candidate_weight
                repaired = candidate_field
            audit.append(
                {
                    "stage": "component_backtracking",
                    "pass": pass_index,
                    "component": component_id,
                    "component_voxels": int(mask.sum()),
                    "accepted_weight_factor": float(factor),
                    "certificate_evaluations": evaluations,
                    **accepted_state,
                    "rmse_to_target": float(
                        np.sqrt(np.mean((repaired - target) ** 2))
                    ),
                    "mean_repair_weight": float(weight.mean()),
                    "changed_fraction": float(np.mean(weight > threshold)),
                }
            )
        if not pass_changed:
            break
    return repaired.astype(np.float32), weight.astype(np.float32), audit


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = np.load(Path(args.target_dir) / "composed_displacement.npy").astype(
        np.float32
    )
    if args.certificate_device == "auto":
        certificate_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        certificate_device = args.certificate_device
    if certificate_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA certificate search requested but CUDA is unavailable")
    if args.certificate_search_margin < 0.0:
        raise ValueError("certificate_search_margin must be non-negative")
    search_floor = args.detj_floor + args.certificate_search_margin
    log_anchor_path = Path(args.log_anchor_dir) / "composed_displacement.npy"
    log_anchor = (
        np.load(log_anchor_path).astype(np.float32)
        if log_anchor_path.exists()
        else None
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
    grid = identity_grid(target.shape[:3])
    edge_strength = None
    repair_priority = None
    if args.edge_aware_strength > 0.0:
        moving_target = sample_array(
            sitk.GetArrayFromImage(moving_image), target, grid, order=1
        ).astype(np.float32)
        finite = moving_target[np.isfinite(moving_target)]
        lower, upper = np.quantile(finite, [0.02, 0.98])
        normalized = np.clip(
            (moving_target - lower) / max(float(upper - lower), 1e-6), 0.0, 1.0
        )
        gradients = np.gradient(normalized)
        magnitude = np.sqrt(sum(gradient * gradient for gradient in gradients))
        edge_lower, edge_upper = np.quantile(magnitude, [0.50, 0.98])
        edge_strength = np.clip(
            (magnitude - edge_lower)
            / max(float(edge_upper - edge_lower), 1e-6),
            0.0,
            1.0,
        ).astype(np.float32)
        edge_floor = float(np.clip(args.edge_aware_floor, 1e-3, 1.0))
        repair_priority = edge_floor + (1.0 - edge_floor) * np.exp(
            -args.edge_aware_strength * edge_strength**2
        )
        repair_priority = repair_priority.astype(np.float32)

    start = time.perf_counter()
    target_digital, target_violating, _ = digital_certificate(target, args.detj_floor)
    anchor_audit = []
    selected_anchor_name = "not_needed"
    if np.any(target_violating):
        sigmas = [float(value) for value in args.gaussian_sigmas.split(",") if value]
        anchor, selected_anchor_name, anchor_audit = select_anchor(
            target,
            log_anchor,
            sigmas=sigmas,
            detj_floor=search_floor,
            certificate_device=certificate_device,
        )
        displacement, weight, history, route = repair_field(
            target,
            anchor,
            detj_floor=search_floor,
            dilation_iterations=args.dilation_iterations,
            weight_sigma=args.weight_sigma,
            active_step=args.active_step,
            max_iterations=args.max_iterations,
            certificate_refinement_steps=args.certificate_refinement_steps,
            repair_priority=repair_priority,
            certificate_device=certificate_device,
            certificate_cpu_tail_voxels=args.certificate_cpu_tail_voxels,
        )
        displacement, weight, component_pruning_audit = prune_repair_components(
            target,
            anchor,
            weight,
            detj_floor=search_floor,
            passes=args.component_prune_passes,
            threshold=args.component_prune_threshold,
            refinement_steps=args.component_prune_refinement_steps,
            certificate_device=certificate_device,
        )
        if component_pruning_audit:
            route += "_component_pruned"
    else:
        anchor = target.copy()
        displacement = target.copy()
        weight = np.zeros(target.shape[:3], np.float32)
        history = [
            {
                "iteration": 0,
                **target_digital,
                "rmse_to_target": 0.0,
                "mean_repair_weight": 0.0,
                "changed_fraction": 0.0,
            }
        ]
        route = "target_already_digitally_certified"
        component_pruning_audit = []
    runtime = time.perf_counter() - start

    warped_image = sample_array(
        sitk.GetArrayFromImage(moving_image), displacement, grid, order=1
    )
    warped_label = sample_array(
        sitk.GetArrayFromImage(moving_label), displacement, grid, order=0
    )
    final_digital, final_violating, digital_minimum_map = digital_certificate(
        displacement, args.detj_floor
    )
    if np.any(final_violating):
        raise RuntimeError(
            "Search result failed the final official CPU digital certificate: "
            f"{final_digital}"
        )

    np.save(out_dir / "composed_displacement.npy", displacement)
    np.save(out_dir / "repair_weight.npy", weight)
    np.save(out_dir / "selected_anchor.npy", anchor)
    if edge_strength is not None and repair_priority is not None:
        np.save(out_dir / "edge_strength.npy", edge_strength)
        np.save(out_dir / "repair_priority.npy", repair_priority)
        write_image(edge_strength, fixed_image, out_dir / "edge_strength.nii.gz")
        write_image(
            repair_priority, fixed_image, out_dir / "repair_priority.nii.gz"
        )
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
    write_image(weight, fixed_image, out_dir / "repair_weight.nii.gz")
    write_image(
        digital_minimum_map.astype(np.float32),
        fixed_image,
        out_dir / "digital_minimum_detj_10stencil.nii.gz",
    )
    determinant = jacobian_determinant(displacement)
    write_image(
        determinant.astype(np.float32), fixed_image, out_dir / "jacobian.nii.gz"
    )
    debug = {
        "args": vars(args),
        "algorithm": "10-stencil digitally certified local active-set repair",
        "digital_diffeomorphism_repository_commit": DIGITAL_REPOSITORY_COMMIT,
        "digital_diffeomorphism_paper_doi": "10.1007/s11263-024-02047-1",
        "labels_used_for_repair": False,
        "certificate_search": {
            "device": certificate_device,
            "floor": search_floor,
            "final_verification_device": "cpu",
            "final_verification_floor": args.detj_floor,
        },
        "edge_aware_repair": {
            "enabled": repair_priority is not None,
            "source": "gradient magnitude of the target-warped moving image",
            "uses_segmentation_labels": False,
        },
        "route": route,
        "selected_anchor": selected_anchor_name,
        "anchor_audit": anchor_audit,
        "component_pruning_audit": component_pruning_audit,
        "runtime_seconds": runtime,
        "target_digital_state": target_digital,
        "final_digital_state": final_digital,
        "target_central_state": field_state(target, target, args.detj_floor),
        "final_central_state": field_state(displacement, target, args.detj_floor),
        "history": history,
    }
    (out_dir / "debug.json").write_text(
        json.dumps(debug, indent=2), encoding="utf-8"
    )
    print(json.dumps(debug, indent=2), flush=True)


if __name__ == "__main__":
    main()
