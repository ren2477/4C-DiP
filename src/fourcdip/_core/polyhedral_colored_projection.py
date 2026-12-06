"""KKT-audited four-color polyhedral refinement for digital projection."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation



from .digital_certificate_repair import digital_certificate
from .audit_colored_affinity_precision import (
    DIGITAL_KEYS,
    determinants as precision_determinants,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--feasible_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--detj_floor", type=float, default=0.01006)
    parser.add_argument("--reporting_floor", type=float, default=0.01)
    parser.add_argument("--smooth_weight", type=float, default=0.04)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--dual_sweeps", type=int, default=1000)
    parser.add_argument("--primal_tolerance", type=float, default=1e-12)
    parser.add_argument("--dual_tolerance", type=float, default=1e-10)
    parser.add_argument("--kkt_tolerance", type=float, default=1e-8)
    parser.add_argument("--envelope_budget", type=float, default=1e-9)
    parser.add_argument(
        "--optimization_certificate_tolerance", type=float, default=1e-10
    )
    parser.add_argument("--support_dilation", type=int, default=2)
    parser.add_argument("--active_threshold", type=float, default=1e-4)
    parser.add_argument("--color_scheme", choices=["four", "eight"], default="eight")
    parser.add_argument(
        "--certificate_granularity", choices=["block", "cycle"], default="block"
    )
    parser.add_argument("--objective_tolerance", type=float, default=1e-10)
    parser.add_argument("--relative_objective_tolerance", type=float, default=1e-6)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return parser.parse_args()


def stencil_offsets(
    device: torch.device,
) -> list[tuple[str, torch.Tensor, float]]:
    result = []
    for first in [-1, 1]:
        for second in [-1, 1]:
            for third in [-1, 1]:
                name = "".join("+" if value > 0 else "-" for value in [first, second, third])
                offsets = [
                    [0, 0, 0],
                    [first, 0, 0],
                    [0, second, 0],
                    [0, 0, third],
                ]
                result.append(
                    (
                        name,
                        torch.tensor(offsets, device=device),
                        float(first * second * third),
                    )
                )
    result.extend(
        [
            (
                "j1*",
                torch.tensor(
                    [[0, 0, 0], [-1, -1, 0], [-1, 0, -1], [0, -1, -1]],
                    device=device,
                ),
                1.0,
            ),
            (
                "j2*",
                torch.tensor(
                    [[0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]],
                    device=device,
                ),
                1.0,
            ),
        ]
    )
    return result


def color_partition(
    coordinates: torch.Tensor, scheme: str
) -> tuple[torch.Tensor, int]:
    """Color the ten-stencil tetrahedral hypergraph without intra-block coupling."""
    parity = coordinates.remainder(2)
    if scheme == "four":
        first = (parity[..., 0] + parity[..., 1]).remainder(2)
        second = (parity[..., 0] + parity[..., 2]).remainder(2)
        return 2 * first + second, 4
    return 4 * parity[..., 0] + 2 * parity[..., 1] + parity[..., 2], 8


def objective(field: torch.Tensor, target: torch.Tensor, smooth_weight: float) -> torch.Tensor:
    correction = field - target
    value = torch.mean(torch.square(correction))
    for axis in range(3):
        value = value + smooth_weight * torch.mean(
            torch.square(torch.diff(correction, dim=axis))
        )
    return value


def independent_float64_minimum(field: np.ndarray) -> float:
    tensor = torch.from_numpy(field.astype(np.float64)).permute(3, 0, 1, 2)[None]
    maps = precision_determinants(tensor)
    return min(float(maps[key].min()) for key in DIGITAL_KEYS)


def lift_initialization_margin(
    field: np.ndarray,
    *,
    reporting_floor: float,
    optimization_floor: float,
) -> tuple[np.ndarray, dict, dict]:
    reporting_state, reporting_violating, _ = digital_certificate(
        field, reporting_floor, device="cpu"
    )
    if np.any(reporting_violating):
        raise RuntimeError("Initialization does not satisfy the reporting floor")
    optimization_state, optimization_violating, _ = digital_certificate(
        field, optimization_floor, device="cpu"
    )
    float64_minimum = independent_float64_minimum(field)
    if not np.any(optimization_violating) and float64_minimum >= optimization_floor:
        return field, reporting_state, {
            "identity_shrink": 0.0,
            "official_minimum": optimization_state["minimum_detj_10stencil"],
            "float64_minimum": float64_minimum,
        }
    shrink = 1e-6
    while shrink <= 1.0:
        candidate = ((1.0 - shrink) * field).astype(np.float32)
        state, violating, _ = digital_certificate(
            candidate, optimization_floor, device="cpu"
        )
        candidate_float64_minimum = independent_float64_minimum(candidate)
        if not np.any(violating) and candidate_float64_minimum >= optimization_floor:
            lower = 0.5 * shrink
            upper = shrink
            best_candidate = candidate
            best_state = state
            best_float64_minimum = candidate_float64_minimum
            for _ in range(12):
                midpoint = 0.5 * (lower + upper)
                trial = ((1.0 - midpoint) * field).astype(np.float32)
                trial_state, trial_violating, _ = digital_certificate(
                    trial, optimization_floor, device="cpu"
                )
                trial_float64_minimum = independent_float64_minimum(trial)
                if (
                    not np.any(trial_violating)
                    and trial_float64_minimum >= optimization_floor
                ):
                    upper = midpoint
                    best_candidate = trial
                    best_state = trial_state
                    best_float64_minimum = trial_float64_minimum
                else:
                    lower = midpoint
            return best_candidate, reporting_state, {
                "identity_shrink": upper,
                "official_minimum": best_state["minimum_detj_10stencil"],
                "float64_minimum": best_float64_minimum,
            }
        shrink *= 2.0
    raise RuntimeError("Unable to lift initialization to the optimization floor")


def unconstrained_block_target(
    field: torch.Tensor,
    target: torch.Tensor,
    vertices: torch.Tensor,
    smooth_weight: float,
) -> torch.Tensor:
    shape = field.shape[:3]
    correction = field - target
    fidelity_weight = 1.0 / (3.0 * np.prod(shape))
    numerator = torch.zeros((vertices.shape[0], 3), dtype=field.dtype, device=field.device)
    denominator = torch.full(
        (vertices.shape[0], 1), fidelity_weight, dtype=field.dtype, device=field.device
    )
    for axis in range(3):
        edge_count = (shape[axis] - 1) * int(np.prod([shape[index] for index in range(3) if index != axis]))
        edge_weight = smooth_weight / (3.0 * edge_count)
        for offset in [-1, 1]:
            neighbor = vertices.clone()
            neighbor[:, axis] += offset
            valid = (neighbor[:, axis] >= 0) & (neighbor[:, axis] < shape[axis])
            if bool(torch.any(valid)):
                selected = neighbor[valid]
                numerator[valid] += edge_weight * correction[
                    selected[:, 0], selected[:, 1], selected[:, 2]
                ]
                denominator[valid] += edge_weight
    correction_target = numerator / denominator
    selected_target = target[vertices[:, 0], vertices[:, 1], vertices[:, 2]]
    return vertices.to(field.dtype) + selected_target + correction_target


def virtual_points(field: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    shape = field.shape[:3]
    clipped = coordinates.clone()
    for axis in range(3):
        clipped[..., axis].clamp_(0, shape[axis] - 1)
    displacement = field[clipped[..., 0], clipped[..., 1], clipped[..., 2]]
    return coordinates.to(field.dtype) + displacement


def block_halfspaces(
    field: torch.Tensor,
    vertices: torch.Tensor,
    floor: float,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    count = vertices.shape[0]
    constraints = 40
    matrix = torch.zeros((count, constraints, 3), dtype=field.dtype, device=field.device)
    right = torch.full((count, constraints), -torch.inf, dtype=field.dtype, device=field.device)
    names = []
    current = vertices.to(field.dtype) + field[
        vertices[:, 0], vertices[:, 1], vertices[:, 2]
    ]
    column = 0
    shape = field.shape[:3]
    for stencil_name, offsets, orientation in stencil_offsets(field.device):
        for role in range(4):
            center = vertices - offsets[role]
            valid = torch.ones(count, dtype=torch.bool, device=field.device)
            for axis in range(3):
                valid &= (center[:, axis] >= 0) & (center[:, axis] < shape[axis])
            coordinates = center[:, None, :] + offsets[None, :, :]
            points = virtual_points(field, coordinates)
            edge1 = points[:, 1] - points[:, 0]
            edge2 = points[:, 2] - points[:, 0]
            edge3 = points[:, 3] - points[:, 0]
            gradients = orientation * torch.stack(
                [
                    -(
                        torch.linalg.cross(edge2, edge3)
                        + torch.linalg.cross(edge3, edge1)
                        + torch.linalg.cross(edge1, edge2)
                    ),
                    torch.linalg.cross(edge2, edge3),
                    torch.linalg.cross(edge3, edge1),
                    torch.linalg.cross(edge1, edge2),
                ],
                dim=1,
            )
            determinant = orientation * torch.sum(
                edge1 * torch.linalg.cross(edge2, edge3), dim=1
            )
            gradient = gradients[:, role]
            matrix[valid, column] = gradient[valid]
            right[valid, column] = (
                floor
                - determinant[valid]
                + torch.sum(gradient[valid] * current[valid], dim=1)
            )
            names.append(f"{stencil_name}:role{role}")
            column += 1
    return matrix, right, names


def hildreth_projection(
    target: torch.Tensor,
    matrix: torch.Tensor,
    right: torch.Tensor,
    *,
    feasible_point: torch.Tensor | None = None,
    sweeps: int,
    primal_tolerance: float,
    dual_tolerance: float,
) -> tuple[torch.Tensor, dict]:
    # Primal feasibility is the invariant that makes the next color block feasible.
    # Do not relax it to the broader reporting/KKT tolerance across blocks.
    exact_tolerance = primal_tolerance
    valid = torch.isfinite(right)
    original_right = right
    if feasible_point is None:
        feasibility_envelope = torch.zeros(
            target.shape[0], dtype=target.dtype, device=target.device
        )
    else:
        base_slack = (
            torch.sum(matrix * feasible_point[:, None, :], dim=2) - right
        )
        feasibility_envelope = torch.max(
            torch.where(valid, -base_slack, torch.full_like(base_slack, -torch.inf)),
            dim=1,
        ).values.clamp_min(0.0)
        right = torch.where(
            valid, right - feasibility_envelope[:, None], right
        )
    point = target.clone()
    multiplier = torch.zeros_like(right)
    norm_squared = torch.sum(torch.square(matrix), dim=2).clamp_min(1e-24)
    history = []
    for sweep in range(1, sweeps + 1):
        maximum_dual_change = 0.0
        for column in range(matrix.shape[1]):
            active = valid[:, column]
            if not bool(torch.any(active)):
                continue
            normal = matrix[active, column]
            violation = right[active, column] - torch.sum(normal * point[active], dim=1)
            old = multiplier[active, column]
            new = torch.clamp(old + violation / norm_squared[active, column], min=0.0)
            change = new - old
            point[active] += change[:, None] * normal
            multiplier[active, column] = new
            maximum_dual_change = max(
                maximum_dual_change, float(torch.max(torch.abs(change)).cpu())
            )
        residual = right - torch.sum(matrix * point[:, None, :], dim=2)
        maximum_violation = float(torch.max(residual[valid].clamp_min(0.0)).cpu())
        if sweep == 1 or sweep % 10 == 0 or (
            maximum_violation <= primal_tolerance
            and maximum_dual_change <= dual_tolerance
        ):
            history.append(
                {
                    "sweep": sweep,
                    "maximum_primal_violation": maximum_violation,
                    "maximum_dual_change": maximum_dual_change,
                }
            )
        if (
            maximum_violation <= primal_tolerance
            and maximum_dual_change <= dual_tolerance
        ):
            break
    slack = torch.sum(matrix * point[:, None, :], dim=2) - right
    per_vertex_violation = torch.max(
        torch.where(valid, -slack, torch.full_like(slack, -torch.inf)), dim=1
    ).values.clamp_min(0.0)
    per_vertex_complementarity = torch.max(
        torch.where(
            valid,
            torch.abs(multiplier * slack),
            torch.zeros_like(slack),
        ),
        dim=1,
    ).values
    fallback_indices = torch.nonzero(
        (per_vertex_violation > primal_tolerance)
        | (per_vertex_complementarity > dual_tolerance),
        as_tuple=False,
    ).flatten()
    fallback_failures = 0
    if fallback_indices.numel() > 0:
        target_np = target[fallback_indices].cpu().numpy()
        matrix_np = matrix[fallback_indices].cpu().numpy()
        right_np = right[fallback_indices].cpu().numpy()
        valid_np = valid[fallback_indices].cpu().numpy()
        slack_np = slack[fallback_indices].cpu().numpy()
        multiplier_np = multiplier[fallback_indices].cpu().numpy()
        for local_index, global_index in enumerate(fallback_indices.tolist()):
            selected_valid = valid_np[local_index]
            local_slack = slack_np[local_index, selected_valid]
            local_multiplier = multiplier_np[local_index, selected_valid]
            active_candidates = np.flatnonzero(
                (local_slack < max(1e-6, 10.0 * exact_tolerance))
                | (local_multiplier > max(1e-8, 100.0 * dual_tolerance))
            )
            projected, exact_multiplier = exact_polyhedron_projection(
                target_np[local_index],
                matrix_np[local_index, selected_valid],
                right_np[local_index, selected_valid],
                tolerance=exact_tolerance,
                active_candidates=active_candidates,
            )
            if projected is None and active_candidates.size < int(selected_valid.sum()):
                projected, exact_multiplier = exact_polyhedron_projection(
                    target_np[local_index],
                    matrix_np[local_index, selected_valid],
                    right_np[local_index, selected_valid],
                    tolerance=exact_tolerance,
                )
            if projected is None:
                fallback_failures += 1
                continue
            point[global_index] = torch.from_numpy(projected).to(point)
            multiplier[global_index].zero_()
            multiplier[global_index, valid[global_index]] = torch.from_numpy(
                exact_multiplier
            ).to(multiplier)
        slack = torch.sum(matrix * point[:, None, :], dim=2) - right
    original_slack = (
        torch.sum(matrix * point[:, None, :], dim=2) - original_right
    )
    complementarity = torch.where(
        valid, torch.abs(multiplier * slack), torch.zeros_like(slack)
    )
    stationarity = point - target - torch.sum(multiplier[:, :, None] * matrix, dim=1)
    audit = {
        "sweeps": sweep,
        "maximum_primal_violation": float(torch.max((-slack[valid]).clamp_min(0.0)).cpu()),
        "maximum_complementarity_residual": float(torch.max(complementarity).cpu()),
        "maximum_stationarity_residual": float(torch.max(torch.abs(stationarity)).cpu()),
        "maximum_feasibility_envelope": float(torch.max(feasibility_envelope).cpu()),
        "feasibility_envelope_vertices": int(
            torch.count_nonzero(feasibility_envelope > 0.0).cpu()
        ),
        "maximum_original_primal_violation": float(
            torch.max((-original_slack[valid]).clamp_min(0.0)).cpu()
        ),
        "exact_active_set_fallback_vertices": int(fallback_indices.numel()),
        "exact_active_set_fallback_failures": fallback_failures,
        "history": history,
    }
    return point, audit


def high_precision_active_projection(
    target: np.ndarray,
    scaled_matrix: np.ndarray,
    scaled_right: np.ndarray,
    active: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute an ill-conditioned active intersection with decimal arithmetic."""
    with localcontext() as context:
        context.prec = 80
        selected = [
            [Decimal(str(value)) for value in scaled_matrix[index]]
            for index in active
        ]
        target_decimal = [Decimal(str(value)) for value in target]
        size = len(active)
        gram = [
            [sum(selected[row][axis] * selected[column][axis] for axis in range(3))
             for column in range(size)]
            for row in range(size)
        ]
        right = [
            Decimal(str(scaled_right[index]))
            - sum(selected[row][axis] * target_decimal[axis] for axis in range(3))
            for row, index in enumerate(active)
        ]
        augmented = [gram[row] + [right[row]] for row in range(size)]
        for pivot in range(size):
            selected_row = max(
                range(pivot, size), key=lambda row: abs(augmented[row][pivot])
            )
            if augmented[selected_row][pivot] == 0:
                raise ArithmeticError("Singular high-precision active set")
            augmented[pivot], augmented[selected_row] = (
                augmented[selected_row],
                augmented[pivot],
            )
            scale = augmented[pivot][pivot]
            augmented[pivot] = [value / scale for value in augmented[pivot]]
            for row in range(size):
                if row == pivot:
                    continue
                factor = augmented[row][pivot]
                augmented[row] = [
                    augmented[row][column] - factor * augmented[pivot][column]
                    for column in range(size + 1)
                ]
        multiplier_decimal = [augmented[row][-1] for row in range(size)]
        point_decimal = [
            target_decimal[axis]
            + sum(
                selected[row][axis] * multiplier_decimal[row]
                for row in range(size)
            )
            for axis in range(3)
        ]
    return (
        np.asarray([float(value) for value in point_decimal], dtype=np.float64),
        np.asarray([float(value) for value in multiplier_decimal], dtype=np.float64),
    )


def exact_polyhedron_projection(
    target: np.ndarray,
    matrix: np.ndarray,
    right: np.ndarray,
    *,
    tolerance: float,
    active_candidates: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Enumerate active sets of size at most three for a 3-D projection QP."""
    constraint_count = matrix.shape[0]
    target_slack = matrix @ target - right
    if np.min(target_slack) >= -tolerance:
        return target.copy(), np.zeros(constraint_count, dtype=np.float64)
    normal_norm = np.linalg.norm(matrix, axis=1)
    nonzero = normal_norm > 1e-14
    scaled_matrix = matrix.copy()
    scaled_right = right.copy()
    scaled_matrix[nonzero] /= normal_norm[nonzero, None]
    scaled_right[nonzero] /= normal_norm[nonzero]
    best_point = None
    best_multiplier = None
    best_distance = float("inf")
    indices = (
        range(constraint_count)
        if active_candidates is None
        else [int(index) for index in active_candidates]
    )
    for size in [1, 2, 3]:
        for active in itertools.combinations(indices, size):
            if not np.all(nonzero[list(active)]):
                continue
            selected = scaled_matrix[list(active)]
            gram = selected @ selected.T
            if np.linalg.matrix_rank(gram, tol=1e-12) < size:
                continue
            scaled_multiplier = np.linalg.solve(
                gram, scaled_right[list(active)] - selected @ target
            )
            if np.min(scaled_multiplier) < -tolerance:
                continue
            candidate = target + selected.T @ scaled_multiplier
            minimum_slack = float(np.min(matrix @ candidate - right))
            if (
                np.linalg.cond(gram) > 1e6
                and minimum_slack >= -1e-7
            ):
                try:
                    candidate, scaled_multiplier = high_precision_active_projection(
                        target, scaled_matrix, scaled_right, active
                    )
                except ArithmeticError:
                    continue
                if np.min(scaled_multiplier) < -tolerance:
                    continue
            if np.min(matrix @ candidate - right) < -tolerance:
                continue
            distance = float(np.sum(np.square(candidate - target)))
            if distance < best_distance:
                full_multiplier = np.zeros(constraint_count, dtype=np.float64)
                full_multiplier[list(active)] = np.maximum(
                    scaled_multiplier / normal_norm[list(active)], 0.0
                )
                best_point = candidate
                best_multiplier = full_multiplier
                best_distance = distance
    return best_point, best_multiplier


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    target_np = np.load(Path(args.target_dir) / "composed_displacement.npy").astype(np.float32)
    feasible_np = np.load(Path(args.feasible_dir) / "composed_displacement.npy").astype(np.float32)
    feasible_np, reporting_initial_state, margin_lift = lift_initialization_margin(
        feasible_np,
        reporting_floor=args.reporting_floor,
        optimization_floor=args.detj_floor,
    )
    initial_state, initial_violating, _ = digital_certificate(
        feasible_np, args.detj_floor, device="cpu"
    )
    if np.any(initial_violating):
        raise RuntimeError("Margin-lifted initialization is not internally feasible")
    correction = feasible_np - target_np
    support = binary_dilation(
        np.linalg.norm(correction, axis=-1) > args.active_threshold,
        iterations=args.support_dilation,
    )
    support[[0, -1], :, :] = False
    support[:, [0, -1], :] = False
    support[:, :, [0, -1]] = False

    device = torch.device(args.device)
    target = torch.from_numpy(target_np.astype(np.float64)).to(device)
    field = torch.from_numpy(feasible_np.astype(np.float64)).to(device)
    support_t = torch.from_numpy(support).to(device)
    coordinates = torch.stack(
        torch.meshgrid(
            torch.arange(field.shape[0], device=device),
            torch.arange(field.shape[1], device=device),
            torch.arange(field.shape[2], device=device),
            indexing="ij",
        ),
        dim=-1,
    )
    colors, color_count = color_partition(coordinates, args.color_scheme)
    initial_objective = float(objective(field, target, args.smooth_weight).cpu())
    initial_rmse = float(torch.sqrt(torch.mean(torch.square(field - target))).cpu())
    history = []
    started = time.perf_counter()
    internal_certificate_tolerance = max(10.0 * args.primal_tolerance, 1e-12)
    if args.envelope_budget <= 0.0:
        raise ValueError("envelope_budget must be positive")
    if args.optimization_certificate_tolerance <= 0.0:
        raise ValueError("optimization_certificate_tolerance must be positive")
    if args.detj_floor - args.envelope_budget <= args.reporting_floor:
        raise ValueError("The finite-precision envelope must preserve reporting margin")
    if (
        args.detj_floor - args.optimization_certificate_tolerance
        <= args.reporting_floor
    ):
        raise ValueError("The optimization certificate must preserve reporting margin")
    for cycle in range(1, args.cycles + 1):
        cycle_base = field.clone()
        cycle_start = float(objective(field, target, args.smooth_weight).cpu())
        blocks = []
        for color in range(color_count):
            vertices = torch.nonzero(support_t & (colors == color), as_tuple=False)
            if vertices.numel() == 0:
                blocks.append({"color": color, "status": "empty"})
                continue
            base = field.clone()
            local_target = unconstrained_block_target(
                field, target, vertices, args.smooth_weight
            )
            matrix, right, _ = block_halfspaces(field, vertices, args.detj_floor)
            projected, solver_audit = hildreth_projection(
                local_target,
                matrix,
                right,
                feasible_point=(
                    vertices.to(field.dtype)
                    + field[vertices[:, 0], vertices[:, 1], vertices[:, 2]]
                ),
                sweeps=args.dual_sweeps,
                primal_tolerance=args.primal_tolerance,
                dual_tolerance=args.dual_tolerance,
            )
            retry_reason = (
                solver_audit["maximum_primal_violation"]
                > internal_certificate_tolerance
                or solver_audit["maximum_feasibility_envelope"]
                > args.envelope_budget
                or solver_audit["maximum_original_primal_violation"]
                > args.envelope_budget + internal_certificate_tolerance
                or solver_audit["maximum_complementarity_residual"]
                > args.kkt_tolerance
                or solver_audit["maximum_stationarity_residual"]
                > args.kkt_tolerance
            )
            if retry_reason:
                projected, retry_audit = hildreth_projection(
                    local_target,
                    matrix,
                    right,
                    feasible_point=(
                        vertices.to(field.dtype)
                        + field[vertices[:, 0], vertices[:, 1], vertices[:, 2]]
                    ),
                    sweeps=max(8 * args.dual_sweeps, 960),
                    primal_tolerance=args.primal_tolerance,
                    dual_tolerance=args.dual_tolerance,
                )
                retry_audit["adaptive_retry"] = True
                retry_audit["initial_solver_summary"] = {
                    key: value
                    for key, value in solver_audit.items()
                    if key != "history"
                }
                solver_audit = retry_audit
            candidate = field.clone()
            candidate[vertices[:, 0], vertices[:, 1], vertices[:, 2]] = (
                projected - vertices.to(projected.dtype)
            )
            base_objective = float(objective(base, target, args.smooth_weight).cpu())
            step = 1.0
            accepted = False
            block_status = "candidate_rejected"
            candidate_objective = float("inf")
            state = None
            if args.certificate_granularity == "cycle":
                candidate_objective = float(
                    objective(candidate, target, args.smooth_weight).cpu()
                )
                local_feasible = (
                    solver_audit["maximum_primal_violation"]
                    <= internal_certificate_tolerance
                    and solver_audit["maximum_feasibility_envelope"]
                    <= args.envelope_budget
                    and solver_audit["maximum_original_primal_violation"]
                    <= args.envelope_budget + internal_certificate_tolerance
                    and solver_audit["maximum_complementarity_residual"]
                    <= args.kkt_tolerance
                    and solver_audit["maximum_stationarity_residual"]
                    <= args.kkt_tolerance
                )
                if local_feasible and candidate_objective <= base_objective:
                    field = candidate
                    accepted = True
                    block_status = (
                        "updated_with_residual_certificate"
                        if solver_audit["exact_active_set_fallback_failures"] > 0
                        else "updated"
                    )
                elif local_feasible:
                    # At numerical convergence, retaining the certified base is the
                    # exact monotone no-op rather than a solver failure.
                    candidate_objective = base_objective
                    step = 0.0
                    block_status = "numerical_noop"
                else:
                    diagnostic = Path(args.out_dir)
                    diagnostic.mkdir(parents=True, exist_ok=True)
                    feasible_vertices = (
                        vertices.to(field.dtype)
                        + field[vertices[:, 0], vertices[:, 1], vertices[:, 2]]
                    )
                    np.savez_compressed(
                        diagnostic / f"failed_cycle{cycle}_color{color}.npz",
                        target=local_target.cpu().numpy(),
                        matrix=matrix.cpu().numpy(),
                        right=right.cpu().numpy(),
                        feasible_point=feasible_vertices.cpu().numpy(),
                        projected=projected.cpu().numpy(),
                    )
                    (diagnostic / f"failed_cycle{cycle}_color{color}.json").write_text(
                        json.dumps(solver_audit, indent=2), encoding="utf-8"
                    )
                    raise RuntimeError(
                        f"Color {color} local QP failed: {solver_audit}"
                    )
            else:
                for _ in range(24):
                    trial = base + step * (candidate - base)
                    candidate_objective = float(
                        objective(trial, target, args.smooth_weight).cpu()
                    )
                    trial_np = trial.cpu().numpy().astype(np.float32)
                    state, violating, _ = digital_certificate(
                        trial_np, args.reporting_floor, device="cpu"
                    )
                    if not np.any(violating) and candidate_objective <= base_objective:
                        field = trial
                        accepted = True
                        block_status = "updated"
                        break
                    step *= 0.5
            if not accepted and block_status != "numerical_noop":
                raise RuntimeError(f"Color {color} failed its certified QP update")
            blocks.append(
                {
                    "color": color,
                    "vertices": int(vertices.shape[0]),
                    "status": block_status,
                    "accepted": accepted,
                    "step": step,
                    "objective_before": base_objective,
                    "objective_after": candidate_objective if accepted else base_objective,
                    "objective_decrease": (
                        base_objective - candidate_objective if accepted else 0.0
                    ),
                    "minimum_detj": (
                        state["minimum_detj_10stencil"] if state is not None else None
                    ),
                    "solver": solver_audit,
                }
            )
        cycle_objective = float(objective(field, target, args.smooth_weight).cpu())
        field_np = field.cpu().numpy().astype(np.float32)
        state, violating, _ = digital_certificate(
            field_np, args.reporting_floor, device="cpu"
        )
        float64_minimum = independent_float64_minimum(field_np)
        optimization_float64_minimum = independent_float64_minimum(
            field.cpu().numpy()
        )
        cycle_step = 1.0
        cycle_status = "full_step"
        if args.certificate_granularity == "cycle" and (
            np.any(violating)
            or float64_minimum < args.reporting_floor
            or optimization_float64_minimum
            < args.detj_floor
            - args.optimization_certificate_tolerance
            or cycle_objective > cycle_start
        ):
            accepted_cycle = False
            for _ in range(24):
                cycle_step *= 0.5
                trial = cycle_base + cycle_step * (field - cycle_base)
                trial_objective = float(
                    objective(trial, target, args.smooth_weight).cpu()
                )
                trial_np = trial.cpu().numpy().astype(np.float32)
                trial_state, trial_violating, _ = digital_certificate(
                    trial_np, args.reporting_floor, device="cpu"
                )
                trial_float64_minimum = independent_float64_minimum(trial_np)
                trial_optimization_float64_minimum = independent_float64_minimum(
                    trial.cpu().numpy()
                )
                if (
                    not np.any(trial_violating)
                    and trial_float64_minimum >= args.reporting_floor
                    and trial_optimization_float64_minimum
                    >= args.detj_floor
                    - args.optimization_certificate_tolerance
                    and trial_objective <= cycle_start
                ):
                    field = trial
                    field_np = trial_np
                    state = trial_state
                    violating = trial_violating
                    float64_minimum = trial_float64_minimum
                    optimization_float64_minimum = (
                        trial_optimization_float64_minimum
                    )
                    cycle_objective = trial_objective
                    accepted_cycle = True
                    cycle_status = "backtracked"
                    break
            if not accepted_cycle:
                # A boundary point may admit no certified descent along the full-cycle
                # direction. Retaining the previous certified iterate is the exact
                # monotone coordinate-method no-op, not a feasibility failure.
                field = cycle_base
                field_np = field.cpu().numpy().astype(np.float32)
                state, violating, _ = digital_certificate(
                    field_np, args.reporting_floor, device="cpu"
                )
                float64_minimum = independent_float64_minimum(field_np)
                optimization_float64_minimum = independent_float64_minimum(
                    field.cpu().numpy()
                )
                cycle_objective = cycle_start
                cycle_step = 0.0
                cycle_status = "certificate_noop"
        if np.any(violating) or float64_minimum < args.reporting_floor:
            raise RuntimeError("Cycle lost the dual-precision reporting certificate")
        if (
            optimization_float64_minimum
            < args.detj_floor
            - args.optimization_certificate_tolerance
        ):
            raise RuntimeError("Cycle lost the internal float64 certificate")
        decrease = cycle_start - cycle_objective
        relative_decrease = decrease / max(abs(cycle_start), np.finfo(np.float64).tiny)
        history.append(
            {
                "cycle": cycle,
                "status": cycle_status,
                "cycle_step": cycle_step,
                "certified": not bool(np.any(violating)),
                "minimum_detj": state["minimum_detj_10stencil"],
                "independent_float64_minimum_detj": float64_minimum,
                "optimization_float64_minimum_detj": (
                    optimization_float64_minimum
                ),
                "objective": cycle_objective,
                "objective_decrease": decrease,
                "relative_objective_decrease": relative_decrease,
                "rmse_to_target": float(
                    torch.sqrt(torch.mean(torch.square(field - target))).cpu()
                ),
                "blocks": blocks,
            }
        )
        print(
            f"cycle {cycle}: objective={cycle_objective:.10g}, "
            f"relative={relative_decrease:.3e}, minJ={state['minimum_detj_10stencil']:.8f}",
            flush=True,
        )
        if (
            0.0 <= decrease <= args.objective_tolerance
            and relative_decrease <= args.relative_objective_tolerance
        ):
            break
    final_np = field.cpu().numpy().astype(np.float32)
    final_state, final_violating, _ = digital_certificate(
        final_np, args.reporting_floor, device="cpu"
    )
    final_float64_minimum = independent_float64_minimum(final_np)
    if np.any(final_violating) or final_float64_minimum < args.reporting_floor:
        raise RuntimeError("Final field lost the dual-precision reporting certificate")
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "composed_displacement.npy", final_np)
    final_objective = float(objective(field, target, args.smooth_weight).cpu())
    final_rmse = float(torch.sqrt(torch.mean(torch.square(field - target))).cpu())
    debug = {
        "args": vars(args),
        "algorithm": (
            f"KKT-audited {args.color_scheme}-color separable polyhedral coordinate "
            "projection with a finite-precision feasibility envelope"
        ),
        "color_count": color_count,
        "labels_used": False,
        "support_fraction": float(support.mean()),
        "runtime_seconds": time.perf_counter() - started,
        "initial_state": initial_state,
        "reporting_initial_state_before_margin_lift": reporting_initial_state,
        "margin_lift": margin_lift,
        "final_state": final_state,
        "final_independent_float64_minimum_detj": final_float64_minimum,
        "initial_objective": initial_objective,
        "final_objective": final_objective,
        "initial_rmse_to_target": initial_rmse,
        "final_rmse_to_target": final_rmse,
        "rmse_reduction_percent": 100.0 * (initial_rmse - final_rmse) / initial_rmse,
        "history": history,
    }
    (output / "debug.json").write_text(json.dumps(debug, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in debug.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
