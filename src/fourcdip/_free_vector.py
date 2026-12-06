"""Portable array facade for the frozen free-vector initialization.

The optimization and production-certificate selection follow the frozen
minimum_distortion_projection main loop. Only I/O, device selection and
bookkeeping are adapted; CPU and CUDA are not claimed to be bitwise equal.
Digital-Jacobian stencil provenance is documented in the retained core modules
and THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from ._core.digital_certificate_polish import torch_digital_determinants
from ._core.digital_certificate_repair import DIGITAL_KEYS, digital_certificate
from ._core.minimum_distortion_projection import correction_smoothness


def free_vector_projection(
    target: np.ndarray,
    feasible: np.ndarray,
    *,
    detj_floor: float = 0.01,
    device: str = "cpu",
) -> tuple[np.ndarray, dict]:
    """Run the paper's 200-step free-vector search on validated float32 arrays.

    This internal function keeps the original production-float32 acceptance
    rule; refinement subsequently performs margin lift and dual certification.
    Its caller validates shapes, finite values and the final stored output.
    """
    args = SimpleNamespace(
        detj_floor=detj_floor,
        search_margin=0.002,
        iterations=200,
        learning_rate=0.001,
        barrier_weight=100000.0,
        smooth_weight=0.04,
        support_dilation=2,
        active_threshold=1e-4,
        evaluation_interval=5,
    )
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
    device = torch.device(device)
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
            "optimization_minimum_detj": float(minimum.detach().cpu()),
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

    debug["optimization_device"] = str(device)
    debug["facade_scope"] = (
        "Portable NPY-only extraction of the frozen free-vector loop; "
        "images, labels and clinical metrics are excluded."
    )
    return best.astype(np.float32, copy=False), debug
