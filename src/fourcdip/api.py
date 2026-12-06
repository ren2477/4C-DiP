"""Array-only auditing and repair of dense pull displacement fields.

Arrays use (Z, Y, X, 3), voxel units and component order (z, y, x).
This portable facade excludes registration, image resampling and label metrics.
The retained solver modules and their mathematical updates are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from importlib import metadata as import_metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from ._core.digital_certificate_repair import (
    digital_certificate,
    repair_field,
    select_anchor,
)
from ._free_vector import free_vector_projection


_GAUSSIAN_SIGMAS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0)
_PRESETS = {
    "mmwhs": {"anchor_iterations": 200, "anchor_floor": "reporting", "kkt_tolerance": 1e-8, "free_vector": True},
    "acdc": {"anchor_iterations": 300, "anchor_floor": "reporting", "kkt_tolerance": 1e-7, "free_vector": True},
    "lpba": {"anchor_iterations": 200, "anchor_floor": "internal", "kkt_tolerance": 1e-8, "free_vector": False},
}


def _as_field(displacement: np.ndarray, *, name: str = "displacement") -> np.ndarray:
    if not isinstance(displacement, np.ndarray):
        raise TypeError(f"{name} must be a NumPy ndarray.")
    if displacement.ndim != 4 or displacement.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (Z, Y, X, 3).")
    if any(size < 3 for size in displacement.shape[:3]):
        raise ValueError(f"{name} must have at least three samples on every spatial axis.")
    if not np.issubdtype(displacement.dtype, np.floating):
        raise TypeError(f"{name} must have a floating-point dtype.")
    if not np.isfinite(displacement).all():
        raise ValueError(f"{name} must contain only finite values.")
    with np.errstate(over="ignore", invalid="ignore"):
        stored = np.array(displacement, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(stored).all():
        raise ValueError(f"{name} must remain finite when stored as float32.")
    return stored


def _epsilon(value: float) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("epsilon must be a positive finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError("epsilon must be a positive finite number.") from error
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("epsilon must be a positive finite number.")
    return result


def audit(displacement: np.ndarray, epsilon: float = 0.01) -> dict:
    """Certify the float32 stored representation with two ten-stencil checks.

    A passing result requires both the production float32 evaluator and the
    independent float64 evaluator to meet epsilon. This is a local discrete
    orientation certificate, not a global injectivity or clinical guarantee.
    """
    # Defer this import so a public __init__ importing the API does not preload
    # the module subsequently executed by the refinement subprocess's -m call.
    from ._core.polyhedral_colored_projection import independent_float64_minimum

    field = _as_field(displacement)
    floor = _epsilon(epsilon)
    production, violating, _ = digital_certificate(field, floor, device="cpu")
    precise = independent_float64_minimum(field)
    minima = [production["minimum_detj_10stencil"], precise]
    minima.extend(production["per_stencil_minimum_detj"].values())
    if not all(math.isfinite(float(value)) for value in minima):
        raise ValueError("The displacement produces non-finite stencil determinants.")
    return {
        "certified": bool(not np.any(violating) and precise >= floor),
        "epsilon": floor,
        "shape": list(field.shape),
        "units": "voxels",
        "components": ["z", "y", "x"],
        "stored_dtype": "float32",
        "production": production,
        "independent_float64_minimum": precise,
    }


def _write_json(path: Path, value: dict) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _rmse(field: np.ndarray, target: np.ndarray) -> float:
    correction = field.astype(np.float64) - target.astype(np.float64)
    return float(np.sqrt(np.mean(np.square(correction))))


def _source_hashes() -> dict:
    base = Path(__file__).resolve().parent
    paths = [base / "api.py", base / "_free_vector.py"]
    paths.extend((base / "_core").glob("*.py"))
    paths.extend((base / "_vendor" / "digital_diffeomorphism").glob("*.py"))
    return {
        path.relative_to(base).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def _environment() -> dict:
    try:
        version = import_metadata.version("fourcdip")
    except import_metadata.PackageNotFoundError:
        version = "source-tree"
    return {
        "package_version": version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
    }


@contextmanager
def _thread_limit(threads: int):
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _refine(
    target: np.ndarray,
    feasible: np.ndarray,
    output: Path,
    *,
    device: str,
    epsilon: float,
    cycles: int,
    kkt_tolerance: float,
    threads: int,
) -> tuple[np.ndarray, dict]:
    """Invoke the retained refinement main in a fresh Python process."""
    refinement = output / "refinement"
    refinement.mkdir()
    with TemporaryDirectory(prefix=".fourcdip-inputs-", dir=str(output)) as temporary:
        temporary_path = Path(temporary)
        target_dir = temporary_path / "target"
        feasible_dir = temporary_path / "feasible"
        target_dir.mkdir()
        feasible_dir.mkdir()
        np.save(target_dir / "composed_displacement.npy", target, allow_pickle=False)
        np.save(feasible_dir / "composed_displacement.npy", feasible, allow_pickle=False)
        arguments = {
            "target_dir": target_dir,
            "feasible_dir": feasible_dir,
            "out_dir": refinement,
            "detj_floor": epsilon + 0.00015,
            "reporting_floor": epsilon,
            "smooth_weight": 0.04,
            "cycles": cycles,
            "dual_sweeps": 120,
            "primal_tolerance": 1e-12,
            "dual_tolerance": 1e-10,
            "kkt_tolerance": kkt_tolerance,
            "envelope_budget": 1e-9,
            "optimization_certificate_tolerance": 1e-10,
            "support_dilation": 2,
            "active_threshold": 1e-4,
            "color_scheme": "four",
            "certificate_granularity": "cycle",
            "objective_tolerance": 1e-10,
            "relative_objective_tolerance": 1e-6,
            "device": device,
        }
        command = [sys.executable, "-m", "fourcdip._core.polyhedral_colored_projection"]
        for key, value in arguments.items():
            command.extend(("--" + key, str(value)))
        environment = os.environ.copy()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            environment[name] = str(threads)
        # This also supports an uninstalled source checkout without changing
        # the retained core's imports or the parent process's sys.path.
        source_parent = str(Path(__file__).resolve().parent.parent)
        inherited_path = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = source_parent + (os.pathsep + inherited_path if inherited_path else "")
        with (output / "refinement.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=False)
        if process.returncode:
            raise RuntimeError(f"Refinement failed with exit code {process.returncode}; see {output / 'refinement.log'}.")
    result = _as_field(np.load(refinement / "composed_displacement.npy", allow_pickle=False), name="refinement output")
    debug = json.loads((refinement / "debug.json").read_text(encoding="utf-8"))
    return result, debug


def repair(
    displacement: np.ndarray,
    output_dir: str | os.PathLike,
    *,
    preset: str = "mmwhs",
    device: str = "auto",
    epsilon: float = 0.01,
    cycles: int = 12,
    free_vector: bool = True,
    initializer: np.ndarray | None = None,
    threads: int = 4,
) -> dict:
    """Repair a field and write float32 arrays, a certificate and run metadata.

    The output directory must be absent or empty. Presets use the final paper's
    parameters: mmwhs/acdc include the 200-step free-vector initialization;
    lpba uses anchor-direction initialization without free-vector search.
    Setting free_vector=False disables that stage for mmwhs/acdc. A supplied
    initializer must already pass both reporting checks and skips all anchor
    and free-vector stages. Refinement always performs its frozen margin lift.

    An input passing both reporting checks is saved as a certified no-op.
    CPU and CUDA use the same objectives and safeguards; bitwise equivalence
    to the paper's GPU execution is not claimed. This is a portable NPY facade,
    not an upstream registration pipeline or a clinical evaluation protocol.
    """
    started = time.perf_counter()
    target = _as_field(displacement)
    floor = _epsilon(epsilon)
    if floor + 0.00015 >= 1.0:
        raise ValueError("epsilon + the 0.00015 internal margin must be below 1 for the identity anchor.")
    if preset not in _PRESETS:
        raise ValueError("preset must be 'mmwhs', 'acdc' or 'lpba'.")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu' or 'cuda'.")
    if not isinstance(cycles, (int, np.integer)) or isinstance(cycles, (bool, np.bool_)) or cycles < 1:
        raise ValueError("cycles must be a positive integer.")
    if not isinstance(threads, (int, np.integer)) or isinstance(threads, (bool, np.bool_)) or threads < 1:
        raise ValueError("threads must be a positive integer.")
    if not isinstance(free_vector, (bool, np.bool_)):
        raise TypeError("free_vector must be boolean.")
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if resolved_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    supplied = _as_field(initializer, name="initializer") if initializer is not None else None
    if supplied is not None and supplied.shape != target.shape:
        raise ValueError("initializer must have the same shape as displacement.")
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"output_dir must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    profile = _PRESETS[preset]
    use_free_vector = bool(free_vector and profile["free_vector"] and supplied is None)
    config = {
        "preset": preset,
        "device_requested": device,
        "device": resolved_device,
        "epsilon": floor,
        "internal_floor": floor + 0.00015,
        "cycles": int(cycles),
        "threads": int(threads),
        "free_vector_requested": bool(free_vector),
        "free_vector": use_free_vector,
        "initializer": "provided" if supplied is not None else "generated",
        "anchor_iterations": profile["anchor_iterations"],
        "anchor_floor": floor + 0.00015 if profile["anchor_floor"] == "internal" else floor,
        "kkt_tolerance": profile["kkt_tolerance"],
        "smooth_weight": 0.04,
        "support_dilation": 2,
        "active_threshold": 1e-4,
        "color_scheme": "four",
        "dual_sweeps": 120,
        "retry_dual_sweeps": 960,
        "primal_tolerance": 1e-12,
        "dual_tolerance": 1e-10,
        "envelope_budget": 1e-9,
        "optimization_certificate_tolerance": 1e-10,
        "certificate_granularity": "cycle",
        "objective_tolerance": 1e-10,
        "relative_objective_tolerance": 1e-6,
    }
    stage_seconds = {name: 0.0 for name in ("input_audit", "anchor_selection", "anchor_repair", "free_vector", "refinement", "final_verification")}
    run = {
        "status": "running",
        "certified": False,
        "config": config,
        "stage_seconds": stage_seconds,
        "rmse_to_target": {"input": 0.0},
        "metadata": {
            "scope": "Dense displacement-field repair only; upstream registration, images, labels and clinical metrics are excluded.",
            "facade": "Portable NPY facade around frozen 4C-DiP algorithms; CPU/CUDA bitwise equivalence is not claimed.",
            "units": "voxels",
            "components": ["z", "y", "x"],
            "mapping": "Pull displacement: phi(x) = x + u(x).",
            "environment": _environment(),
            "source_sha256": _source_hashes(),
        },
        "outputs": {
            "repaired": str(output / "repaired.npy"),
            "composed_displacement": str(output / "composed_displacement.npy"),
            "certificate": str(output / "certificate.json"),
            "run": str(output / "run.json"),
        },
    }
    try:
        with _thread_limit(int(threads)):
            checkpoint = time.perf_counter()
            input_certificate = audit(target, floor)
            run["input_certificate"] = input_certificate
            if supplied is not None:
                provided_certificate = audit(supplied, floor)
                if not provided_certificate["certified"]:
                    raise ValueError("initializer must pass both reporting-floor certificates.")
                run["provided_initializer_certificate"] = provided_certificate
            stage_seconds["input_audit"] = time.perf_counter() - checkpoint
            if input_certificate["certified"]:
                result = target.copy()
                run["status"] = "certified_noop"
                run["stages_executed"] = []
                run["rmse_to_target"]["initializer"] = 0.0
            else:
                if supplied is not None:
                    feasible = supplied
                    run["initialization"] = {"route": "provided_initializer", "free_vector_executed": False}
                    run["stages_executed"] = ["provided_initializer"]
                else:
                    checkpoint = time.perf_counter()
                    anchor, anchor_name, anchor_audit = select_anchor(
                        target, None, sigmas=list(_GAUSSIAN_SIGMAS),
                        detj_floor=config["anchor_floor"], certificate_device="cpu",
                    )
                    stage_seconds["anchor_selection"] = time.perf_counter() - checkpoint
                    checkpoint = time.perf_counter()
                    feasible, _, history, route = repair_field(
                        target, anchor, detj_floor=config["anchor_floor"],
                        dilation_iterations=1, weight_sigma=1.0, active_step=0.05,
                        max_iterations=profile["anchor_iterations"], certificate_refinement_steps=12,
                        repair_priority=None, certificate_device="cpu", certificate_cpu_tail_voxels=0,
                    )
                    stage_seconds["anchor_repair"] = time.perf_counter() - checkpoint
                    run["initialization"] = {
                        "route": route, "selected_anchor": anchor_name,
                        "anchor_audit": anchor_audit, "history": history,
                        "gaussian_sigmas": list(_GAUSSIAN_SIGMAS),
                        "free_vector_executed": use_free_vector,
                    }
                    run["stages_executed"] = ["anchor_selection", "anchor_repair"]
                    run["rmse_to_target"]["anchor"] = _rmse(feasible, target)
                    if use_free_vector:
                        checkpoint = time.perf_counter()
                        feasible, free_vector_debug = free_vector_projection(
                            target, feasible, detj_floor=floor, device=resolved_device,
                        )
                        stage_seconds["free_vector"] = time.perf_counter() - checkpoint
                        run["initialization"]["free_vector"] = free_vector_debug
                        run["rmse_to_target"]["free_vector"] = _rmse(feasible, target)
                        run["stages_executed"].append("free_vector")
                run["rmse_to_target"]["initializer"] = _rmse(feasible, target)
                checkpoint = time.perf_counter()
                result, refinement_debug = _refine(
                    target, feasible, output, device=resolved_device, epsilon=floor,
                    cycles=int(cycles), kkt_tolerance=profile["kkt_tolerance"], threads=int(threads),
                )
                stage_seconds["refinement"] = time.perf_counter() - checkpoint
                run["refinement"] = refinement_debug
                run["stages_executed"].append("refinement")
                run["status"] = "complete"
            checkpoint = time.perf_counter()
            np.save(output / "repaired.npy", result.astype(np.float32), allow_pickle=False)
            np.save(output / "composed_displacement.npy", result.astype(np.float32), allow_pickle=False)
            stored = np.load(output / "repaired.npy", allow_pickle=False)
            alias = np.load(output / "composed_displacement.npy", allow_pickle=False)
            if stored.dtype != np.float32 or alias.dtype != np.float32 or not np.array_equal(stored, alias):
                raise RuntimeError("Stored output arrays do not match the required float32 representation.")
            certificate = audit(stored, floor)
            _write_json(output / "certificate.json", certificate)
            if not certificate["certified"]:
                raise RuntimeError("The stored output failed production/float64 reporting certification.")
            stage_seconds["final_verification"] = time.perf_counter() - checkpoint
            run["certificate"] = certificate
            run["certified"] = True
            run["rmse_to_target"]["final"] = _rmse(stored, target)
            initial_rmse = run["rmse_to_target"]["initializer"]
            run["rmse_reduction_percent"] = (
                100.0 * (initial_rmse - run["rmse_to_target"]["final"]) / initial_rmse
                if initial_rmse > 0.0 else 0.0
            )
            run["output_sha256"] = {
                name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                for name in ("repaired.npy", "composed_displacement.npy")
            }
    except Exception as error:
        run["status"] = "failed"
        run["certified"] = False
        run["error"] = {"type": type(error).__name__, "message": str(error)}
        stage_seconds["total"] = time.perf_counter() - started
        _write_json(output / "run.json", run)
        raise
    stage_seconds["total"] = time.perf_counter() - started
    _write_json(output / "run.json", run)
    return run
