"""Jacobian utilities for dense displacement fields.

Project convention:
  - image/displacement arrays are stored as (Z, Y, X)
  - disp[..., 0] is displacement along array axis 0 (Z)
  - disp[..., 1] is displacement along array axis 1 (Y)
  - disp[..., 2] is displacement along array axis 2 (X)
  - displacement units are voxels
"""

import numpy as np

ARRAY_ORDER = "ZYX"
COMPONENT_ORDER = "ZYX"
DISPLACEMENT_UNIT = "voxel"


def _validate_disp(disp):
    disp = np.asarray(disp)
    if disp.ndim != 4 or disp.shape[-1] != 3:
        raise ValueError(
            "Expected displacement shape (Z, Y, X, 3) with components ordered ZYX; "
            f"got {disp.shape}."
        )
    return disp


def jacobian_determinant(disp):
    """Return det(I + grad(disp)) for a ZYX voxel displacement field."""
    disp = _validate_disp(disp).astype(np.float32, copy=False)
    grads = [np.gradient(disp, axis=axis) for axis in range(3)]
    jac = np.zeros(disp.shape[:3] + (3, 3), dtype=np.float32)
    for component in range(3):
        for axis in range(3):
            jac[..., component, axis] = grads[axis][..., component]
    for axis in range(3):
        jac[..., axis, axis] += 1.0
    return np.linalg.det(jac)


def jacobian_stats(disp):
    """Return folding ratio and sigma(log detJ) for positive determinants."""
    detj = jacobian_determinant(disp)
    fold_ratio = float((detj <= 0).mean())
    valid = detj > 0
    sigma_logj = float(np.std(np.log(detj[valid]))) if valid.any() else float("nan")
    return fold_ratio, sigma_logj
