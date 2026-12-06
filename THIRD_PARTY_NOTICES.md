# Third-party attribution

## Digital Diffeomorphism

- Upstream: https://github.com/yihao6/digital_diffeomorphism
- Frozen revision: `da59e2dcdbc1024aa3161b4db18f071a0e6cb699`
- Copyright: 2023 Yihao Liu and upstream contributors, as recorded in source headers.
- License: GNU General Public License, version 3. The complete upstream license
  accompanies the vendored package in `src/fourcdip/_vendor/digital_diffeomorphism/LICENSE.md`.

The vendored Python modules retain their attribution. Import prefixes are adapted
to the internal package namespace. The derivative-stencil implementations in
`_core/audit_colored_affinity_precision.py` and `_core/digital_certificate_polish.py`
adapt the upstream determinant construction, including a dtype-preserving evaluator
for independent float64 audits. They are distributed under the same GPLv3 terms.

Associated publication: Liu, Y.; Chen, J.; Wei, S.; Carass, A.; and Prince, J. L.
(2024). On Finite Difference Jacobian Computation in Deformable Image Registration.
International Journal of Computer Vision, 132, 3678–3688.
https://doi.org/10.1007/s11263-024-02047-1

## 4C-DiP code

Copyright (C) 2026 4C-DiP authors.

Modified for this public release by the 4C-DiP authors on **2026-12-06**:
package-relative imports, the documented determinant adaptations and the portable
array/command-line interfaces described below.

The public package adds relative imports, a portable array/file interface, explicit
paper-protocol defaults, CPU support for the free-vector interface and handling of
already-certified inputs. The migrated frozen solver's mathematical function bodies
are preserved. Source hashes and adaptation details are recorded in
`docs/code_provenance.json`.

## External dependencies

NumPy, SciPy, PyTorch, SimpleITK, nibabel and pytest are installed separately through
their package distributions. Their licenses remain with their respective projects.
Datasets, images, segmentations, model weights and unlicensed external baseline
implementations are not part of this source distribution.

