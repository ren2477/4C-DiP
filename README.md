# 4C-DiP

[![Tests](https://github.com/ren2477/4C-DiP/actions/workflows/tests.yml/badge.svg)](https://github.com/ren2477/4C-DiP/actions/workflows/tests.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**Low-Distortion Repair of Discrete Orientation Reversals in Dense Deformation Fields**  
Accepted at **AAAI 2027**.

Zijian Ren*, Qiongwen Zhang*, Weijie Wang, Yafei Zhang, Mingrui Ma  
*Equal contribution. Weijie Wang and Mingrui Ma are corresponding authors.

4C-DiP repairs a frozen dense registration field without retraining its upstream model.
It combines certified initialization, independent convex updates under a minimal
four-color partition, KKT checks and recertification of the exported field.

The certificate concerns the specified ten discrete tetrahedral stencils. It does
not assert global injectivity or validity under every continuous interpolant.

## Installation

Python 3.9 or later. Python 3.11 is a suitable starting point.

```bash
git clone https://github.com/ren2477/4C-DiP.git
cd 4C-DiP
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Install a PyTorch build appropriate for your CPU/CUDA environment before the last
command when needed. The paper's server measurements used PyTorch 2.7.1/CUDA 12.6,
an RTX 4090, an AMD EPYC 7542 and four computation threads.

## Quick start

Run a small generated example, with no medical data download:

```bash
fourcdip demo --output runs/demo --cycles 2
pytest -q
```

The example validates the implementation; its results are not cohort measurements
from the paper. For a full field:

```bash
fourcdip audit input.npy --output certificate.json
fourcdip repair input.npy --output runs/case --preset mmwhs --device cuda
```

`audit` exits with status 1 when the field fails certification. `repair` writes
`repaired.npy`, `composed_displacement.npy`, `certificate.json` and `run.json`.
The output includes the selected protocol, stage times and displacement RMSE.

## Array convention

| Property | Convention |
| --- | --- |
| Shape | `(Z, Y, X, 3)` |
| Last-axis components | `(u_z, u_y, u_x)` |
| Units | Voxels on the field's sampling grid |
| Transform | `phi(x) = x + u(x)` |
| Stored field | `float32`; independently re-evaluated in `float64` |
| Boundary | Replicate boundary displacement, preserving the original query coordinate |

A millimetre-valued field or a different channel order must be converted first.
For image/label propagation, retain the upstream grid geometry and sampling direction.

## Paper protocols

The public interface explicitly supplies the paper settings. Historical standalone
research scripts retain their original defaults; invoke them with the explicit
arguments in the reproduction documentation.

| Setting | Complete repair |
| --- | --- |
| Colors | 4 |
| Reporting floor | `0.01` |
| Internal floor | `0.01015` |
| Correction smoothness | `0.04` |
| Maximum cycles | 12 |
| Dual sweeps / retry | 120 / 960 |
| Certificate acceptance | Serialized float32 production check and independent float64 check |

The `mmwhs` and `acdc` presets include free-vector initialization; `lpba` refines
the anchor-direction initializer directly. Already certified inputs are preserved
without a refinement step. CPU and CUDA are supported by the array interface;
floating-point paths can differ, so exported fields are audited again.

Matched solver controls in the paper use an **eight-cycle budget**, distinct from
the complete-pipeline protocol above. See [reproducibility](docs/reproducibility.md)
and [machine-readable settings](configs/paper_protocol.json).

## Python API

```python
import numpy as np
from fourcdip.api import audit, repair

field = np.load("input.npy", allow_pickle=False)
before = audit(field)
result = repair(field, "runs/case", preset="lpba", device="cpu")
```

## Code and results

| Directory | Contents |
| --- | --- |
| `src/fourcdip/` | Array API, CLI and ported frozen solver |
| `src/fourcdip/_vendor/` | Attributed ten-stencil implementation |
| `configs/` | Explicit cohort and comparison protocols |
| `benchmarks/` | Anonymized scalar results and paired RMSE data |
| `tests/` | Geometric, coloring, convex-projection and serialization checks |
| `docs/` | Reproduction scope, data requirements and provenance |

Medical images, segmentations, deformation arrays and upstream model weights are
obtained separately under their respective dataset/model terms. The reproduction
document identifies which archived evidence is included and what additional inputs
are required. The 168-field audit, 65 original repairs, 58 reconstructed fields and
44-case timing/comparison study are separate populations.

## Citation

```bibtex
@inproceedings{ren2027fourcdip,
  title={4C-DiP: Low-Distortion Repair of Discrete Orientation Reversals in Dense Deformation Fields},
  author={Ren, Zijian and Zhang, Qiongwen and Wang, Weijie and Zhang, Yafei and Ma, Mingrui},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

Please also cite the ten-stencil criterion and evaluation implementation:

> Liu, Y.; Chen, J.; Wei, S.; Carass, A.; and Prince, J. L. (2024).
> On Finite Difference Jacobian Computation in Deformable Image Registration.
> *International Journal of Computer Vision*, 132, 3678–3688.
> [doi:10.1007/s11263-024-02047-1](https://doi.org/10.1007/s11263-024-02047-1).

## License

GPL-3.0-only. See [LICENSE](LICENSE) and
[third-party attribution and modification notes](THIRD_PARTY_NOTICES.md).

