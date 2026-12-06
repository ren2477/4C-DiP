# Reproducing 4C-DiP

4C-DiP repairs a frozen displacement field. The repository provides the method, explicit paper parameter profiles, and selected numerical summaries. It does not distribute medical images, segmentations, or patient-derived displacement arrays. Dataset users must obtain MM-WHS, ACDC, and LPBA40 separately under their access terms.

## Input and output

The input is a NumPy displacement array with shape `(Z, Y, X, 3)`. Spatial axes and vector components both use `z, y, x` order, and values are in **grid voxels**. The transformation is `phi(q) = q + u(q)`: propagation samples the moving image at `q + u(q)` on the fixed grid. An absolute coordinate map, a normalized sampling grid, a physical `x,y,z` vector in millimeters, or an inverse field must be converted explicitly before use. Preserve image orientation, origin, and spacing separately when converting medical formats.

The frozen implementation loads and stores `float32` fields. Independent evaluation converts the stored values to `float64`. Images and labels do not enter the projection objective; they are needed only for anatomical evaluation and visualization. Archived intensity and label propagation use linear and nearest-neighbor pull sampling, respectively, with nearest-boundary extension.

```bash
fourcdip audit input.npy --output certificate.json
fourcdip repair input.npy --output results/example --device cpu --preset lpba
```

Repair writes `repaired.npy`, the compatible `composed_displacement.npy`, `certificate.json`, and `run.json` under the output directory. The `mmwhs` and `acdc` presets include free-vector initialization; `lpba` refines the anchor directly. The CPU command is suitable for a small synthetic smoke check. Its runtime is not a reproduction of a medical-case GPU benchmark.

The profiles in [`../configs/paper_protocol.json`](../configs/paper_protocol.json) document paper settings. They are not a promise of a `--config` CLI option. Keep explicit settings in `run.json`; historical low-level parser defaults differ from the final paper protocol.

## Certificate conventions

The ten stencil determinants are **raw signed triple products**. Do not divide them by reference tetrahedral determinants: identity is `1` for the eight axial stencils and `2` for the two diagonal stencils. The reporting condition is `D_T phi(q) >= epsilon` at every evaluated site and stencil, with `epsilon=0.01`. This is 1% and 0.5% of the axial and diagonal reference values.

The reporting floor `0.01`, free-vector search margin `0.002`, and internal lift `0.00015` are distinct. Refinement normally uses internal floor `0.01015`. Positive central-difference Jacobians alone do not establish this certificate. A raw stencil below `0.01` violates the reporting margin; a nonpositive raw stencil fails orientation.

Certify the **stored output** using both the production and independent float64 evaluators. Preserve their minima, violation counts, reporting floor, shape, dtype, and content hash. Production certification covers full arrays with the original padding rule. An interior-only affine check cannot replace that evaluation.

## Parameter and budget profiles

| Parameter | Complete repair | Matched solver control |
|---|---:|---:|
| Colors | 4 | 4 or 8; local QP uses 4 |
| Maximum cycles | 12 | 8 |
| Reporting/internal floor | 0.01 / 0.01015 | 0.01 / 0.01015 |
| Smoothness weight | 0.04 | 0.04 |
| Initial Hildreth sweeps / recovery cap | 120 / 960 | 120 / 960 |
| Primal / dual tolerance | 1e-12 / 1e-10 | 1e-12 / 1e-10 |
| KKT tolerance, MM-WHS/LPBA | 1e-8 | 1e-8 |
| KKT tolerance, ACDC | 1e-7 | 1e-7 |
| Envelope budget | 1e-9 | 1e-9 |
| Optimization-certificate tolerance | 1e-10 | 1e-10 |
| Support dilation / active threshold | 2 / 1e-4 voxels | 2 / 1e-4 voxels |
| Certificate granularity | cycle | cycle |
| Absolute / relative objective stopping | 1e-10 / 1e-6 | 0 / 0 |

Gaussian-anchor candidate sigmas are `0.5,0.75,1,1.5,2,3,4,5,8`, with identity as a fallback candidate. Complete benchmark runs generate fresh initializers and do not reuse an optional archived log-domain anchor. Anchor repair uses one dilation, weight sigma `1`, active step `0.05`, 12 certificate-refinement steps, and at most 200 iterations for MM-WHS/LPBA or 300 for ACDC. LPBA constructs an anchor at internal floor `0.01015`. MM-WHS/ACDC use the anchor stage at `0.01`, then free-vector initialization with 200 iterations, learning rate `0.001`, barrier weight `100000`, smoothness `0.04`, support dilation `2`, active threshold `1e-4`, evaluation interval `5`, and search margin `0.002`.

Within a matched case, all backends share the same fresh initializer, support, target, objective, and acceptance tolerances. Only the coloring or local backend changes. Disabling objective early stopping does not disable certificate safeguards or force a rejected step to be accepted. The external local-QP adapter is a separate numerical control; ordinary four-color repair selects the paper's Hildreth method.

## What the archived results reproduce

There are three distinct levels of reproduction:

1. Run certificate and repair checks on synthetic arrays or your own fields without medical data.
2. Reaggregate the included case-free numerical results and replot the anonymous paired RMSE data. This reproduces reported arithmetic, not medical inputs.
3. Obtain a dataset, reproduce preprocessing and an upstream registration model, then repair its frozen output. Regenerated upstream fields are new inputs unless their content hashes match archived fields; matching dataset and subject names alone does not establish an exact match.

The blind-spot audit has 168 method--case fields. The original repair pool has 129 fields; its 65 uncertified inputs comprise MM-WHS CA-EGIC20, ACDC TransMorph15, ACDC SyN21, and LPBA40 VoxelMorph9. The unified benchmark separately has 44 complete-pipeline jobs and 132 matched solver jobs. These are **176 jobs, not 176 distinct patients**. Separately reconstructed 58-field results are distinct from both pools. The original historical 58 input arrays are not claimed to be distributed or recoverable from this release.

| Paper item | Included evidence or reconstruction requirement |
|---|---|
| Table 1: frozen protocol | [`paper_protocol.json`](../configs/paper_protocol.json) |
| Table 2: original repair | Original stage/anatomy evaluation provenance; the included performance summaries do not remeasure all anatomy endpoints |
| Table 3: matched solvers | `kind=matched` rows in [`aggregate_numeric_results.csv`](../benchmarks/aggregate_numeric_results.csv), eight-cycle cap |
| Table 4: severe-case controls/ablation | Historical stress evidence; complete per-variant medical inputs are not distributed |
| Table 5: ACDC sensitivity | Historical repeated settings on 15 inputs; high-floor and fixed-ROI rules below must be retained |
| Table 6: complete cost | `kind=pipeline` rows in the same aggregate file, 12-cycle cap |
| Fig. 3: local anatomy | Requires locally obtained images, labels and original fields; panel arrays are excluded |
| Fig. 4: paired RMSE | [`figure4_paired_rmse.csv`](../benchmarks/figure4_paired_rmse.csv), 20/15 anonymous pairs |

Only the selected Table 3/6 aggregates and Fig. 4 pairs are included as numerical exports here. The table map does not claim that every other historical endpoint has a complete public reconstruction package.

## Statistics and units

Componentwise correction RMSE is `sqrt(mean((u_final-u_target)**2))` over all sites and three components, in voxels. It differs from a vector-norm correction quantile. Tables 2/4 display voxels; Tables 3/5 display `1000 * RMSE`. Exports keep unscaled voxel values. Table 2's reduction is the mean of per-case percentage reductions, not a ratio of cohort means. SyN's reduction uses its 21 repaired fields, while RMSE/Dice use all 50 fields and certification is `29/50 -> 50/50`. Changed vectors exceed `1e-4` voxels and are reported as a percentage.

Dice and its deltas use the `[0,1]` scale; HD95 uses millimeters. Average case-level summaries across cases and retain the original label sets. Paired-mean 95% intervals use 10,000 case-level bootstrap resamples. A source-centered historical correlation based on 168 Dice records is not a final 4C-DiP experiment across every source.

Local correction statistics use the original `epsilon=0.01` violation mask with two six-neighbor dilations. The original regional anatomy audit uses two 18-neighbor dilations. Do not interchange their denominators. Keep the original neighborhood fixed across epsilon settings. Near-floor statistics count stencil instances in the fixed original violating set, with an absolute cutoff `D <= 0.03`.

Table 5 certification retains all 15 inputs in each denominator. Continuous means use certified stored outputs: `n=14` at `epsilon=0.1`, `n=15` otherwise. The final high-floor result supersedes an earlier 13-success intermediate snapshot. Unequal high-floor local-solve budgets do not support a uniform runtime comparison.

Fig. 4 uses a shared log RMSE axis and case-paired lines. Two predeclared one-sided paired Wilcoxon tests (`final < initializer`) give `p=9.5367431640625e-7` for MM-WHS and `p=3.0517578125e-5` for ACDC. The 20/15 pairs all improve. Mean per-case reductions are `64.5539375%` and `19.5897981%`; ratios of the mean RMSEs give different values and are not the reported statistic. Anonymous indices preserve the pairs within this export and cannot be joined to external patient records.

## Timing and provenance

Complete-process time includes process startup, imports, image/field I/O, initialization, refinement, verification, and orchestration. Upstream registration, transfer, preflight hashing, and environment discovery are excluded. Stage times are case means. RAM/CUDA values are cohort maxima of stage-process peaks in GiB; CUDA allocated excludes driver/context. Cycles are median `[minimum, maximum]`.

The reported performance environment has an AMD EPYC 7542 CPU, an RTX 4090 GPU, four computation threads, a 24-GiB container RAM limit, PyTorch `2.7.1`, and CUDA `12.6`. Runtimes depend on the environment.

The original unified queue has 172 certified successes and four local-QP failures. The final reported aggregate retains the 172 successful records and replaces only those four failed local-QP jobs with separately verified recovery runs. Two replacements belong to MM-WHS and two to ACDC. They preserve frozen sources, hardware, initializers, supports, targets, and outer schedules; the local backend adds failure-only rank-aware residual recovery. Keep this attempt-level distinction when interpreting the QP row. Running one revised backend on every job constitutes a new experiment. [`result_provenance.json`](../benchmarks/result_provenance.json) records this scope and backend identities without private execution paths.

## Synthetic known-truth protocol

The historical known-truth experiment uses nine sinusoidal truth fields of shape `(32,36,32,3)`, amplitude `0.15` voxels, and generator seed `20261025`. Each receives localized reflections of amplitude `1.5`, `2`, and `3`, giving 27 perturbations. Injection axes cycle across components and centers stay at least eight voxels from the boundary. The fixed measurement ROI is a radius-four sphere around the injection site.

The experiment uses Gaussian/identity anchor selection and local repair, followed by eight-cycle four-color refinement with smoothness `0.04`, 120 initial dual sweeps, support dilation `2`, and internal/reporting floors `0.01015/0.01`. Truth and measurement errors never enter repair selection or stopping. The independent NumPy volume oracle is checked against float64 stencil evaluation and self-comparison gives zero error. Uncertainty resamples nine fixture means, because three perturbations share each fixture.

Archived volume-error means are `54.7276 -> 40.7311 -> 50.3257%` and strain Frobenius-error means are `0.5074 -> 0.3699 -> 0.4661` (corrupted input -> initializer -> final). All 27 final fields certify. Refinement optimizes fidelity to the corrupted frozen input; initialization is closer to truth in this experiment. This is a synthetic mechanism check, not evidence of clinical strain accuracy. The protocol is recorded here; a small repository smoke example is not automatically the complete historical 27-run experiment.

## Remaining reproduction requirements

Full medical end-to-end reproduction still requires verified dataset access, preprocessing transforms, upstream checkpoints, fold assignments, and generation recipes. Those requirements must be checked individually before a release claims to recreate every historical input or endpoint. Original anatomy and preservation metrics retain their original evaluation provenance; current performance runs are not presented as fresh measurements of every Dice/HD95 value. Numerical hashes identify withheld arrays but do not supply them.
