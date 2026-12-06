# Numerical evidence

These files contain selected numerical exports for the paper, without medical arrays or original patient identifiers.

| File | Contents |
|---|---|
| `aggregate_numeric_results.csv` / `.json` | Twelve cohort/kind/backend groups for Tables 3 and 6 |
| `figure4_paired_rmse.csv` | Thirty-five anonymous initializer/final RMSE pairs for Fig. 4 |
| `figure4_statistics.json` | Cohort means, mean per-case reduction, and paired test statistics |
| `result_provenance.json` | Job counts, attempt/replacement scope, backend identities, and measurement environment |

The aggregate contains **44 complete-pipeline jobs and 132 matched solver jobs on the same 44 inputs**. It does not represent 176 independent cases. Complete runs use a 12-cycle cap with absolute/relative stopping tolerances `1e-10/1e-6`; matched runs use an eight-cycle cap and zero objective tolerances.

The original queue recorded 172 successes and four local-QP failures. The final aggregate keeps the 172 successes and uses four separately certified failure-only QP replacements, two for MM-WHS and two for ACDC. The replacements preserve the target, initializer, support, source algorithms, hardware, and outer schedule while adding rank-aware residual recovery in the external backend. The aggregate therefore preserves the actual measured attempts; it does not claim that a single revised backend was rerun on all jobs.

RMSE is componentwise displacement correction in **voxels**, without the `1000` display multiplier used by Table 3. Time is in seconds. `peak_RAM_GiB` and `peak_CUDA_allocated_GiB` are maxima of stage-process peaks across each cohort; they are not averages. CUDA excludes driver/context allocation. Stage times are means in seconds, and `cycles_range` / `cycles_min,cycles_max` report executed cycle limits. Complete job wall time includes orchestration, so it need not equal the sum of mean stage times. Empty optional CSV cells mean the quantity is not exported for that group, not zero.

The JSON groups retain these source fields: `cohort`, `kind`, `backend`, `planned`, `certified`, `failed`, `complete_cohort`, `successful_subset_n`, `rmse_voxels`, `mean_seconds`, `peak_RAM_GiB`, `peak_CUDA_allocated_GiB`, `cycles_median`, `cycles_range`, and, for complete-pipeline groups, `mean_initializer_rmse_voxels`, `mean_per_case_reduction_percent`, `stage_means_seconds`. The CSV flattens the cycle range and the four stage-time fields.

The paired CSV retains only cohort and RMSE values. `case_index` is an anonymous sequential index within a cohort, meaningful only inside this export. It preserves pairing and provides no join key to an external medical record. The initializer column corresponds to the original `feasible_initializer_rmse_voxels` field; source paths, original identifiers, and debug-file hashes are removed.

Fig. 4 reductions average `(initializer - final) / initializer * 100` over cases. They are not computed from the ratio of cohort means. The original-evaluation paired data are retained separately from the fresh performance benchmark; tiny floating-point differences do not justify mixing their provenance.

These exports support numerical reaggregation and plotting. They do not supply the historical input fields, full anatomical endpoints, sensitivity-grid records, or every severe-case control needed for end-to-end reproduction. See [`../docs/reproducibility.md`](../docs/reproducibility.md) for the paper map, array conventions, and remaining requirements.
