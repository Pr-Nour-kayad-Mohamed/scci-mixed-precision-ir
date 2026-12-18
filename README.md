# Mixed-precision iterative refinement for SPD systems (CPU, synthetic spectra)

Status: limited results. No claim is made for EHK-SCCI, MKK-Z-001 or Ollivier-Ricci operators.

Contents: `src/slow_modes_ir_vs_gmresir.py` (run `python src/slow_modes_ir_vs_gmresir.py main` or `control`), `results/slow_modes_results.txt`, `SHA256SUMS`.

Setup: dense SPD matrices, n=1500, spectrum = bulk uniform in [1,4] plus k slow modes down to 4/kappa, k in {5,50}, kappa in {1e8,1e10,1e12}, 3 seeds, shared Colab CPU. Timings are noisy and not used for conclusions.

Findings (this family only)
- kappa 1e8: plain IR converges in 5/6 cases, GMRES-IR in 6/6 (no shift needed).
- kappa 1e10: plain IR fails 6/6 (5 factorization failures, 1 stagnation); GMRES-IR converges 6/6, 5 of them with shift sigma=1e-7.
- Control with the same shift sigma=1e-7: plain IR stagnates 12/12, so GMRES-IR's gain at kappa 1e10 is not due to the shift alone.
- kappa 1e12: GMRES-IR converges 1/6 with progressive shift (sigma=0 case), 0/6 with forced sigma=1e-7.
- At kappa 1e10 with shift, GMRES-IR needed about 7-12 inner iterations per slow mode (5 cases); this is an observation, not a law.

Not established: real operators, dependence on n and seeds, cause of the kappa 1e12 failures for k=5, GPU or lower-precision behaviour.

## Archive

Version archivée : https://doi.org/10.5281/zenodo.25373436 (v0.1.0, tag mpir-v0.1.0).
Toutes versions : https://doi.org/10.5281/zenodo.25373435
SHA-256 de l'archive zip : f3a59582a08a329e8900ada523eb427b73abd9f9fd51164acb5e978c60e159c8
(Les empreintes de SHA256SUMS concernent les fichiers de la v0.1.0.)
