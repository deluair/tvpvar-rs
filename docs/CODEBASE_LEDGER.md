# Codebase ledger

## Verified 2026-12-30 (US Eastern)

The workspace contains `tvpvar-core` (estimation and input) and `tvpvar-cli` (CSV output and the native timing driver). The [data manifest](../data/MANIFEST.md) records the source snapshots. The published [benchmark receipt](../benchmarks/results.json) uses UTC. A local rerun writes `target/results.json`.

| Location | Contract | Verification |
|---|---|---|
| core/src/input.rs | Headered or numeric CSV, JSON records or rows. Keep all time steps. Forward fill only on request. | Identical CSV and JSON estimates, missing-value rejection and explicit carry on the monthly panel |
| core/src/sv.rs | Joint coefficient walk, triangular rows and separate variance walks. Draw refreshed KSC indicators before volatility. Retain chain identity. | Gaussian smoothing moments, Bartlett prior mean, seeded parallel repeats, both correction modes and monthly two-chain diagnostics |
| core/src/dma.rs | Forecast before assimilation. Compare common leading outcomes across predictor subsets. Variance includes model disagreement. | Dense discounted solves and Gaussian scores, independent Python mixture means, weights, variances and log scores. The daily 49-series run returned 6,746 forecasts. |
| core/src/favar.rs | Standardize internally, restore policy units, exclude policy loading on slow indicators. Project before accumulating variance. | Banded versus dense solve, 102-column algebraic fixture, both estimators on 109 real indicators. Independent SciPy PCA policy responses and shares checked through month 12. |
| core/src/var.rs | Fixed-design SVD identifies all coefficient columns or returns a rank error. Covariance is equation-wise. | Statsmodels classical, HC0–HC3, HAC and CRV1 checks. Direct SciPy block adjustments for CRV2 and unscaled CRV3. Seed repeatability and positive SEs for the circular pairs bootstrap. |
| core/src/lib.rs | Intercept then newest lag first. Impact at zero. Direct division by the cumulative variance total. | Analytic two-lag recursion, companion powers, row sums and all-element comparisons |
| cli/src/main.rs | Zero-based date, variable and shock indices. Full SV paths or a selected date summary. | CLI calls from benchmarks/check.py including empirical replicates and malformed inputs |
| cli/src/bin/kernel.rs, benchmarks/reference.c | Six native workers on the recorded host. Buffers prepared before timing, worker launch and join inside. | Two warmups and nine samples per engine on each panel. Rust and C SHA-256 hashes agree. Largest absolute difference from batched NumPy was 2.4868995751603507e-14. |

Paths starting with core or cli are relative to `crates/tvpvar-`. Local `./scripts/verify.sh` passed on arm64 macOS with formatting, Clippy, nine release tests, CLI comparisons and the two measured workloads. Hosted workflows and tracked runner artifacts are forbidden.

## Resolved 2026-12-30

- Whole-path volatility correction stalled on the unemployment series in the monthly example. The KSC proxy now floors squared residuals only in the proposal. The target uses the actual Gaussian residual. A separate conditional Gaussian bridge slice sweep updates short blocks in exact mode. For seeds 17 and 19, 250 burn-in and 250 retained draws per chain, the first series' path acceptance changed from zero to 0.414. The last log variance had split R-hat 1.01684. This observation does not establish posterior convergence.
- The FAVAR measurement scale now uses the penalized residual sum of squares to avoid cancellation. Wide PCA tolerances use the larger dimension and the residual rank check precedes innovation Cholesky.
- Multiplying by the reciprocal of the variance total changed the analytic 5/6 result by one floating-point step. Both native implementations use direct division. The exact assertion remains in place.
- The former 123-window timing covered only the legacy quarterly fixture. The published record now uses the monthly and daily histories. The quarterly fixture remains a regression input.

## Scope and remaining limits

The stacked SV covariance grows quadratically in the number of coefficient states per date. CLI memory preflight is a lower bound. Covariance discounting uses a separable approximation. Bootstrap verification covers repeatability and finite positive standard errors, without a cross-engine bootstrap parity claim. Neither Gibbs convergence, full-sampler speed nor EViews output equivalence has been established. Rscript was absent from PATH on the recorded host.
