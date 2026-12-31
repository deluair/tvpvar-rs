# Codebase ledger

## Verified 2026-12-30

| Location | Contract | Evidence |
|---|---|---|
| core/src/sv.rs | Joint coefficient walk, triangular rows, independent log-variance walks. Sample updated indicators before volatility. | Gaussian smoothing first and second moments, Bartlett prior mean, repeatable parallel chains and both correction modes |
| core/src/dma.rs | Forecast before assimilation. Compare common target marginals for differing predictor sets. | Dense discounted normal equations, Gaussian scores, odds, subset and lookahead checks |
| core/src/favar.rs | Policy last. Standardize internally, rescale responses on return. | Dense vs banded Gaussian solve, 102-column orthogonal basis, SciPy policy response comparison |
| core/src/lib.rs | Intercept then newest lag first. Impact at zero. Shares sum to one by response. | Analytic lag recursion, companion powers and byte parity |
| cli/src/main.rs | Headerless numeric input. Zero-based row, shock and response indices. | All four modes exercised by benchmarks/check.py |
| cli/src/bin/kernel.rs | In-process timings, I/O outside timer. | Two warmups and nine samples per implementation in [results](../benchmarks/results.json) |

Paths above are relative to `crates/tvpvar-`. Local receipt from `scripts/verify.sh` on macOS arm64, exit 0. Nine release tests passed. Rust, Clang and NumPy agreed on every output byte. The benchmark uses the unmodified [Statsmodels CSV](https://github.com/statsmodels/statsmodels/blob/main/statsmodels/datasets/macrodata/macrodata.csv) and checks its SHA-256 before estimation. Source and algorithm links are in the [README](../README.md).

The Gibbs smoke runs verify structural restrictions and reproducibility. They do not establish posterior convergence. Discounted filtering assumes separable covariance. The 102-column check is an algebraic dimension test. The measured workload uses the 12 macro series.
