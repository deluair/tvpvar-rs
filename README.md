# tvpvar-rs

Rust library and command line for Bayesian TVP-VARs with stochastic volatility, discounted VAR forecasts, dynamic model averaging and factor-augmented VARs. The example fits a monthly US panel of 109 indicators and one policy rate. The daily stress case uses 49 industry portfolios.

## Reproduce the estimates

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
tvp=target/release/tvpvar-cli
panel=data/monthly.csv
$tvp pca-shares "$panel" 2 13 3 56 > target/policy.csv
$tvp gibbs-shares "$panel" 2 4 3 56 3 4 17 > target/gibbs.csv
$tvp --columns UNRATE,FEDFUNDS var "$panel" 2 hac:12
$tvp --columns UNRATE,FEDFUNDS sv-summary "$panel" 1 4 250 250 798 17 19
$tvp dma-risk data/industries.csv 0.98 1,0.99,0.99,0.1 2,0.995,0.99,0.1 > target/forecasts.csv
```

### Monthly policy shock

The [November 2026 FRED-MD extract](data/MANIFEST.md) covers March 1959 through September 2025. The sample stops before a gap in 21 series. The two-step estimate uses three factors, two lags and a recursive ordering with policy last. The first 56 indicators have zero direct policy loading. The remaining 53 may respond on impact.

The shock raises the change in the federal funds rate by 0.429430 percentage points on impact, one estimated structural standard deviation. The table reports responses of the transformed series at individual months. The last column is the policy share of common-component forecast error variance accumulated over months 0 through 12.

| Indicator | Unit | Impact | Month 1 | Month 12 | Policy share |
|---|---|---:|---:|---:|---:|
| INDPRO | Δ ln | 0.00000000 | 0.00096638 | -0.00012245 | 1.945% |
| UNRATE | Δ percentage points | 0.00000000 | -0.04681074 | 0.00258053 | 2.245% |
| PAYEMS | Δ ln | 0.00000000 | 0.00075870 | 0.00000799 | 2.837% |
| GS10 | Δ percentage points | 0.06958700 | 0.04091617 | 0.00300399 | 64.548% |

The impact zeros in industrial production, unemployment and payrolls follow from the slow-block restriction. The GS10 result concerns the change in the ten-year yield. The share excludes idiosyncratic measurement noise. Neither the factor count nor the identification scheme is estimated from these responses.

### Fixed VAR and stochastic volatility

The fixed VAR(2) uses monthly changes in unemployment and the federal funds rate, in that order. The table compares marginal standard errors on the first own lag in the rate equation. HAC uses 12 Bartlett lags. Clusters are consecutive groups of 12 estimation rows, with a shorter last group.

| Coefficient | Classical SE | HC0 | HC1 | HC2 | HC3 | HAC | CRV1 | CRV2 | CRV3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.447068 | 0.035184 | 0.095474 | 0.095775 | 0.105247 | 0.118024 | 0.085451 | 0.058108 | 0.066281 | 0.083957 |

The TVP-VAR(1) example uses the same pair. Each chain discards 250 iterations and retains 250. These are last-date structural log variances in the September 2025 observation. Acceptance refers to the whole-path KSC proposal before the additional slice update.

| Series | 5th percentile | Median | 95th percentile | Split R-hat | Acceptance |
|---|---:|---:|---:|---:|---:|
| UNRATE | -5.6058 | -4.3178 | -2.8584 | 1.0168 | 41.4% |
| FEDFUNDS | -6.6759 | -5.5387 | -3.9576 | 0.9975 | 32.2% |

These diagnostics cover two quantities. Check mixing across dates, coefficients, drift variances and responses before drawing substantive conclusions. The short Gibbs FAVAR example only exercises the estimator.

## Input and output

Use `tvpvar-cli --help` for positional arguments. Supply chronological, regularly spaced observations in a CSV with an optional text header or a JSON array of numeric rows or objects. For objects, the first record defines column order. Select and reorder with `--columns`. Date fields named `date`, `observation_date`, `sasdate`, `quarter` or `time` are excluded by default. The reader checks date uniqueness. The caller checks order and spacing. CLI dates are zero-based input row indices. Other indices start at zero and horizon counts include impact.

Missing cells, nulls, NaN, NA, N/A and dots fail by default. Explicit `--carry` uses the preceding observed value and reports the count on stderr. Leading gaps, infinities, ragged rows and duplicate columns fail. Carrying a rate change forward can distort dynamics. Choose the missing-data treatment before estimation.

- `sv` emits each chain, draw, date, horizon, response, shock, IRF, cumulative FEVD and structural log variance. `sv-summary` selects one row and pools the draws for linearly interpolated quantiles. Classical split R-hat uses equal half-chains, omitting odd middle draws. It returns NA for insufficient chains or variation.
- `dma` returns pre-update means and posterior model weights. `dma-risk` adds marginal predictive variances, including between-model disagreement, and the log predictive density of each realized vector.
- `pca` and `gibbs` take slow indicators, fast indicators, then policy. They project one-standard-deviation shocks into input units. Append `-shares` for cumulative common-component FEVDs.
- `var` orders terms by intercept, then complete lag blocks, newest first. Choose `ols`, `hc0` through `hc3`, `hac:L`, `crv1:B` through `crv3:B`, or `bootstrap:BLOCK:DRAWS:SEED`. For example, `bootstrap:12:999:17` resamples circular blocks of paired design and outcome rows. It preserves the observed lag vectors within each row. The library accepts arbitrary cluster IDs after lag trimming.

## Library

Add `tvpvar-core = { path = "crates/tvpvar-core" }` from the workspace root. Matrices have dates in rows. The reader retains names and date labels.

```rust
use tvpvar_core::{input, sv};

fn last_date() -> Result<Vec<f64>, String> {
    let panel = input::read("data/monthly.csv", &["UNRATE", "FEDFUNDS"],
                            input::Missing::Reject)?;
    let chains = sv::fit(&panel.values, &sv::Config::default(), &[17, 19])?;
    chains[0].iter().map(|draw| {
        let t = draw.coefficients.len() - 1;
        Ok(draw.responses(t, 13)?.irf[12][(0, 1)])
    }).collect()
}
```

### Model choices and limits

**TVP-VAR-SV.** In the [Primiceri triangular system](https://doi.org/10.1111/j.1467-937X.2005.00353.x), `Aₜ(yₜ − Bₜxₜ) = diag(exp(hₜ/2)) εₜ`. A is unit lower triangular. Stacked coefficients, free triangular rows and individual log variances have independent random-walk priors. Carter–Kohn filtering and backward simulation draw paths. Initial states are standard normal. Each d-dimensional innovation covariance has an inverse-Wishart prior with d+3 degrees of freedom and scale 2vI. Default v is 0.0001 for B, 0.001 for A and 0.01 for h.

[Kim, Shephard and Chib, Table 4](https://shephard.scholars.harvard.edu/sites/g/files/omnuum7741/files/shephard/files/restud98.pdf#page=11) supplies the seven components. Indicators use refreshed residuals before the volatility draw, following [Del Negro and Primiceri](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr619.pdf). The proposal floors squared residuals at machine epsilon. The Metropolis correction uses the original Gaussian likelihood, including exact zeros. The default sampler adds [elliptical slice updates](https://proceedings.mlr.press/v9/murray10a.html) on conditional random-walk bridges of up to 32 dates, so a rejected path can still move locally. `correct=false` uses the approximate mixture alone.

Smoothing stores a dense covariance at each date per active chain. Retained draws stay in memory. The CLI checks a lower bound on SV memory against `TVPVAR_MEMORY_MIB` (default 4096 MiB). This estimate excludes workspace overhead. Select a small system, check scale and priors, and use DMA or factors on wide panels. No stability truncation is imposed.

**Discounted forecasts.** The [Koop and Korobilis approach](https://hedibert.org/wp-content/uploads/2019/03/koop-korobilis-2013-JOE.pdf) here uses separable covariance P ⊗ Σ, gain `Px/(λ+x′Px)`, filtered-residual covariance decay κ and rank-one Cholesky updates. Prior model weights are proportional to previous weights raised to α. Predictive densities update them after forecasting. For [changing predictor sets](https://ideas.repec.org/a/eee/eecrev/v71y2014icp101-116.html), `dma::fit_subsets` scores common leading targets on caller-specified panels. Use training-period scaling with the identity noise prior.

**FAVAR.** The [Bernanke, Boivin and Eliasz](https://www.federalreserve.gov/pubs/feds/2004/200403/200403pap.pdf) two-step implementation cleans full-panel scores of the policy contribution conditional on slow scores. Joint Gibbs sampling alternates VAR parameters, measurement equations and a banded Gaussian precision solve for latent paths. The first k standardized slow loadings anchor the factors to identity. Both estimators exclude direct policy loadings on all slow series. Scores and regressions use SVD rank checks. Unidentified designs fail with an error.

**Responses and inference.** `Responses::compute` freezes the selected date, starts from `A⁻¹ diag(exp(h/2))`, recurses through available lags and normalizes cumulative squared responses by row. `Fit::project_path` applies loadings before squaring. The fixed VAR reports equation-wise standard errors conditional on regressors. HC2 and HC3 adjust for leverage. Bartlett HAC has no degrees-of-freedom rescaling. CRV1 multiplies the covariance by G/(G−1) times (T−1)/(T−k) for G groups, T estimation rows and k regressors. CRV2 and unscaled CRV3 adjust group residuals by the inverse square root and inverse of I−Hgg, respectively, under an identity working covariance. See the [cluster adjustment conventions](https://jepusto.github.io/clubSandwich/reference/vcovCR.html). Singular group leverage and rank-deficient bootstrap samples stop estimation.

## Measured response performance

[Raw results and hashes](benchmarks/results.json) cover the in-process VAR(2) IRF and FEVD kernel on an Apple M5 Max. Each engine receives the same binary64 coefficient and impact matrices. Rust and Clang each start and join six workers inside the timer. NumPy batches all windows with matrix multiplication and cumulative sums in one Python thread. BLAS threads are limited to one. The Python ratio includes this parallelism difference.

The monthly workload uses 120-row windows stepped monthly, 11 principal scores and policy. The daily workload uses 252-trading-day windows, 12 principal scores and a five-row step back from the last session, adding the earliest window for full coverage. Within each window, standardized scores enter a ridge VAR with identity penalty and a lower Cholesky impact. This workload measures recursion on fitted inputs. The policy findings above use the separate identified FAVAR.

Each window returns 40 horizons for 12 responses and 12 shocks. Medians use nine timed runs after two warmups. Input parsing, startup, PCA, fitting, output allocation and serialization are outside the timer. Rust uses release optimization level 3, fat LTO, one codegen unit and native CPU targeting. Clang uses `-O3 -mcpu=native` with contraction enabled.

| Panel | Windows | Engine | Median ms | Time / Rust | Max absolute difference vs Rust |
|---|---:|---|---:|---:|---:|
| monthly | 680 | Rust | 1.225167 | 1.00× | 0 |
| monthly | 680 | Clang C | 2.837000 | 2.32× | 0 |
| monthly | 680 | NumPy | 23.478292 | 19.16× | 2.4868995751603507e-14 |
| industries | 1,301 | Rust | 2.898416 | 1.00× | 0 |
| industries | 1,301 | Clang C | 5.382000 | 1.86× | 0 |
| industries | 1,301 | NumPy | 47.198375 | 16.28× | 8.881784197001252e-16 |

Rust and C output bytes matched on this host. All pairwise maximum absolute errors were below 1e-10. The verifier also checks IRFs against companion powers. Rscript was absent from PATH. EViews and Stata were not measured. These timings establish no end-to-end sampler speedup or commercial output equivalence.

## Local verification

Run `./scripts/verify.sh` with stable Rust, rustfmt, Clippy, Clang and Python 3.11+ with NumPy, SciPy and statsmodels (or uv). The script runs release tests, checks the empirical files, compares policy projections, covariance estimates and DMA moments with independent calculations, and benchmarks both workloads. A fresh run writes `target/results.json` so machine-specific timings do not overwrite the published record. No hosted CI is used.

Code is MIT licensed. See the [data manifest](data/MANIFEST.md) for sources and vintages.
