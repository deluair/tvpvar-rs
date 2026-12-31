# tvpvar-rs

Rust library and CSV command line for time-varying structural VARs, stochastic volatility, dynamic model averaging and factor-augmented VARs. MIT licensed. All estimation runs on the CPU.

## Quick start

Build with stable Rust. Input is a headerless, finite numeric CSV, oldest observation first. The commands below use first differences of selected columns from the bundled [US macrodata](https://github.com/statsmodels/statsmodels/blob/main/statsmodels/datasets/macrodata/data.py). The short chains exercise the API. Choose transformations, slow indicators, priors and chain lengths for your application.

```sh
cargo build --release
awk -F, 'NR>2{print $10-a "," $11-b} NR>1{a=$10;b=$11}' benchmarks/macrodata.csv > target/rates.csv
awk -F, 'NR>1{for(i=3;i<=10;i++){if(NR>2)printf "%.12g%s",$i-a[i],(i==10?"\n":",");a[i]=$i}}' benchmarks/macrodata.csv > target/panel.csv
target/release/tvpvar-cli sv target/rates.csv 1 8 10 4 17 19 > target/paths.csv
target/release/tvpvar-cli dma target/rates.csv 0.98 1,0.96,0.97,0.1 2,0.99,0.97,0.1 > target/forecasts.csv
target/release/tvpvar-cli pca target/panel.csv 2 8 2 4 > target/pca.csv
target/release/tvpvar-cli gibbs target/panel.csv 2 8 2 4 10 4 17 > target/gibbs.csv
```

Run `tvpvar-cli --help` for argument order. Indices start at zero. Dates refer to input rows. Horizon count includes impact. SV emits posterior responses, cumulative variance shares and structural log variances. DMA reports pre-update forecasts and post-update probabilities. Factor models expect slow indicators first, fast indicators next and the policy variable last. Their CSV contains indicator responses in input units to one-standard-deviation structural shocks, with policy ordered last.

## Library

Use `tvpvar-core = { path = "crates/tvpvar-core" }` from a manifest at the repository root. Supply a time-by-variable matrix scaled using a training period.

```rust
use tvpvar_core::{M, sv};

fn last_date(y: &M) -> Result<Vec<f64>, String> {
    let config = sv::Config { lags: 2, ..Default::default() };
    let chains = sv::fit(y, &config, &[17, 19])?;
    chains.iter().flatten().map(|draw| {
        let t = draw.coefficients.len() - 1;
        let r = draw.responses(t, 13)?;
        Ok(r.irf[12][(0, y.ncols() - 1)])
    }).collect()
}
```

Keep chain identities for convergence diagnostics before pooling. Use `Responses::compute` to reuse buffers across dates. For FAVAR, pass the lower Cholesky factor of `fit.covariance` as impact and call `fit.project(&responses.irf[h])`.

## Estimation

- **TVP-VAR-SV.** [Primiceri (2005)](https://doi.org/10.1111/j.1467-937X.2005.00353.x) specifies the triangular system. Here `A_t (y_t − B_t x_t) = diag(exp(h_t/2)) ε_t`, with unit lower triangular A and standard normal shocks. The stacked B, each free row of A and each log variance follow independent random walks. Carter–Kohn forward filtering and backward conditional simulation draw whole paths. Initial states have standard normal priors. Each d-dimensional drift block has an inverse-Wishart prior with d+3 degrees of freedom and scale 2vI. Default v values are 0.0001, 0.001 and 0.01 respectively.
- **Volatility.** Updated structural residuals determine the [seven KSC mixture probabilities, Table 4](https://shephard.scholars.harvard.edu/sites/g/files/omnuum7741/files/shephard/files/restud98.pdf#page=11). Indicators precede the log-variance draw. The default pathwise Metropolis step uses the exact log-chi-square density divided by the mixture density, per [Del Negro and Primiceri, Algorithm 3](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr619.pdf). Set `correct=false` for Algorithm 2.
- **Large systems.** [Koop and Korobilis (2013)](https://hedibert.org/wp-content/uploads/2019/03/koop-korobilis-2013-JOE.pdf) motivate coefficient discount λ, filtered-residual covariance decay κ and model discount α. The streaming filter uses separable covariance P ⊗ Σ, gain `Px/(λ+x′Px)` and rank-one Cholesky updates. Model probabilities are proportional to `previous_weight^α × predictive_density`. For [changing indicator sets](https://ideas.repec.org/a/eee/eecrev/v71y2014icp101-116.html), `dma::fit_subsets` compares marginal densities over common leading targets. Candidate panels are supplied by the caller.
- **FAVAR.** Following [Bernanke, Boivin and Eliasz](https://www.federalreserve.gov/pubs/feds/2004/200403/200403pap.pdf), two-step PCA removes the policy contribution conditional on slow-panel scores. Single-step Gibbs draws VAR parameters, measurement equations and a joint latent path by banded precision factorization. The first k slow series anchor the standardized factor loadings to identity. Both estimators impose zero direct policy loading on every slow series, a stronger restriction than anchor identification alone.
- **Responses.** Freeze coefficients at a posterior date. With impact R₀ = A⁻¹ diag(exp(h/2)), compute Rₕ = ∑ Bₗ Rₕ₋ₗ over available lags. FEVD accumulates squared responses through h and divides by each response row's total. Indicator IRFs are ΛRₕ.

Full smoothing stores a covariance per date per chain, quadratic in the stacked coefficient dimension. Retained draws stay in memory. Use discounted filtering for wide systems. The software assumes complete observations, imposes no stationarity truncation and does not diagnose convergence. Priors and identification are explicit implementation choices. Commercial software output parity has not been tested.

## Local verification and timings

Run `scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang and Python with NumPy/SciPy (or uv). It runs release tests, exercises all CLI modes, compares SciPy estimates, checks every benchmark output byte and regenerates [results.json](benchmarks/results.json). No hosted workflows.

Measured on Apple M5 Max, 123 rolling 80-row windows of differenced macrodata, 12 variables, two lags, 40 horizons. Each implementation computes IRFs and cumulative FEVDs in process. Medians use nine runs after two warmups. Compilation, input preparation, fitting, process startup and serialization are excluded.

| Kernel | Median (ms) | Time / Rust |
|---|---:|---:|
| Rust release | 1.403 | 1.00× |
| Clang -O3 | 2.765 | 1.97× |
| NumPy | 19.451 | 13.87× |

[Raw timings, versions and SHA-256 checksums](benchmarks/results.json) cover this response kernel only. NumPy batches windows and preserves scalar summation order for bitwise comparison. Clang disables floating-point contraction. A separate BLAS companion recursion checks numerical agreement. These measurements establish no end-to-end sampler speedup.
