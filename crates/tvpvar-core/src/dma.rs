//! Discounted TVP-VARs and dynamic model averaging.
//!
//! Koop & Korobilis (2013), sections 2.2–2.3, with a separable
//! coefficient covariance approximation P ⊗ Σ. Each step reattaches
//! the updated EWMA covariance to the common regressor covariance P.
//! Use training-period standardized columns for the identity noise prior.

use crate::M;

#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub lags: usize,
    /// Coefficient discount in (0, 1].
    pub lambda: f64,
    /// EWMA decay in (0, 1].
    pub kappa: f64,
    /// Positive prior regressor variance at lag one, divided by lag² thereafter.
    pub shrinkage: f64,
}

fn discount(x: f64) -> bool {
    x > 0. && x <= 1.
}

/// Streaming filter with reusable workspace. Discard after a numerical error.
pub struct Filter {
    model: Model,
    beta: M,
    p: M,
    sigma: M,
    lower: M,
    px: Vec<f64>,
    predictive_variance: Vec<f64>,
    forecast: Vec<f64>,
    residual: Vec<f64>,
    work: Vec<f64>,
}

impl Filter {
    pub fn new(n: usize, model: Model) -> Result<Self, String> {
        if n == 0
            || model.lags == 0
            || !discount(model.lambda)
            || !discount(model.kappa)
            || model.shrinkage <= 0.
            || !model.shrinkage.is_finite()
        {
            return Err("invalid TVP-VAR dimensions, discounts or prior variance".into());
        }
        let k = n
            .checked_mul(model.lags)
            .and_then(|x| x.checked_add(1))
            .filter(|&k| k <= (isize::MAX as usize / size_of::<f64>()) / k)
            .ok_or("regressor matrix too large")?;
        let mut p = M::identity(k, k);
        for i in 1..k {
            let lag = (1 + (i - 1) / n) as f64;
            p[(i, i)] = model.shrinkage / (lag * lag);
        }
        Ok(Self {
            model,
            beta: M::zeros(n, k),
            p,
            sigma: M::identity(n, n),
            lower: M::identity(n, n),
            px: vec![0.; k],
            predictive_variance: vec![0.; n],
            forecast: vec![0.; n],
            residual: vec![0.; n],
            work: vec![0.; n],
        })
    }

    /// Filtered coefficient rows, intercept then lag-major blocks.
    pub fn beta(&self) -> &M {
        &self.beta
    }

    /// Filtered innovation covariance.
    pub fn sigma(&self) -> &M {
        &self.sigma
    }

    /// Pre-update conditional mean from the most recent step. Initially zero.
    pub fn forecast(&self) -> &[f64] {
        &self.forecast
    }

    /// Marginal predictive variances for the last scored targets, before assimilation.
    pub fn predictive_variance(&self) -> &[f64] {
        &self.predictive_variance
    }
    /// Score y under the predictive Gaussian, then assimilate it.
    /// x = [1, y(t-1)', ..., y(t-p)']. Returns the joint log density.
    pub fn update(&mut self, x: &[f64], y: &[f64]) -> Result<f64, String> {
        self.update_targets(x, y, self.beta.nrows())
    }

    fn update_targets(&mut self, x: &[f64], y: &[f64], targets: usize) -> Result<f64, String> {
        let (n, k) = self.beta.shape();
        if x.len() != k || y.len() != n || x[0] != 1. || !x.iter().chain(y).all(|v| v.is_finite()) {
            return Err("expected finite observations and lag block with intercept".into());
        }
        let lambda = self.model.lambda;
        self.px.fill(0.);
        self.forecast.fill(0.);
        for (j, &z) in x.iter().enumerate() {
            for (a, b) in self.px.iter_mut().zip(self.p.column(j).iter()) {
                *a += z * b;
            }
            for (a, b) in self.forecast.iter_mut().zip(self.beta.column(j).iter()) {
                *a += z * b;
            }
        }
        let d = lambda + x.iter().zip(&self.px).map(|(a, b)| a * b).sum::<f64>();
        let scale = d / lambda;
        if !scale.is_finite() || scale < 1. {
            return Err("invalid predictive variance multiplier".into());
        }

        // Cholesky solve against Σ before incorporating this observation.
        let mut log_det = 0.;
        let mut norm = 0.;
        for (i, &obs) in y.iter().enumerate() {
            self.predictive_variance[i] = self.sigma[(i, i)] * scale;
            if !self.predictive_variance[i].is_finite() || self.predictive_variance[i] <= 0. {
                return Err("invalid marginal variance".into());
            }
            let e = obs - self.forecast[i];
            self.residual[i] = e;
            // The leading Cholesky block factors the marginal target covariance.
            if i >= targets {
                continue;
            }
            let mut z = e;
            for j in 0..i {
                z -= self.lower[(i, j)] * self.work[j];
            }
            let diag = self.lower[(i, i)];
            z /= diag;
            self.work[i] = z;
            norm += z * z;
            log_det += diag.ln();
        }
        let score = -log_det
            - 0.5 * (targets as f64 * (std::f64::consts::TAU.ln() + scale.ln()) + norm / scale);
        if !score.is_finite() {
            return Err("nonfinite predictive log density".into());
        }

        for j in 0..k {
            let gain = self.px[j] / d;
            for (b, e) in self.beta.column_mut(j).iter_mut().zip(&self.residual) {
                *b += gain * e;
            }
            for i in j..k {
                let a = (self.p[(i, j)] - gain * self.px[i]) / lambda;
                self.p[(i, j)] = a;
                self.p[(j, i)] = a;
            }
            if !(self.p[(j, j)] > 0. && self.p[(j, j)].is_finite()) {
                return Err("regressor covariance lost precision".into());
            }
        }

        // Filtered residual = forecast error / scale (eq. 6).
        // Triangularize [sqrt(κ) L, sqrt(1-κ) ε] by right rotations.
        let decay = self.model.kappa;
        if decay < 1. {
            let weight = (1. - decay).sqrt() / scale;
            for (v, e) in self.work.iter_mut().zip(&self.residual) {
                *v = weight * e;
            }
            for j in 0..n {
                for i in j..n {
                    let a = decay * self.sigma[(i, j)] + self.work[i] * self.work[j];
                    self.sigma[(i, j)] = a;
                    self.sigma[(j, i)] = a;
                }
            }
            let root = decay.sqrt();
            for j in 0..n {
                let a = root * self.lower[(j, j)];
                let b = self.work[j];
                let r = a.hypot(b);
                if r == 0. || !r.is_finite() || !self.sigma[(j, j)].is_finite() {
                    return Err("invalid innovation covariance".into());
                }
                self.lower[(j, j)] = r;
                let (c, s) = (a / r, b / r);
                for i in j + 1..n {
                    let l = root * self.lower[(i, j)];
                    let v = self.work[i];
                    self.lower[(i, j)] = c * l + s * v;
                    self.work[i] = c * v - s * l;
                }
            }
        }
        Ok(score)
    }
}

/// Row zero corresponds to observation max(lags), indexing from zero.
pub struct Output {
    /// DMA means using predicted weights, before observing each row.
    pub forecast: M,
    /// Marginal predictive variances including disagreement between models.
    pub variance: M,
    /// One-step mixture log predictive density.
    pub log_score: Vec<f64>,
    /// Posterior model probabilities after each observation.
    pub weights: M,
    /// Prior model probabilities before each observation.
    pub predicted_weights: M,
    /// Per-model joint predictive log densities.
    pub log_density: M,
    /// Final filter states in input order.
    pub filters: Vec<Filter>,
}

fn normalize(logs: &mut [f64]) -> f64 {
    let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum = logs.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
    for v in logs {
        *v = (*v - max) - sum;
    }
    max + sum
}

/// Compare lag orders, discounts and prior scales over common outcomes.
/// Model weights start uniform. Alpha discounts log weights in (0, 1].
pub fn fit(y: &M, models: &[Model], alpha: f64) -> Result<Output, String> {
    let columns: Vec<_> = (0..y.ncols()).collect();
    fit_subsets(
        y,
        models,
        &vec![columns.as_slice(); models.len()],
        y.ncols(),
        alpha,
    )
}

/// Each candidate selects a panel by column index. The first `targets` indices
/// must agree across panels. Only their marginal forecast enters the DMA odds.
pub fn fit_subsets(
    y: &M,
    models: &[Model],
    panels: &[&[usize]],
    targets: usize,
    alpha: f64,
) -> Result<Output, String> {
    let (t, n) = y.shape();
    let m = models.len();
    if m != panels.len()
        || targets == 0
        || panels.iter().any(|cols| {
            cols.len() < targets
                || cols[..targets] != panels[0][..targets]
                || cols
                    .iter()
                    .enumerate()
                    .any(|(j, &i)| i >= n || cols[..j].contains(&i))
        })
    {
        return Err("expected distinct columns and common leading targets".into());
    }
    let p = models
        .iter()
        .map(|s| s.lags)
        .max()
        .ok_or("no candidate models")?;
    if p >= t || !discount(alpha) || !y.iter().all(|v| v.is_finite()) {
        return Err("check sample length, model discount and data finiteness".into());
    }
    let mut filters = models
        .iter()
        .zip(panels)
        .map(|(&s, cols)| Filter::new(cols.len(), s))
        .collect::<Result<Vec<_>, _>>()?;
    let mut logs = vec![0.; m];
    let mut forecast = M::zeros(t - p, targets);
    let mut variance = M::zeros(t - p, targets);
    let mut log_score = Vec::with_capacity(t - p);
    let mut weights = M::zeros(t - p, m);
    let mut predicted_weights = M::zeros(t - p, m);
    let mut log_density = M::zeros(t - p, m);
    let mut x = vec![1.; 1 + p * n];
    let mut obs = vec![0.; n];
    for r in 0..t - p {
        for v in &mut logs {
            *v *= alpha;
        }
        normalize(&mut logs);
        for (j, f) in filters.iter_mut().enumerate() {
            let prob = logs[j].exp();
            predicted_weights[(r, j)] = prob;
            let cols = panels[j];
            for (i, &col) in cols.iter().enumerate() {
                obs[i] = y[(r + p, col)];
                for lag in 0..f.model.lags {
                    x[1 + lag * cols.len() + i] = y[(r + p - lag - 1, col)];
                }
            }
            let score = f.update_targets(&x[..f.beta.ncols()], &obs[..cols.len()], targets)?;
            for (i, &v) in f.forecast.iter().take(targets).enumerate() {
                forecast[(r, i)] += prob * v;
            }
            log_density[(r, j)] = score;
            logs[j] += score;
        }
        for (j, f) in filters.iter().enumerate() {
            for i in 0..targets {
                variance[(r, i)] += predicted_weights[(r, j)]
                    * (f.predictive_variance[i] + (f.forecast[i] - forecast[(r, i)]).powi(2));
            }
        }
        if variance.row(r).iter().any(|v| !v.is_finite()) {
            return Err("predictive variance overflow".into());
        }
        let score = normalize(&mut logs);
        if !score.is_finite() {
            return Err("mixture log density overflow".into());
        }
        log_score.push(score);
        for (j, v) in logs.iter().enumerate() {
            weights[(r, j)] = v.exp();
        }
    }
    Ok(Output {
        forecast,
        variance,
        log_score,
        weights,
        predicted_weights,
        log_density,
        filters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DVector;

    const MODEL: Model = Model {
        lags: 1,
        lambda: 0.95,
        kappa: 0.9,
        shrinkage: 1.,
    };

    #[test]
    fn rank_updates_match_discounted_normal_equations_and_dense_log_density() {
        let mut f = Filter::new(3, MODEL).unwrap();
        let mut xx = M::identity(4, 4);
        let mut yx = M::zeros(3, 4);
        let mut sigma = M::identity(3, 3);
        let mut x = DVector::from_element(4, 1.);
        for i in 0..20 {
            let y = DVector::from_fn(3, |j, _| f64::from(i % 3 == j));
            let p = xx.clone().try_inverse().unwrap();
            let e = &y - &yx * &p * &x;
            let v = &sigma * (1. + x.dot(&(&p * &x)) / MODEL.lambda);
            let score = -0.5
                * (3. * std::f64::consts::TAU.ln()
                    + v.determinant().ln()
                    + e.dot(&(v.try_inverse().unwrap() * &e)));
            assert!((f.update(x.as_slice(), y.as_slice()).unwrap() - score).abs() < 1e-10);
            xx = xx * MODEL.lambda + &x * x.transpose();
            yx = yx * MODEL.lambda + &y * x.transpose();
            let b = &yx * xx.clone().try_inverse().unwrap();
            let residual = &y - &b * &x;
            sigma = sigma * MODEL.kappa + &residual * residual.transpose() * (1. - MODEL.kappa);
            assert!((&b - f.beta()).amax() < 1e-11);
            assert!((&sigma - f.sigma()).amax() < 1e-11);
            assert!((&sigma - &f.lower * f.lower.transpose()).amax() < 1e-11);
            x.rows_mut(1, 3).copy_from(&y);
        }
    }

    #[test]
    fn dma_weights_obey_bayes_rule_without_lookahead() {
        let mut y = M::identity(6, 3);
        let models = [
            MODEL,
            Model {
                lags: 2,
                shrinkage: 0.25,
                ..MODEL
            },
        ];
        let out = fit(&y, &models, 0.5).unwrap();
        for t in 0..4 {
            let odds = if t == 0 {
                1.
            } else {
                (out.weights[(t - 1, 0)] / out.weights[(t - 1, 1)]).sqrt()
            };
            assert!((out.predicted_weights[(t, 0)] - odds / (1. + odds)).abs() < 1e-12);
            let post = odds * (out.log_density[(t, 0)] - out.log_density[(t, 1)]).exp();
            assert!((out.weights[(t, 0)] - post / (1. + post)).abs() < 1e-12);
            assert!((out.weights.row(t).sum() - 1.).abs() < 1e-12);
        }
        y[(5, 0)] = 1.;
        assert_eq!(out.forecast, fit(&y, &models, 0.5).unwrap().forecast);
        assert!(fit(&y, &[], 1.).is_err());
        assert!(fit(&y, &models, 0.).is_err());
        assert!(
            Filter::new(
                2,
                Model {
                    lambda: f64::NAN,
                    ..MODEL
                }
            )
            .is_err()
        );
    }

    #[test]
    fn comparable_marginal_scores() {
        let model = Model {
            lags: 1,
            lambda: 1.,
            kappa: 1.,
            shrinkage: 1.,
        };
        let y = M::identity(3, 3);
        let out = fit_subsets(&y, &[model, model], &[&[0], &[0, 1, 2]], 1, 1.).unwrap();
        assert_eq!(out.forecast.shape(), (2, 1));
        assert_eq!(out.weights[(0, 0)], 0.5);
        assert!(out.weights[(1, 0)] > 0.5);
        assert!(fit_subsets(&y, &[model, model], &[&[0], &[1, 0]], 1, 1.).is_err());
    }
}
