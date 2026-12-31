//! Bernanke, Boivin and Eliasz, FEDS 2004-03, sections 2–3.
//! Rows are dates. Supply stationary, complete indicators excluding the policy series.
use crate::M;
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{ChiSquared, StandardNormal};

#[derive(Clone, Debug)]
pub struct Fit {
    /// T by k latent scores.
    pub factors: M,
    /// Indicator responses per factor and per original policy unit.
    pub loadings: M,
    /// Intercept followed by lag blocks, with policy last in each.
    pub coefficients: M,
    pub covariance: M,
}

impl Fit {
    /// Cumulative shares of common-component variance. Measurement noise is excluded.
    pub fn project_path(&self, responses: &crate::Responses) -> Result<crate::Responses, String> {
        if responses.irf.is_empty() {
            return Err("empty response path".into());
        }
        let mut irf = Vec::new();
        let mut fevd = Vec::new();
        let mut squares = M::zeros(self.loadings.nrows(), self.loadings.ncols());
        for r in &responses.irf {
            if !r.is_square() {
                return Err("expected square responses".into());
            }
            let projected = self.project(r)?;
            for (sum, &v) in squares.iter_mut().zip(projected.iter()) {
                *sum += v * v
            }
            let mut shares = squares.clone();
            for mut row in shares.row_iter_mut() {
                let total = row.sum();
                if !total.is_finite() || total <= 0. {
                    return Err("undefined indicator variance shares".into());
                }
                row.unscale_mut(total);
            }
            irf.push(projected);
            fevd.push(shares);
        }
        Ok(crate::Responses { irf, fevd })
    }
    /// Columns can represent shocks at one horizon or horizons for one shock.
    pub fn project(&self, responses: &M) -> Result<M, String> {
        if responses.nrows() != self.loadings.ncols() || !finite(responses) {
            return Err("expected finite responses ordered factors then policy".into());
        }
        let out = &self.loadings * responses;
        finite(&out)
            .then_some(out)
            .ok_or_else(|| "nonfinite projection".into())
    }
}

fn finite(m: &M) -> bool {
    m.iter().all(|v| v.is_finite())
}

struct Data {
    x: M,
    y: M,
    slow: Vec<usize>,
    scales: Vec<f64>,
    policy_mean: f64,
    policy_sd: f64,
}

impl Data {
    fn new(panel: &M, policy: &[f64], slow: &[bool], k: usize, p: usize) -> Result<Self, String> {
        let (t, n) = panel.shape();
        let indices: Vec<_> = (0..slow.len()).filter(|&j| slow[j]).collect();
        if n != slow.len()
            || t != policy.len()
            || k == 0
            || k > indices.len()
            || p == 0
            || t <= p.saturating_add((k + 1).saturating_mul(p.saturating_add(1)))
        {
            return Err(
                "check sample size, policy alignment, positive orders and slow indicator count"
                    .into(),
            );
        }
        let mut x = panel.clone();
        let mut y = M::from_column_slice(t, 1, policy);
        let mut scales = Vec::with_capacity(n);
        let standardize = |col: &mut [f64]| -> Result<(f64, f64), String> {
            let mean = col.iter().sum::<f64>() / t as f64;
            let sd = (col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / t as f64).sqrt();
            if !sd.is_finite() || sd == 0. || col.iter().all(|v| *v == col[0]) {
                return Err("constant, nonfinite or out-of-range series".into());
            }
            for v in col {
                *v = (*v - mean) / sd
            }
            Ok((mean, sd))
        };
        for mut col in x.column_iter_mut() {
            scales.push(standardize(col.as_mut_slice())?.1)
        }
        let (policy_mean, policy_sd) = standardize(y.as_mut_slice())?;
        Ok(Self {
            x,
            y,
            slow: indices,
            scales,
            policy_mean,
            policy_sd,
        })
    }

    fn finish(
        &self,
        z: &M,
        mut loadings: M,
        mut coefficients: M,
        mut covariance: M,
    ) -> Result<Fit, String> {
        let k = z.ncols() - 1;
        let sd = self.policy_sd;
        for (i, mut row) in loadings.row_iter_mut().enumerate() {
            row *= self.scales[i];
            row[k] /= sd;
        }
        coefficients.row_mut(k).scale_mut(sd);
        coefficients[(k, 0)] += self.policy_mean;
        for j in ((k + 1)..coefficients.ncols()).step_by(k + 1) {
            coefficients.column_mut(j).unscale_mut(sd);
            for i in 0..=k {
                coefficients[(i, 0)] -= coefficients[(i, j)] * self.policy_mean;
            }
        }
        covariance.row_mut(k).scale_mut(sd);
        covariance.column_mut(k).scale_mut(sd);
        if ![z, &loadings, &coefficients, &covariance]
            .into_iter()
            .all(finite)
        {
            return Err("nonfinite estimate".into());
        }
        Ok(Fit {
            factors: z.columns(0, k).into_owned(),
            loadings,
            coefficients,
            covariance,
        })
    }
}

fn scores(data: M, k: usize) -> Result<M, String> {
    let t = data.nrows();
    let size = t.max(data.ncols());
    let svd = data
        .try_svd(true, false, f64::EPSILON * 5., 10000)
        .ok_or("PCA failed to converge")?;
    if svd.singular_values[k - 1] <= svd.singular_values[0] * f64::EPSILON * size as f64 {
        return Err("insufficient PCA rank".into());
    }
    Ok(svd.u.ok_or("missing PCA scores")?.columns(0, k) * (t as f64).sqrt())
}

fn ols(x: &M, y: &M) -> Result<M, String> {
    let svd = x
        .clone()
        .try_svd(true, true, f64::EPSILON * 5., 10000)
        .ok_or("SVD failed to converge")?;
    let tol = svd.singular_values[0] * x.nrows() as f64 * f64::EPSILON;
    if svd.singular_values.min() <= tol {
        return Err("rank deficient design".into());
    }
    Ok(svd.solve(y, tol)?)
}

pub(crate) fn design(z: &M, p: usize) -> M {
    let d = z.ncols();
    M::from_fn(z.nrows() - p, 1 + p * d, |i, j| {
        if j == 0 {
            1.
        } else {
            z[(i + p - 1 - (j - 1) / d, (j - 1) % d)]
        }
    })
}

/// Two-step PCA with the policy cleaning regression (3.1).
pub fn pca(panel: &M, policy: &[f64], slow: &[bool], k: usize, p: usize) -> Result<Fit, String> {
    let data = Data::new(panel, policy, slow, k, p)?;
    let t = panel.nrows();
    let mut z = scores(data.x.select_columns(&data.slow), k)?.insert_column(k, 0.);
    z.set_column(k, &data.y.column(0));
    let common = scores(data.x.clone(), k)?;
    let b = ols(&z, &common)?;
    z.columns_mut(0, k)
        .copy_from(&(common - &data.y * b.row(k)));
    let mut l = ols(&z, &data.x)?.transpose();
    let reduced = ols(
        &z.columns(0, k).into_owned(),
        &data.x.select_columns(&data.slow),
    )?;
    for (j, &i) in data.slow.iter().enumerate() {
        l.row_mut(i)
            .columns_mut(0, k)
            .copy_from(&reduced.column(j).transpose());
        l[(i, k)] = 0.;
    }
    let x = design(&z, p);
    let y = z.rows(p, t - p).into_owned();
    let a = ols(&x, &y)?;
    let e = y - x * &a;
    let singular = e
        .clone()
        .try_svd(false, false, 5. * f64::EPSILON, 10000)
        .ok_or("innovation SVD failed")?
        .singular_values;
    if singular.min() <= singular.max() * e.nrows() as f64 * f64::EPSILON {
        return Err("rank deficient VAR innovations".into());
    }
    let sigma = e.tr_mul(&e) / (t - p) as f64;
    if sigma.clone().cholesky().is_none() {
        return Err("singular VAR innovations".into());
    }
    data.finish(&z, l, a.transpose(), sigma)
}

fn chi(df: usize, rng: &mut StdRng) -> f64 {
    rng.sample(ChiSquared::new(df as f64).unwrap())
}

fn draw_var(z: &M, p: usize, rng: &mut StdRng) -> Result<(M, M), String> {
    let x = design(z, p);
    let (t, q) = x.shape();
    let d = z.ncols();
    let y = z.rows(p, t);
    let precision = (x.tr_mul(&x) + M::identity(q, q) * 0.1)
        .cholesky()
        .ok_or("VAR precision")?;
    let b = precision.solve(&x.tr_mul(&y));
    let err = y - x * &b;
    let scale = M::identity(d, d) + err.tr_mul(&err) + b.tr_mul(&b) * 0.1;
    let bartlett = M::from_fn(d, d, |i, j| {
        if i == j {
            chi(t + d + 2 - i, rng).sqrt()
        } else if i > j {
            rng.sample(StandardNormal)
        } else {
            0.
        }
    });
    let root = bartlett
        .solve_lower_triangular(&scale.cholesky().ok_or("VAR scale")?.l().transpose())
        .ok_or("Bartlett solve")?;
    let noise = M::from_fn(q, d, |_, _| rng.sample::<f64, _>(StandardNormal));
    let draw = b + precision
        .l()
        .tr_solve_lower_triangular(&noise)
        .ok_or("VAR draw")?
        * &root;
    Ok((draw.transpose(), root.tr_mul(&root)))
}

fn measure(data: &Data, z: &M, slow: &[bool], rng: &mut StdRng) -> Result<(M, Vec<f64>), String> {
    let (t, d) = z.shape();
    let n = slow.len();
    let mut l = M::zeros(n, d);
    let mut variance = vec![0.; n];
    let gram = z.tr_mul(z) + M::identity(d, d) * 0.1;
    let rhs = z.tr_mul(&data.x);
    for restricted in [true, false] {
        let m = d - usize::from(restricted);
        let chol = gram
            .view((0, 0), (m, m))
            .into_owned()
            .cholesky()
            .ok_or("loading precision")?;
        let means = chol.solve(&rhs.rows(0, m));
        let mut noise = M::from_fn(m, n, |_, _| rng.sample::<f64, _>(StandardNormal));
        chol.l().tr_solve_lower_triangular_mut(&mut noise);
        for i in 0..n {
            if slow[i] != restricted {
                continue;
            }
            let col = data.x.column(i);
            if let Ok(a) = data.slow[..d - 1].binary_search(&i) {
                l[(i, a)] = 1.;
                variance[i] = (2. + (col - z.column(a)).norm_squared()) / chi(t + 4, rng);
            } else {
                let slope = means.column(i);
                let mut scale = 2. + 0.1 * slope.norm_squared();
                for s in 0..t {
                    let prediction = (0..m).map(|j| z[(s, j)] * slope[j]).sum::<f64>();
                    scale += (col[s] - prediction).powi(2);
                }
                variance[i] = scale / chi(t + 4, rng);
                for j in 0..m {
                    l[(i, j)] = means[(j, i)] + variance[i].sqrt() * noise[(j, i)]
                }
            }
        }
    }
    if variance.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err("invalid measurement variance".into());
    }
    Ok((l, variance))
}

// Lower band storage: entry (i,j), i >= j, lives at (i-j,j).
// For precision LL', return L'^(-1) (L^(-1) h + noise).
fn band_draw(b: &mut M, h: &mut [f64], noise: &[f64]) -> Result<(), String> {
    let n = h.len();
    let width = b.nrows();
    for j in 0..n {
        let diag = b[(0, j)].sqrt();
        if !diag.is_finite() || diag == 0. {
            return Err("singular factor precision".into());
        }
        b[(0, j)] = diag;
        h[j] /= diag;
        let end = (j + width).min(n);
        for i in j + 1..end {
            b[(i - j, j)] /= diag;
            h[i] -= b[(i - j, j)] * h[j];
        }
        for r in j + 1..end {
            let v = b[(r - j, j)];
            for i in r..end {
                b[(i - r, r)] -= v * b[(i - j, j)]
            }
        }
    }
    for j in (0..n).rev() {
        h[j] += noise[j];
        for i in j + 1..(j + width).min(n) {
            h[j] -= b[(i - j, j)] * h[i]
        }
        h[j] /= b[(0, j)];
    }
    Ok(())
}

fn factors(
    data: &Data,
    z: &mut M,
    l: &M,
    var: &[f64],
    a: &M,
    sigma: &M,
    rng: &mut StdRng,
) -> Result<(), String> {
    let (t, d) = z.shape();
    let k = d - 1;
    let p = (a.ncols() - 1) / d;
    let w = k * (p + 1);
    let scaled = M::from_fn(k, l.nrows(), |i, j| l[(j, i)] / var[j]);
    let info = &scaled * l.columns(0, k);
    let mut h = &scaled * data.x.transpose() - (&scaled * l.column(k)) * data.y.transpose();
    let mut band = M::zeros(w, k * t);
    for s in 0..t {
        for j in 0..k {
            for i in j..k {
                band[(i - j, s * k + j)] = info[(i, j)]
            }
            if s < p {
                band[(0, s * k + j)] += 1.;
            }
        }
    }
    // Each transition contributes a quadratic form in p+1 consecutive
    // latent blocks. Keep the observed policy equation in this likelihood.
    let op = M::from_fn(d, w, |i, j| {
        let lag = p - j / k;
        if lag == 0 {
            f64::from(i == j % k)
        } else {
            -a[(i, 1 + (lag - 1) * d + j % k)]
        }
    });
    let weighted = sigma
        .clone()
        .cholesky()
        .ok_or("innovation covariance")?
        .solve(&op);
    let block = weighted.tr_mul(&op);
    let mut target = M::from_fn(d, t - p, |i, s| {
        a[(i, 0)] - if i == k { data.y[s + p] } else { 0. }
    });
    for lag in 1..=p {
        for s in 0..t - p {
            for i in 0..d {
                target[(i, s)] += a[(i, lag * d)] * data.y[p + s - lag]
            }
        }
    }
    let terms = weighted.tr_mul(&target);
    for s in 0..t - p {
        for j in 0..w {
            h[s * k + j] += terms[(j, s)];
            for i in j..w {
                band[(i - j, s * k + j)] += block[(i, j)]
            }
        }
    }
    let noise: Vec<_> = (0..t * k).map(|_| rng.sample(StandardNormal)).collect();
    band_draw(&mut band, h.as_mut_slice(), &noise)?;
    z.columns_mut(0, k).copy_from(&h.transpose());
    Ok(())
}

/// Joint Gibbs sampler. First k slow rows anchor the standardized loadings.
/// All slow rows exclude the direct policy term. Initial p scores are iid N(0,I).
/// Measurement variances have IG(2,1) priors. Free slopes have conditional
/// variance 10 times the error variance. VAR prior is MN-IW(0,10I,I,k+3).
#[allow(clippy::too_many_arguments)]
pub fn gibbs(
    panel: &M,
    policy: &[f64],
    slow: &[bool],
    k: usize,
    p: usize,
    burn: usize,
    draws: usize,
    seed: u64,
) -> Result<Vec<Fit>, String> {
    let data = Data::new(panel, policy, slow, k, p)?;
    if draws == 0 {
        return Err("no retained draws".into());
    }
    let mut z = data.x.select_columns(&data.slow[..k]).insert_column(k, 0.);
    z.set_column(k, &data.y.column(0));
    let mut rng = StdRng::seed_from_u64(seed);
    let mut samples = Vec::new();
    for iter in 0..burn.checked_add(draws).ok_or("iteration overflow")? {
        let (a, sigma) = draw_var(&z, p, &mut rng)?;
        let (l, var) = measure(&data, &z, slow, &mut rng)?;
        factors(&data, &mut z, &l, &var, &a, &sigma, &mut rng)?;
        if iter >= burn {
            samples.push(data.finish(&z, l, a, sigma)?)
        }
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn band_matches_dense() {
        let mut b = M::from_column_slice(2, 4, &[4., 1., 3., -1., 2., 0.5, 1., 0.]);
        let dense = M::from_fn(4, 4, |i, j| {
            if i.abs_diff(j) < 2 {
                b[(i.abs_diff(j), i.min(j))]
            } else {
                0.
            }
        });
        let mut h = [1., -1., 0., 2.];
        let noise = [2., 0., -1., 1.];
        let l = dense.cholesky().unwrap().l();
        let expected = l
            .tr_solve_lower_triangular(
                &(l.solve_lower_triangular(&M::from_column_slice(4, 1, &h))
                    .unwrap()
                    + M::from_column_slice(4, 1, &noise)),
            )
            .unwrap();
        band_draw(&mut b, &mut h, &noise).unwrap();
        assert!((expected - M::from_column_slice(4, 1, &h)).norm() < 1e-12);
    }

    #[test]
    fn wide_orthogonal_basis() {
        let basis = M::from_fn(128, 104, |i, j| {
            f64::from((i & (j + 1)).count_ones() % 2) * 2. - 1.
        });
        let policy_column = basis.column(103);
        let policy = policy_column.as_slice();
        let mut panel = basis.columns(0, 102).into_owned();
        for j in 2..102 {
            for i in 0..128 {
                panel[(i, j)] += basis[(i, j % 2)]
            }
        }
        let slow: Vec<_> = (0..102).map(|j| j < 10).collect();
        let fit = pca(&panel, policy, &slow, 2, 2).unwrap();
        let draws = gibbs(&panel, policy, &slow, 2, 2, 1, 2, 10).unwrap();
        assert_ne!(draws[0].factors, draws[1].factors);
        assert_eq!(draws[0].loadings.view((0, 0), (2, 2)), M::identity(2, 2));
        for f in draws.iter().chain([&fit]) {
            let shock = f.covariance.clone().cholesky().unwrap().l();
            let irf = f.project(&shock).unwrap();
            assert_eq!(irf.shape(), (102, 3));
            assert_eq!(irf.column(2).rows(0, 10).norm(), 0.);
        }
    }
}
