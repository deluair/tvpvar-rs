//! Primiceri triangular TVP-VAR. Use centered, scaled observations.
use crate::{M, Responses};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::{ChiSquared, StandardNormal};

pub struct Config {
    pub lags: usize,
    pub burn: usize,
    pub draws: usize,
    /// Prior mean innovation variances for coefficients, triangular rows and log variances.
    pub drift: [f64; 3],
    /// Correct KSC likelihood approximation with a pathwise MH step.
    pub correct: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            lags: 1,
            burn: 500,
            draws: 500,
            drift: [0.0001, 0.001, 0.01],
            correct: true,
        }
    }
}
pub struct Draw {
    pub coefficients: Vec<M>,
    pub triangular: Vec<M>,
    pub log_variance: M,
    pub q: M,
    pub s: Vec<M>,
    pub w: Vec<f64>,
    /// Acceptance of the KSC proposal, before the conditional slice sweep.
    pub accepted: Vec<bool>,
}
impl Draw {
    pub fn impact(&self, t: usize) -> Result<M, String> {
        let a = self.triangular.get(t).ok_or("date outside sample")?;
        let n = a.nrows();
        if a.ncols() != n || t >= self.log_variance.nrows() || n != self.log_variance.ncols() {
            return Err("invalid volatility shape".into());
        }
        let d = M::from_diagonal(
            &self
                .log_variance
                .row(t)
                .transpose()
                .map(|h| (0.5 * h).exp()),
        );
        let impact = a.solve_lower_triangular(&d).ok_or("singular impact")?;
        if d.diagonal().iter().any(|&v| v <= 0.) || impact.iter().any(|v| !v.is_finite()) {
            return Err("volatility out of range".into());
        }
        Ok(impact)
    }
    pub fn responses(&self, t: usize, horizons: usize) -> Result<Responses, String> {
        let a = self.impact(t)?;
        let mut r = Responses::new(a.nrows(), horizons);
        r.compute(self.coefficients.get(t).ok_or("missing coefficients")?, &a)?;
        Ok(r)
    }
}
fn chol(m: &mut M) -> Result<(), String> {
    for j in 0..m.nrows() {
        for i in j..m.nrows() {
            let mut v = m[(i, j)];
            for k in 0..j {
                v -= m[(i, k)] * m[(j, k)]
            }
            if i == j {
                if v <= 0. || !v.is_finite() {
                    return Err("nonpositive state covariance, check scaling and priors".into());
                }
                m[(j, j)] = v.sqrt()
            } else {
                m[(i, j)] = v / m[(j, j)]
            }
        }
    }
    Ok(())
}

// Random walk with independent scalar observations after triangular whitening.
struct Walk {
    x: M,
    z: M,
    y: M,
    r: M,
    mean: M,
    cov: Vec<M>,
    q: M,
    lq: M,
    work: M,
    v: Vec<f64>,
    u: Vec<f64>,
    noise: Vec<f64>,
    prior: f64,
}
impl Walk {
    fn new(d: usize, t: usize, n: usize, prior: f64) -> Self {
        Self {
            x: M::zeros(d, t),
            z: M::zeros(d, t * n),
            y: M::zeros(n, t),
            r: M::zeros(n, t),
            mean: M::zeros(d, t),
            cov: vec![M::zeros(d, d); t],
            q: M::identity(d, d) * prior,
            lq: M::zeros(d, d),
            work: M::zeros(d, d),
            v: vec![0.; d],
            u: vec![0.; d],
            noise: vec![0.; d],
            prior,
        }
    }
    fn sample(&mut self, rng: &mut StdRng) -> Result<(), String> {
        let (d, t) = self.x.shape();
        let n = self.y.nrows();
        self.mean.fill(0.);
        for h in 0..t {
            let (left, right) = self.cov.split_at_mut(h);
            let p = &mut right[0];
            if h == 0 {
                p.fill_with_identity()
            } else {
                p.copy_from(&left[h - 1]);
                *p += &self.q;
                self.mean
                    .as_mut_slice()
                    .copy_within((h - 1) * d..h * d, h * d);
            }
            let mut m = self.mean.column_mut(h);
            for i in 0..n {
                let z = self.z.column(h * n + i);
                self.v.fill(0.);
                for k in 0..d {
                    for (v, x) in self.v.iter_mut().zip(p.column(k).iter()) {
                        *v += x * z[k]
                    }
                }
                let mut f = self.r[(i, h)];
                let mut e = self.y[(i, h)];
                for j in 0..d {
                    f += z[j] * self.v[j];
                    e -= z[j] * m[j]
                }
                if f <= 0. || !f.is_finite() {
                    return Err("invalid predictive variance".into());
                }
                for j in 0..d {
                    let g = self.v[j] / f;
                    m[j] += g * e;
                    for (a, v) in p.column_mut(j).iter_mut().zip(&self.v) {
                        *a -= g * v
                    }
                }
            }
        }
        self.lq.copy_from(&self.q);
        chol(&mut self.lq)?;
        // Condition independent forward simulations on the sampled next state.
        for h in (0..t).rev() {
            let p = &self.cov[h];
            self.work.copy_from(p);
            chol(&mut self.work)?;
            for v in &mut self.noise {
                *v = rng.sample(StandardNormal)
            }
            for j in 0..d {
                let mut a = self.mean[(j, h)];
                for k in 0..=j {
                    a += self.work[(j, k)] * self.noise[k]
                }
                self.x[(j, h)] = a;
            }
            if h + 1 < t {
                self.work.copy_from(p);
                self.work += &self.q;
                chol(&mut self.work)?;
                for v in &mut self.noise {
                    *v = rng.sample(StandardNormal)
                }
                for j in 0..d {
                    let mut delta = self.x[(j, h + 1)] - self.x[(j, h)];
                    for k in 0..=j {
                        delta -= self.lq[(j, k)] * self.noise[k]
                    }
                    for k in 0..j {
                        delta -= self.work[(j, k)] * self.u[k]
                    }
                    self.u[j] = delta / self.work[(j, j)];
                }
                for j in (0..d).rev() {
                    for k in j + 1..d {
                        self.u[j] -= self.work[(k, j)] * self.u[k]
                    }
                    self.u[j] /= self.work[(j, j)];
                }
                for k in 0..d {
                    for (x, a) in self.x.column_mut(h).iter_mut().zip(p.column(k).iter()) {
                        *x += a * self.u[k]
                    }
                }
            }
        }
        if self.x.iter().any(|v| !v.is_finite()) {
            return Err("state draw overflow".into());
        }
        Ok(())
    }
    // IW(d+3, 2*prior*I) updated by adjacent increments. Bartlett factor L A^-T.
    fn drift(&mut self, rng: &mut StdRng) -> Result<(), String> {
        let (d, t) = self.x.shape();
        self.work.fill(0.);
        for j in 0..d {
            self.work[(j, j)] = 2. * self.prior
        }
        for h in 1..t {
            for i in 0..d {
                self.v[i] = self.x[(i, h)] - self.x[(i, h - 1)]
            }
            for j in 0..d {
                for i in j..d {
                    self.work[(i, j)] += self.v[i] * self.v[j]
                }
            }
        }
        chol(&mut self.work)?;
        for j in 0..d {
            let chi: f64 = rng.sample(ChiSquared::new((d + 3 + t - 1 - j) as f64).unwrap());
            for k in 0..j {
                self.v[k] = rng.sample(StandardNormal)
            }
            for i in 0..d {
                let mut a = if i >= j { self.work[(i, j)] } else { 0. };
                for k in 0..j {
                    a -= self.lq[(i, k)] * self.v[k]
                }
                self.lq[(i, j)] = a / chi.sqrt();
            }
        }
        for i in 0..d {
            for j in 0..=i {
                let v = self.lq.row(i).dot(&self.lq.row(j));
                self.q[(i, j)] = v;
                self.q[(j, i)] = v;
            }
        }
        Ok(())
    }
}

// Kim, Shephard & Chib (1998), Table 4. Means are centered.
const KSC: [(f64, f64, f64); 7] = [
    (0.00730, -10.12999, 5.79596),
    (0.10556, -3.97281, 2.61369),
    (0.00002, -8.56686, 5.17950),
    (0.04395, 2.77786, 0.16735),
    (0.34001, 0.61942, 0.64009),
    (0.24566, 1.79518, 0.34023),
    (0.25750, -1.08819, 1.26261),
];
fn mixture(z: f64) -> ([f64; 7], f64) {
    let mut w = KSC.map(|(p, m, v)| p.ln() - 0.5 * (v.ln() + (z - m + 1.2704).powi(2) / v));
    let max = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for v in &mut w {
        sum += (*v - max).exp();
        *v = sum
    }
    (w, max + sum.ln())
}
// The floor belongs only to the auxiliary KSC observation. The target uses
// the original Gaussian residual, including when it is exactly zero.
fn correction(log_square: f64, h: f64, log_mix: f64) -> f64 {
    -0.5 * (h + (log_square - h).exp()) - log_mix
}

// Murray, Adams & MacKay (2010), applied to Gaussian random-walk bridges.
// Randomize block boundaries so no date is always adjacent to a fixed endpoint.
fn slice_bridges(h: &mut [f64], log_sq: &[f64], q: f64, rng: &mut StdRng) -> Result<(), String> {
    use std::f64::consts::TAU;
    const BLOCK: usize = 32;
    let mut start = 0;
    let mut end = rng.random_range(1..=BLOCK).min(h.len());
    let sd = q.sqrt();
    while start < h.len() {
        let n = end - start;
        let left = if start == 0 { 0. } else { h[start - 1] };
        let initial = if start == 0 { 1. } else { q };
        let mut center = [left; BLOCK];
        let mut noise = [0.; BLOCK];
        let mut candidate = [0.; BLOCK];
        noise[0] = initial.sqrt() * rng.sample::<f64, _>(StandardNormal);
        for j in 1..n {
            noise[j] = noise[j - 1] + sd * rng.sample::<f64, _>(StandardNormal);
        }
        if end < h.len() {
            // Condition the simulated walk on the next fixed state.
            let terminal = noise[n - 1] + sd * rng.sample::<f64, _>(StandardNormal);
            for j in 0..n {
                let gain = (initial + j as f64 * q) / (initial + n as f64 * q);
                center[j] += gain * (h[end] - left);
                noise[j] -= gain * terminal;
            }
        }
        let likelihood = |v: &[f64]| -> f64 {
            -0.5 * v
                .iter()
                .zip(&log_sq[start..end])
                .map(|(&x, &s)| x + (s - x).exp())
                .sum::<f64>()
        };
        let current = likelihood(&h[start..end]);
        if !current.is_finite() {
            return Err("nonfinite volatility likelihood".into());
        }
        let threshold = current + (-rng.random::<f64>()).ln_1p();
        let mut angle = TAU * rng.random::<f64>();
        let (mut lo, mut hi) = (angle - TAU, angle);
        loop {
            let (sin, cos) = angle.sin_cos();
            for j in 0..n {
                candidate[j] = center[j] + (h[start + j] - center[j]) * cos + noise[j] * sin;
            }
            if likelihood(&candidate[..n]) >= threshold {
                h[start..end].copy_from_slice(&candidate[..n]);
                break;
            }
            if angle == 0. || hi - lo <= f64::EPSILON {
                return Err("volatility slice bracket collapsed".into());
            }
            if angle < 0. {
                lo = angle
            } else {
                hi = angle
            }
            angle = lo + (hi - lo) * rng.random::<f64>();
        }
        start = end;
        end = (end + BLOCK).min(h.len());
    }
    Ok(())
}

fn chain(y: &M, c: &Config, seed: u64) -> Result<Vec<Draw>, String> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n = y.ncols();
    let t = y.nrows() - c.lags;
    let k = 1 + c.lags * n;
    let mut b = Walk::new(n * k, t, n, c.drift[0]);
    let mut rows: Vec<_> = (1..n).map(|i| Walk::new(i, t, 1, c.drift[1])).collect();
    let mut a = vec![M::identity(n, n); t];
    let mut h = M::zeros(t, n);
    let mut vol = Walk::new(1, t, 1, c.drift[2]);
    vol.z.fill(1.);
    let mut w = vec![c.drift[2]; n];
    let mut logs = vec![0.; t];
    let mut exact = vec![0.; t];
    let mut accepted = vec![false; n];
    let mut residual = M::zeros(t, n);
    let x = M::from_fn(k, t, |j, s| {
        if j == 0 {
            1.
        } else {
            y[(s + c.lags - 1 - (j - 1) / n, (j - 1) % n)]
        }
    });
    let mut out = Vec::new();
    for iter in 0..c.burn + c.draws {
        for s in 0..t {
            for i in 0..n {
                b.y[(i, s)] = 0.;
                b.r[(i, s)] = h[(s, i)].exp();
                if !b.r[(i, s)].is_finite() || b.r[(i, s)] <= 0. {
                    return Err("invalid volatility state".into());
                }
                for j in 0..=i {
                    let weight = a[s][(i, j)];
                    b.y[(i, s)] += weight * y[(s + c.lags, j)];
                    for l in 0..k {
                        b.z[(j * k + l, s * n + i)] = weight * x[(l, s)]
                    }
                }
            }
        }
        b.sample(&mut rng)?;
        for s in 0..t {
            for i in 0..n {
                residual[(s, i)] =
                    y[(s + c.lags, i)] - x.column(s).dot(&b.x.column(s).rows(i * k, k));
            }
        }
        for (idx, row) in rows.iter_mut().enumerate() {
            let i = idx + 1;
            for s in 0..t {
                row.y[(0, s)] = residual[(s, i)];
                row.r[(0, s)] = b.r[(i, s)];
                for j in 0..i {
                    row.z[(j, s)] = -residual[(s, j)]
                }
            }
            row.sample(&mut rng)?;
            for (s, matrix) in a.iter_mut().enumerate() {
                for j in 0..i {
                    matrix[(i, j)] = row.x[(j, s)]
                }
            }
            row.drift(&mut rng)?;
        }
        b.drift(&mut rng)?;
        for i in 0..n {
            vol.q[(0, 0)] = w[i];
            let mut ratio = 0.;
            for s in 0..t {
                let e: f64 = (0..=i).map(|j| a[s][(i, j)] * residual[(s, j)]).sum();
                if !e.is_finite() {
                    return Err("nonfinite structural residual".into());
                }
                exact[s] = 2. * e.abs().ln();
                logs[s] = exact[s].max(f64::EPSILON.ln());
                let z = logs[s] - h[(s, i)];
                let (cdf, l) = mixture(z);
                let u = rng.random::<f64>() * cdf[6];
                let (_, m, v) = KSC[cdf.partition_point(|&p| p <= u).min(6)];
                vol.y[(0, s)] = logs[s] - m + 1.2704;
                vol.r[(0, s)] = v;
                if c.correct {
                    ratio -= correction(exact[s], h[(s, i)], l)
                }
            }
            vol.sample(&mut rng)?;
            if c.correct {
                for (s, &log) in logs.iter().enumerate() {
                    let z = log - vol.x[(0, s)];
                    ratio += correction(exact[s], vol.x[(0, s)], mixture(z).1);
                }
            }
            if ratio.is_nan() {
                return Err("undefined volatility acceptance ratio".into());
            }
            accepted[i] = !c.correct || rng.random::<f64>().ln() < ratio;
            if !accepted[i] {
                vol.x.as_mut_slice().copy_from_slice(h.column(i).as_slice())
            }
            if c.correct {
                slice_bridges(vol.x.as_mut_slice(), &exact, w[i], &mut rng)?;
            }
            h.column_mut(i)
                .as_mut_slice()
                .copy_from_slice(vol.x.as_slice());
            vol.drift(&mut rng)?;
            w[i] = vol.q[(0, 0)];
        }
        if iter >= c.burn {
            out.push(Draw {
                coefficients: (0..t)
                    .map(|s| M::from_row_slice(n, k, b.x.column(s).as_slice()))
                    .collect(),
                triangular: a.clone(),
                log_variance: h.clone(),
                q: b.q.clone(),
                s: rows.iter().map(|r| r.q.clone()).collect(),
                w: w.clone(),
                accepted: accepted.clone(),
            });
        }
    }
    Ok(out)
}

/// Independent seeded chains in seed order. Concurrent workers are bounded by available CPUs.
pub fn fit(y: &M, c: &Config, seeds: &[u64]) -> Result<Vec<Vec<Draw>>, String> {
    if c.lags == 0
        || c.lags >= y.nrows()
        || y.ncols() == 0
        || !y.iter().all(|x| x.is_finite())
        || c.draws == 0
        || c.burn.checked_add(c.draws).is_none()
        || seeds.is_empty()
        || seeds
            .iter()
            .enumerate()
            .any(|(i, s)| seeds[..i].contains(s))
        || c.drift.iter().any(|&x| x <= 0. || !x.is_finite())
    {
        return Err("invalid observations, priors, chain seeds or schedule".into());
    }
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let mut result = Vec::new();
    for batch in seeds.chunks(workers) {
        let draws = std::thread::scope(|scope| {
            let handles = batch
                .iter()
                .map(|&seed| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || chain(y, c, seed))
                        .map_err(|e| e.to_string())
                })
                .collect::<Result<Vec<_>, _>>()?;
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| "chain worker panicked")?)
                .collect::<Result<Vec<_>, String>>()
        })?;
        result.extend(draws);
    }
    Ok(result)
}

pub struct Summary {
    pub quantiles: [f64; 3],
    pub split_rhat: Option<f64>,
}

/// Chain-major equal-length draws. Classical split R-hat omits odd middle draws.
/// Quantiles use linear interpolation at (N-1)p, including all retained draws.
pub fn summarize(mut values: Vec<f64>, draws: usize) -> Result<Summary, String> {
    if draws == 0
        || values.is_empty()
        || !values.len().is_multiple_of(draws)
        || values.iter().any(|x| !x.is_finite())
    {
        return Err("invalid chain lengths or nonfinite draws".into());
    }
    let minimum = values.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let half = draws / 2;
    let mut split_rhat = None;
    if half >= 2
        && values.len() / draws >= 2
        && maximum - minimum > 4. * f64::EPSILON * maximum.abs().max(minimum.abs())
    {
        let mut means = Vec::new();
        let mut within = 0.;
        for chain in values.chunks_exact(draws) {
            for part in [&chain[..half], &chain[draws - half..]] {
                let mean = part.iter().sum::<f64>() / half as f64;
                within += part.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (half - 1) as f64;
                means.push(mean);
            }
        }
        within /= means.len() as f64;
        let grand = means.iter().sum::<f64>() / means.len() as f64;
        let between =
            means.iter().map(|m| (m - grand).powi(2)).sum::<f64>() / (means.len() - 1) as f64;
        let r = ((half - 1) as f64 / half as f64 + between / within).sqrt();
        if within > 0. && r.is_finite() {
            split_rhat = Some(r)
        }
    }
    values.sort_unstable_by(f64::total_cmp);
    let quantiles = [0.05, 0.5, 0.95].map(|p| {
        let x = (values.len() - 1) as f64 * p;
        values[x.floor() as usize] * (1. - x.fract()) + values[x.ceil() as usize] * x.fract()
    });
    Ok(Summary {
        quantiles,
        split_rhat,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joint_smoothing_moments() {
        // y=(0,1), unit observation and state variances. Precision [[3,-1],[-1,2]].
        let mut walk = Walk::new(1, 2, 1, 1.);
        walk.z.fill(1.);
        walk.r.fill(1.);
        walk.y[1] = 1.;
        let mut rng = StdRng::seed_from_u64(9);
        let mut moments = [0.; 5];
        for _ in 0..50000 {
            walk.sample(&mut rng).unwrap();
            let a = walk.x[0];
            let b = walk.x[1];
            for (sum, v) in moments.iter_mut().zip([a, b, a * a, a * b, b * b]) {
                *sum += v
            }
        }
        for (sum, expected) in moments.iter().zip([0.2, 0.6, 0.44, 0.32, 0.96]) {
            assert!((sum / 50000. - expected).abs() < 0.02)
        }
    }
    #[test]
    fn bartlett_prior_mean() {
        let mut walk = Walk::new(3, 1, 1, 1.);
        let mut rng = StdRng::seed_from_u64(44);
        let mut sum = M::zeros(3, 3);
        for _ in 0..40000 {
            walk.drift(&mut rng).unwrap();
            sum += &walk.q;
        }
        assert!((sum / 40000. - M::identity(3, 3)).amax() < 0.06)
    }
    #[test]
    fn macro_chains() {
        let csv = include_str!("../../../benchmarks/macrodata.csv");
        let values: Vec<_> = csv
            .lines()
            .skip(1)
            .flat_map(|line| {
                line.split(',')
                    .skip(9)
                    .take(2)
                    .map(|x| x.parse::<f64>().unwrap() / 10.)
            })
            .collect();
        let y = M::from_row_slice(values.len() / 2, 2, &values);
        let mut c = Config {
            lags: 2,
            burn: 2,
            draws: 2,
            ..Config::default()
        };
        let result = fit(&y, &c, &[1, 2]).unwrap();
        let draw = &result[0][1];
        assert_ne!(draw.log_variance, result[1][1].log_variance);
        assert_eq!(
            draw.log_variance,
            fit(&y, &c, &[1]).unwrap()[0][1].log_variance
        );
        assert!(draw.q.clone().cholesky().is_some());
        for t in 0..y.nrows() - 2 {
            let r = draw.responses(t, 8).unwrap();
            for m in &r.fevd {
                for row in m.row_iter() {
                    assert!((row.sum() - 1.).abs() < 1e-12)
                }
            }
        }
        c.correct = false;
        assert!(fit(&y, &c, &[1]).is_ok());
        assert!(fit(&y, &c, &[1, 1]).is_err());
    }
}
