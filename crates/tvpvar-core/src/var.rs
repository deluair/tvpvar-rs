//! Conditional fixed VAR inference. Equation-wise marginal standard errors.
use crate::M;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

pub enum Errors<'a> {
    Classical,
    Hc(u8),
    Bartlett(usize),
    Cluster(u8, &'a [usize]),
    Block {
        length: usize,
        draws: usize,
        seed: u64,
    },
}

pub struct Estimate {
    pub beta: M,
    pub se: M,
    pub rank: usize,
    pub condition: f64,
    pub residuals: M,
}

fn inverse(x: &M) -> Result<(M, usize, f64), String> {
    let svd = x
        .clone()
        .try_svd(true, true, 5. * f64::EPSILON, 10000)
        .ok_or("design SVD failed")?;
    let s = &svd.singular_values;
    let tol = s[0] * x.nrows().max(x.ncols()) as f64 * f64::EPSILON;
    let rank = s.iter().filter(|&&v| v > tol).count();
    if rank != x.ncols() {
        return Err(format!(
            "VAR design rank {rank} of {}, coefficients unidentified",
            x.ncols()
        ));
    }
    let condition = s[0] / s[rank - 1];
    Ok((svd.pseudo_inverse(tol)?, rank, condition))
}

pub fn fit(y: &M, p: usize, errors: Errors<'_>) -> Result<Estimate, String> {
    let (t, n) = y.shape();
    if n == 0
        || p == 0
        || t <= p.saturating_add(1).saturating_add(p.saturating_mul(n))
        || !y.iter().all(|v| v.is_finite())
    {
        return Err("VAR needs finite data, positive lags and residual degrees of freedom".into());
    }
    let m = t - p;
    let x = crate::favar::design(y, p);
    let z = y.rows(p, m).into_owned();
    let (pinv, rank, condition) = inverse(&x)?;
    let b = &pinv * &z;
    let e = &z - &x * &b;
    let mut v = M::zeros(rank, n);
    let df = (m - rank) as f64;
    match errors {
        Errors::Classical => {
            for j in 0..n {
                let s = e.column(j).norm_squared() / df;
                for r in 0..rank {
                    v[(r, j)] = s * pinv.row(r).norm_squared()
                }
            }
        }
        Errors::Hc(kind @ 0..=3) => {
            for i in 0..m {
                let f = match kind {
                    0 => 1.,
                    1 => m as f64 / df,
                    _ => {
                        let h = 1. - x.row(i).transpose().dot(&pinv.column(i));
                        if h <= m as f64 * f64::EPSILON {
                            return Err("unit leverage".into());
                        }
                        h.powi(1 - i32::from(kind))
                    }
                };
                for j in 0..n {
                    for r in 0..rank {
                        v[(r, j)] += f * (pinv[(r, i)] * e[(i, j)]).powi(2)
                    }
                }
            }
        }
        Errors::Bartlett(l) if l < m => {
            // Overlapping sums with zero padding give nonnegative Bartlett variances.
            for j in 0..n {
                for r in 0..rank {
                    let mut sum = 0.;
                    for i in 0..m + l {
                        if i < m {
                            sum += pinv[(r, i)] * e[(i, j)]
                        }
                        if i > l {
                            let k = i - l - 1;
                            sum -= pinv[(r, k)] * e[(k, j)]
                        }
                        v[(r, j)] += sum * sum;
                    }
                }
            }
            v /= (l + 1) as f64;
        }
        Errors::Cluster(kind @ 1..=3, ids) if ids.len() == m => {
            let mut groups = BTreeMap::<usize, Vec<usize>>::new();
            for (i, &id) in ids.iter().enumerate() {
                groups.entry(id).or_default().push(i)
            }
            let g = groups.len();
            if g < 2 {
                return Err("need at least two clusters".into());
            }
            for ix in groups.values() {
                let a = pinv.select_columns(ix);
                let mut resid = e.select_rows(ix);
                if kind >= 2 {
                    let h = M::identity(ix.len(), ix.len()) - x.select_rows(ix) * &a;
                    let eig = h
                        .try_symmetric_eigen(f64::EPSILON, 10000)
                        .ok_or("cluster eigensolve failed")?;
                    if eig.eigenvalues.min() <= m as f64 * f64::EPSILON {
                        return Err("singular cluster leverage".into());
                    }
                    let mut rotated = eig.eigenvectors.tr_mul(&resid);
                    for (i, &d) in eig.eigenvalues.iter().enumerate() {
                        rotated
                            .row_mut(i)
                            .unscale_mut(if kind == 2 { d.sqrt() } else { d });
                    }
                    resid = eig.eigenvectors * rotated;
                }
                v += (a * resid).map(|s| s * s);
            }
            if kind == 1 {
                v *= g as f64 / (g - 1) as f64 * (m - 1) as f64 / df
            }
        }
        Errors::Block {
            length,
            draws,
            seed,
        } if draws >= 2 && (1..m).contains(&length) => {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut idx = vec![0; m];
            let mut mean = M::zeros(rank, n);
            for rep in 1..=draws {
                for chunk in idx.chunks_mut(length) {
                    let start = rng.random_range(0..m);
                    for (i, j) in chunk.iter_mut().enumerate() {
                        *j = (start + i) % m
                    }
                }
                let delta = inverse(&x.select_rows(&idx))?.0 * z.select_rows(&idx) - &mean;
                mean += &delta / (rep as f64);
                v += delta.map(|d| d * d) * ((rep - 1) as f64 / rep as f64);
            }
            v /= (draws - 1) as f64;
        }
        _ => return Err("invalid covariance type, lag, clusters or bootstrap schedule".into()),
    }
    if !condition.is_finite()
        || b.iter().chain(e.iter()).any(|a| !a.is_finite())
        || v.iter().any(|a| !a.is_finite() || *a < 0.)
    {
        return Err("nonfinite VAR estimate or variance".into());
    }
    Ok(Estimate {
        beta: b.transpose(),
        se: v.map(f64::sqrt).transpose(),
        rank,
        condition,
        residuals: e,
    })
}
