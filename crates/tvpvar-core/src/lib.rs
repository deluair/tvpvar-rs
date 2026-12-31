//! Observations are rows, variables are columns. All lags are newest first.
pub type M = nalgebra::DMatrix<f64>;
pub mod dma;
pub mod favar;
pub mod input;
pub mod sv;
pub mod var;

/// Frozen-date structural responses and cumulative variance shares, impact first.
pub struct Responses {
    pub irf: Vec<M>,
    pub fevd: Vec<M>,
}
impl Responses {
    pub fn new(n: usize, horizons: usize) -> Self {
        Self {
            irf: vec![M::zeros(n, n); horizons],
            fevd: vec![M::zeros(n, n); horizons],
        }
    }
    /// Reuses all buffers. B has an intercept followed by complete lag blocks.
    pub fn compute(&mut self, b: &M, impact: &M) -> Result<(), String> {
        let n = b.nrows();
        if n == 0
            || b.ncols() <= 1
            || !(b.ncols() - 1).is_multiple_of(n)
            || impact.shape() != (n, n)
            || self.irf.is_empty()
            || self.irf.len() != self.fevd.len()
            || self
                .irf
                .iter()
                .chain(&self.fevd)
                .any(|m| m.shape() != (n, n))
        {
            return Err("inconsistent response dimensions".into());
        }
        let p = (b.ncols() - 1) / n;
        self.irf[0].copy_from(impact);
        // Fixed column lengths let LLVM keep the accumulator in SIMD registers.
        macro_rules! dispatch {
            ($($d:literal),*) => { match n { $($d => return self.small::<$d>(b.as_slice(),p),)* _=>{} } };
        }
        dispatch!(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32
        );
        for h in 1..self.irf.len() {
            let (prev, rest) = self.irf.split_at_mut(h);
            let out = &mut rest[0];
            out.fill(0.);
            for lag in 1..=p.min(h) {
                for j in 0..n {
                    let dst = &mut out.as_mut_slice()[j * n..(j + 1) * n];
                    for k in 0..n {
                        let scale = prev[h - lag][(k, j)];
                        let a = b.column(1 + (lag - 1) * n + k);
                        for (v, x) in dst.iter_mut().zip(a.iter()) {
                            *v += x * scale;
                        }
                    }
                }
            }
        }
        for h in 0..self.irf.len() {
            let (prev, rest) = self.fevd.split_at_mut(h);
            for (i, (dst, x)) in rest[0].iter_mut().zip(self.irf[h].iter()).enumerate() {
                *dst = x * x + prev.last().map_or(0., |m| m[i]);
            }
        }
        for m in &mut self.fevd {
            for i in 0..n {
                let sum: f64 = (0..n).map(|j| m[(i, j)]).sum();
                if !sum.is_finite() || sum <= 0. {
                    return Err("undefined variance shares".into());
                }
                for j in 0..n {
                    m[(i, j)] /= sum;
                }
            }
        }
        Ok(())
    }
    fn small<const N: usize>(&mut self, b: &[f64], p: usize) -> Result<(), String> {
        let mut squares = [[0.; N]; N];
        let coefficients = b[N..].as_chunks::<N>().0;
        for h in 0..self.irf.len() {
            let (prev, rest) = self.irf.split_at_mut(h);
            let out: &mut [[f64; N]; N] = rest[0]
                .as_mut_slice()
                .as_chunks_mut::<N>()
                .0
                .try_into()
                .unwrap();
            if h > 0 {
                out.fill([0.; N]);
                for (lag, lagged) in prev.iter().rev().take(p).enumerate() {
                    let block: &[[f64; N]; N] = coefficients[lag * N..][..N].try_into().unwrap();
                    let past: &[[f64; N]; N] =
                        lagged.as_slice().as_chunks::<N>().0.try_into().unwrap();
                    for j in 0..N {
                        let mut col = out[j];
                        for (a, &scale) in block.iter().zip(&past[j]) {
                            for i in 0..N {
                                col[i] = a[i].mul_add(scale, col[i])
                            }
                        }
                        out[j] = col;
                    }
                }
            }
            let mut total = [0.; N];
            for j in 0..N {
                for (i, s) in total.iter_mut().enumerate() {
                    squares[j][i] = out[j][i].mul_add(out[j][i], squares[j][i]);
                    *s += squares[j][i];
                }
            }
            if total.iter().any(|v| !v.is_finite() || *v <= 0.) {
                return Err("undefined variance shares".into());
            }
            let shares: &mut [[f64; N]; N] = self.fevd[h]
                .as_mut_slice()
                .as_chunks_mut::<N>()
                .0
                .try_into()
                .unwrap();
            for j in 0..N {
                for (i, &s) in total.iter().enumerate() {
                    shares[j][i] = squares[j][i] / s
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lag_order_and_shares() {
        let mut r = Responses::new(2, 3);
        let b = M::from_row_slice(2, 5, &[9., 0., 1., 1., 0., 9., 1., 0., 0., 1.]);
        r.compute(&b, &M::identity(2, 2)).unwrap();
        assert_eq!(r.irf[2], M::identity(2, 2) * 2.);
        assert_eq!(r.fevd[2][(0, 0)], 5. / 6.);
        assert!(r.compute(&b, &M::zeros(2, 2)).is_err());
    }
}
