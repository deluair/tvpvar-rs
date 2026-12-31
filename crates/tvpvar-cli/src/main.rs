use std::{
    env, fs,
    io::{self, Write},
    process::ExitCode,
};
use tvpvar_core::{M, Responses, dma, favar, sv};

const HELP: &str = "Usage (headerless numeric CSV, chronological rows):
  tvpvar-cli sv FILE LAGS HORIZONS BURN DRAWS SEED [SEED ...]
  tvpvar-cli dma FILE ALPHA LAGS,LAMBDA,KAPPA,SHRINKAGE [...]
  tvpvar-cli pca FILE LAGS HORIZONS FACTORS SLOW_COUNT
  tvpvar-cli gibbs FILE LAGS HORIZONS FACTORS SLOW_COUNT BURN DRAWS SEED
For factor models, put slow indicators first and policy last.";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn read(path: &str) -> Result<M> {
    let data = fs::read_to_string(path)?;
    let mut values = Vec::new();
    let mut n = 0;
    for (i, line) in data.lines().enumerate() {
        let start = values.len();
        for item in line.split(',') {
            let value: f64 = item
                .trim()
                .parse()
                .map_err(|_| format!("invalid number on line {}", i + 1))?;
            if !value.is_finite() {
                return Err(format!("nonfinite number on line {}", i + 1).into());
            }
            values.push(value)
        }
        if i == 0 {
            n = values.len()
        }
        if n != values.len() - start {
            return Err(format!("ragged CSV on line {}", i + 1).into());
        }
    }
    if n == 0 {
        return Err("empty input".into());
    }
    Ok(M::from_row_slice(values.len() / n, n, &values))
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let a = &args;
    if a.is_empty() || a[0] == "--help" {
        println!("{HELP}");
        return Ok(());
    }
    if a.len() < 4 {
        return Err(HELP.into());
    }
    let y = read(&a[1])?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    if a[0] == "dma" {
        let models = a[3..]
            .iter()
            .map(|spec| -> Result<_> {
                let fields: Vec<_> = spec.split(',').collect();
                let [p, l, k, s] = fields.as_slice() else {
                    return Err(HELP.into());
                };
                Ok(dma::Model {
                    lags: p.parse()?,
                    lambda: l.parse()?,
                    kappa: k.parse()?,
                    shrinkage: s.parse()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let result = dma::fit(&y, &models, a[2].parse()?)?;
        write!(out, "date")?;
        for j in 0..y.ncols() {
            write!(out, ",forecast_{j}")?
        }
        for j in 0..models.len() {
            write!(out, ",weight_{j}")?
        }
        writeln!(out)?;
        for i in 0..result.forecast.nrows() {
            write!(out, "{}", y.nrows() - result.forecast.nrows() + i)?;
            for x in result
                .forecast
                .row(i)
                .iter()
                .chain(result.weights.row(i).iter())
            {
                write!(out, ",{x}")?
            }
            writeln!(out)?;
        }
    } else {
        let p = a[2].parse()?;
        let h: usize = a[3].parse()?;
        if h == 0 {
            return Err("horizons must include impact".into());
        }
        match a[0].as_str() {
            "sv" if a.len() >= 7 => {
                let seeds = a[6..]
                    .iter()
                    .map(|x| x.parse())
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let c = sv::Config {
                    lags: p,
                    burn: a[4].parse()?,
                    draws: a[5].parse()?,
                    ..Default::default()
                };
                let chains = sv::fit(&y, &c, &seeds)?;
                let mut r = Responses::new(y.ncols(), h);
                writeln!(
                    out,
                    "chain,draw,date,horizon,response,shock,irf,fevd,log_variance"
                )?;
                for (chain, samples) in chains.iter().enumerate() {
                    for (draw, d) in samples.iter().enumerate() {
                        for (t, b) in d.coefficients.iter().enumerate() {
                            r.compute(b, &d.impact(t)?)?;
                            for l in 0..h {
                                for i in 0..y.ncols() {
                                    for j in 0..y.ncols() {
                                        writeln!(
                                            out,
                                            "{chain},{draw},{},{l},{i},{j},{},{},{}",
                                            t + p,
                                            r.irf[l][(i, j)],
                                            r.fevd[l][(i, j)],
                                            d.log_variance[(t, i)]
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            "pca" | "gibbs" if a.len() == if a[0] == "pca" { 6 } else { 9 } => {
                let n = y.ncols() - 1;
                let k: usize = a[4].parse()?;
                let count: usize = a[5].parse()?;
                if count > n {
                    return Err("too many slow indicators".into());
                }
                let slow: Vec<_> = (0..n).map(|i| i < count).collect();
                let panel = y.columns(0, n).into_owned();
                let policy = y.column(n);
                let fits = if a[0] == "pca" {
                    vec![favar::pca(&panel, policy.as_slice(), &slow, k, p)?]
                } else {
                    favar::gibbs(
                        &panel,
                        policy.as_slice(),
                        &slow,
                        k,
                        p,
                        a[6].parse()?,
                        a[7].parse()?,
                        a[8].parse()?,
                    )?
                };
                let mut r = Responses::new(k + 1, h);
                writeln!(out, "draw,horizon,indicator,shock,irf")?;
                for (draw, fit) in fits.iter().enumerate() {
                    let impact = fit
                        .covariance
                        .clone()
                        .cholesky()
                        .ok_or("singular innovation covariance")?
                        .l();
                    r.compute(&fit.coefficients, &impact)?;
                    for (l, m) in r.irf.iter().enumerate() {
                        let projected = fit.project(m)?;
                        for i in 0..n {
                            for j in 0..=k {
                                writeln!(out, "{draw},{l},{i},{j},{}", projected[(i, j)])?;
                            }
                        }
                    }
                }
            }
            _ => return Err(HELP.into()),
        }
    }
    out.flush()?;
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
