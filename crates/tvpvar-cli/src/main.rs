use std::{
    env,
    io::{self, Write},
    process::ExitCode,
};
use tvpvar_core::{M, Responses, dma, favar, input, sv, var};

const HELP: &str = "Usage: tvpvar-cli [--columns NAME,NAME,...] [--carry] MODE FILE ...
CSV with optional header or JSON array of objects/rows. Chronological order.
  tvpvar-cli var FILE LAGS METHOD
    ols | hc0..hc3 | hac:BAND | crv1:SIZE..crv3:SIZE | bootstrap:BLOCK:DRAWS:SEED
  tvpvar-cli sv-summary FILE LAGS HORIZONS BURN DRAWS DATE SEED [SEED ...]
  tvpvar-cli sv FILE LAGS HORIZONS BURN DRAWS SEED [SEED ...]
  tvpvar-cli dma FILE ALPHA LAGS,LAMBDA,KAPPA,SHRINKAGE [...]
  tvpvar-cli pca FILE LAGS HORIZONS FACTORS SLOW_COUNT
  tvpvar-cli gibbs FILE LAGS HORIZONS FACTORS SLOW_COUNT BURN DRAWS SEED
Use dma-risk for predictive variance and log score, pca-shares or gibbs-shares for FEVD.
For factor models, put slow indicators first and policy last.";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn fixed(out: &mut impl Write, y: &M, p: usize, method: &str) -> Result<()> {
    use var::Errors;
    let ids;
    let spec = method.split(':').collect::<Vec<_>>();
    let errors = match spec.as_slice() {
        ["ols"] => Errors::Classical,
        [m @ ("hc0" | "hc1" | "hc2" | "hc3")] => Errors::Hc(m[2..].parse()?),
        ["hac", band] => Errors::Bartlett(band.parse()?),
        [m @ ("crv1" | "crv2" | "crv3"), block] => {
            let size: usize = block.parse()?;
            if size == 0 {
                return Err("expected positive cluster length".into());
            }
            ids = (0..y.nrows().saturating_sub(p))
                .map(|i| i / size)
                .collect::<Vec<_>>();
            Errors::Cluster(m[3..].parse()?, &ids)
        }
        ["bootstrap", length, draws, seed] => Errors::Block {
            length: length.parse()?,
            draws: draws.parse()?,
            seed: seed.parse()?,
        },
        _ => return Err(HELP.into()),
    };
    let fit = var::fit(y, p, errors)?;
    writeln!(out, "equation,term,coefficient,se,rank,condition")?;
    for i in 0..y.ncols() {
        for j in 0..fit.rank {
            writeln!(
                out,
                "{i},{j},{},{},{},{}",
                fit.beta[(i, j)],
                fit.se[(i, j)],
                fit.rank,
                fit.condition
            )?;
        }
    }
    Ok(())
}

fn summary(
    out: &mut impl Write,
    chains: &[Vec<sv::Draw>],
    t: usize,
    h: usize,
    p: usize,
) -> Result<()> {
    let n = chains[0][0].log_variance.ncols();
    let offset = t.checked_sub(p).ok_or("date must follow initial lags")?;
    let mut paths = Vec::new();
    for chain in chains {
        for draw in chain {
            paths.push(draw.responses(offset, h)?);
        }
    }
    let draws = chains[0].len();
    writeln!(
        out,
        "date,horizon,response,shock,quantity,q05,median,q95,split_rhat,acceptance"
    )?;
    for i in 0..n {
        let acceptance =
            chains.iter().flatten().filter(|d| d.accepted[i]).count() as f64 / paths.len() as f64;
        let mut report = |l: usize, j: usize, quantity: &str, values: Vec<f64>| -> Result<()> {
            let stats = sv::summarize(values, draws)?;
            let [lo, med, hi] = stats.quantiles;
            let rhat = stats
                .split_rhat
                .map_or_else(|| "NA".to_owned(), |v| v.to_string());
            writeln!(
                out,
                "{t},{l},{i},{j},{quantity},{lo},{med},{hi},{rhat},{acceptance}"
            )?;
            Ok(())
        };
        report(
            0,
            i,
            "log_variance",
            chains
                .iter()
                .flatten()
                .map(|d| d.log_variance[(offset, i)])
                .collect(),
        )?;
        for l in 0..h {
            for j in 0..n {
                report(
                    l,
                    j,
                    "irf",
                    paths.iter().map(|r| r.irf[l][(i, j)]).collect(),
                )?;
                report(
                    l,
                    j,
                    "fevd",
                    paths.iter().map(|r| r.fevd[l][(i, j)]).collect(),
                )?;
            }
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let mut iter = env::args().skip(1).peekable();
    let mut missing = input::Missing::Reject;
    let mut columns = String::new();
    loop {
        match iter.peek().map(String::as_str) {
            Some("--carry") => {
                iter.next();
                missing = input::Missing::Carry;
            }
            Some("--columns") => {
                iter.next();
                columns = iter.next().filter(|v| !v.is_empty()).ok_or(HELP)?;
            }
            _ => break,
        }
    }
    let args: Vec<_> = iter.collect();
    let a = &args;
    if a.is_empty() || a[0] == "--help" {
        println!("{HELP}");
        return Ok(());
    }
    if a.len() < 4 {
        return Err(HELP.into());
    }
    let panel = input::read(
        &a[1],
        &columns.split_terminator(',').collect::<Vec<_>>(),
        missing,
    )?;
    if panel.carried > 0 {
        eprintln!("carried forward {} missing observations", panel.carried)
    }
    let y = panel.values;
    let mut out = io::BufWriter::new(io::stdout().lock());
    if a[0] == "var" && a.len() == 4 {
        fixed(&mut out, &y, a[2].parse()?, &a[3])?;
    } else if a[0] == "dma" || a[0] == "dma-risk" {
        let risk = a[0] == "dma-risk";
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
        if risk {
            for j in 0..y.ncols() {
                write!(out, ",variance_{j}")?
            }
            write!(out, ",log_score")?;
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
            if risk {
                for v in result.variance.row(i).iter() {
                    write!(out, ",{v}")?
                }
                write!(out, ",{}", result.log_score[i])?;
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
            "sv" | "sv-summary" if a.len() >= 7 + usize::from(a[0] == "sv-summary") => {
                let summarize = a[0] == "sv-summary";
                let seeds = a[6 + usize::from(summarize)..]
                    .iter()
                    .map(|x| x.parse())
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let c = sv::Config {
                    lags: p,
                    burn: a[4].parse()?,
                    draws: a[5].parse()?,
                    ..Default::default()
                };
                if summarize && !(p..y.nrows()).contains(&a[6].parse::<usize>()?) {
                    return Err("summary date outside estimation sample".into());
                }
                // Lower bound from the stacked state covariances and retained paths.
                let n = y.ncols() as f64;
                let t = y.nrows().saturating_sub(p) as f64;
                let d = n * (1. + p as f64 * n);
                let active = seeds
                    .len()
                    .min(std::thread::available_parallelism().map_or(1, usize::from));
                let retained = t * (d + n * n + n)
                    + d * d
                    + if summarize { 2. * h as f64 * n * n } else { 0. };
                let mib = (active as f64 * t * d * d
                    + seeds.len() as f64 * c.draws as f64 * retained)
                    * 8.
                    / 1048576.;
                let limit = env::var("TVPVAR_MEMORY_MIB").map_or(Ok(4096usize), |v| v.parse())?;
                if mib > limit as f64 {
                    return Err(format!("SV requires at least {mib:.0} MiB. Select fewer columns or adjust TVPVAR_MEMORY_MIB (currently {limit}).").into());
                }
                let chains = sv::fit(&y, &c, &seeds)?;
                if summarize {
                    summary(&mut out, &chains, a[6].parse()?, h, p)?;
                    out.flush()?;
                    return Ok(());
                }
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
            "pca" | "pca-shares" | "gibbs" | "gibbs-shares"
                if a.len() == if a[0].starts_with("pca") { 6 } else { 9 } =>
            {
                let shares = a[0].ends_with("-shares");
                let n = y.ncols() - 1;
                let k: usize = a[4].parse()?;
                let count: usize = a[5].parse()?;
                if count > n {
                    return Err("too many slow indicators".into());
                }
                let slow: Vec<_> = (0..n).map(|i| i < count).collect();
                let panel = y.columns(0, n).into_owned();
                let policy = y.column(n);
                let fits = if a[0].starts_with("pca") {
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
                writeln!(
                    out,
                    "draw,horizon,indicator,shock,irf{}",
                    if shares { ",fevd" } else { "" }
                )?;
                for (draw, fit) in fits.iter().enumerate() {
                    let impact = fit
                        .covariance
                        .clone()
                        .cholesky()
                        .ok_or("singular innovation covariance")?
                        .l();
                    r.compute(&fit.coefficients, &impact)?;
                    let path = shares.then(|| fit.project_path(&r)).transpose()?;
                    for (l, m) in r.irf.iter().enumerate() {
                        let projection;
                        let projected = if let Some(ref path) = path {
                            &path.irf[l]
                        } else {
                            projection = fit.project(m)?;
                            &projection
                        };
                        for i in 0..n {
                            for j in 0..=k {
                                write!(out, "{draw},{l},{i},{j},{}", projected[(i, j)])?;
                                if let Some(ref path) = path {
                                    write!(out, ",{}", path.fevd[l][(i, j)])?
                                }
                                writeln!(out)?;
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
