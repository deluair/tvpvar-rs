"""Check every response and variance share before recording timings."""

import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import scipy.linalg as la
import statsmodels

N, H = 12, 40
data = Path("benchmarks/macrodata.csv")
digest = hashlib.sha256(data.read_bytes()).hexdigest()
assert digest == "d93c0d3a7a77ef83c3af14e46032bb1d02ae3a512b22ab94159a8ca226fcf708"
y = np.diff(np.loadtxt(data, delimiter=",", skiprows=1)[:, 2:], axis=0)


def verify_cli():
    from io import BytesIO
    from tempfile import TemporaryDirectory

    from scipy.special import logsumexp, softmax
    from scipy.stats import multivariate_normal

    def cli(mode, *args):
        command = ["target/release/tvpvar-cli", mode, str(path), *map(str, args)]
        buf = subprocess.check_output(command)
        rows = np.loadtxt(BytesIO(buf), delimiter=",", skiprows=1)
        assert np.isfinite(rows).all()
        return rows

    with TemporaryDirectory() as directory:
        path = Path(directory) / "sample.csv"
        # First differences of real aggregates, change in CPI and change in bill rate.
        panel = y[:, [0, 1, 2, 3, 4, 5, 7]]
        np.savetxt(path, panel, delimiter=",")
        t = len(panel)
        z = (panel - panel.mean(0)) / panel.std(0)
        slow = la.svd(z[:, :4], full_matrices=False)[0][:, :2] * np.sqrt(t)
        common = la.svd(z[:, :-1], full_matrices=False)[0][:, :2] * np.sqrt(t)
        rate = z[:, -1:]
        clean = common - rate @ la.lstsq(np.hstack((slow, rate)), common)[0][-1:]
        factors = np.hstack((clean, rate))
        loads = la.lstsq(factors, z[:, :-1])[0]
        loads[:2, :4] = la.lstsq(clean, z[:, :4])[0]
        loads[2, :4] = 0
        design = np.column_stack((np.ones(t - 1), factors[:-1]))
        slopes = la.lstsq(design, factors[1:])[0]
        resid = factors[1:] - design @ slopes
        impact = la.cholesky(resid.T @ resid / (t - 1), lower=True)[:, -1]
        actual = cli("pca", 1, 8, 2, 4)[:, -1].reshape(8, 6, 3)
        for h in range(8):
            projected = (impact @ loads) * panel.std(0)[:-1]
            np.testing.assert_allclose(actual[h, :, -1], projected, atol=1e-9)
            impact = impact @ slopes[1:]
        draws = cli("gibbs", 2, 8, 2, 4, 3, 4, 11)[:, -1].reshape(4, 8, 6, 3)
        assert (draws[:, 0, :4, -1] == 0).all()
        assert draws[:, 1, 0, -1].std() > 0

        obs = z[:, -2:]
        np.savetxt(path, obs, delimiter=",")
        sv = cli("sv", 1, 3, 2, 2, 17, 19).reshape(2, 2, t - 1, 3, 2, 2, 9)
        np.testing.assert_allclose(sv[..., 7].sum(-1), 1.0, atol=1e-13, rtol=0.0)
        diag = sv[:, :, :, 0, :, :, 6].diagonal(axis1=-2, axis2=-1)
        np.testing.assert_allclose(
            2 * np.log(diag), sv[:, :, :, 0, :, 0, 8], atol=1e-13
        )

        result = cli("dma-risk", 0.98, "1,0.96,0.97,0.1", "2,0.99,0.97,0.1")
        scores, predictions, variances = [], [], []
        for p, discount in [(1, 0.96), (2, 0.99)]:
            prec = np.diag([1.0] + [10.0, 10.0] + [40.0, 40.0] * (p - 1))
            rhs = np.zeros((1 + 2 * p, 2))
            sigma = np.eye(2)
            scores.append([])
            predictions.append([])
            variances.append([])
            for i in range(2, t):
                x = np.r_[1.0, obs[i - p : i][::-1].ravel()]
                prec *= discount
                rhs *= discount
                mean = x @ la.solve(prec, rhs)
                cov = sigma * (1 + x @ la.solve(prec, x))
                predictions[-1].append(mean)
                variances[-1].append(cov.diagonal())
                scores[-1].append(multivariate_normal.logpdf(obs[i], mean, cov))
                prec += np.outer(x, x)
                rhs += np.outer(x, obs[i])
                error = obs[i] - x @ la.solve(prec, rhs)
                sigma = 0.97 * sigma + 0.03 * np.outer(error, error)
        weights = np.ones(2) / 2
        expected_rows = []
        for i, score in enumerate(np.array(scores).T):
            prior = softmax(0.98 * np.log(weights))
            weights = softmax(np.log(prior) + score)
            means = np.asarray(predictions)[:, i]
            pred = prior @ means
            var = prior @ (np.asarray(variances)[:, i] + (means - pred) ** 2)
            expected_rows.append(
                np.r_[i + 2, pred, weights, var, logsumexp(np.log(prior) + score)]
            )
        np.testing.assert_allclose(result, expected_rows, atol=1e-11, rtol=1e-10)


THREADS = min(6, os.cpu_count() or 1)
DATA = {
    "monthly": (
        "a39d8985bc5926a0e9f7fdfe23071472f0550ea727e14c42cfba7f94364360c6",
        799,
        110,
    ),
    "industries": (
        "3f891229ebf4511f023b0f7610aa91f357a40b7650c0b67d4481cd2c3e9dd539",
        6748,
        49,
    ),
    "FEDFUNDS": (
        "7e5e2231b51b81124cf04ec3b8bb9c0fa789fa61a18d0de72560683ab8c02849",
        869,
        1,
    ),
}


def read(name):
    path = Path(f"data/{name}.csv")
    checksum, t, n = DATA[name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, n + 1), ndmin=2)
    assert a.shape == (t, n) and np.isfinite(a).all()
    return a


def windows(panel, width, stride, policy):
    # Within-window principal scores and ridge VAR, prepared once for all engines.
    ends = list(range(len(panel), width - 1, -stride))
    if ends[-1] != width:
        ends.append(width)
    for end in ends:
        w = panel[end - width : end]
        z = (w - w.mean(0)) / w.std(0)
        x = z[:, :-1] if policy else z
        vec = la.eigh(
            x.T @ x, subset_by_index=(x.shape[1] - N + int(policy), x.shape[1] - 1)
        )[1][:, ::-1]
        scores = x @ vec
        scores /= scores.std(0)
        if policy:
            scores = np.column_stack((scores, z[:, -1]))
        design = np.column_stack((np.ones(width - 2), scores[1:-1], scores[:-2]))
        b = la.solve(
            design.T @ design + np.eye(1 + 2 * N), design.T @ scores[2:], assume_a="pos"
        )
        e = scores[2:] - design @ b
        a = la.cholesky(e.T @ e / len(e), lower=True)
        yield np.vstack((b, a.T))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def benchmark(name, panel, width, stride, policy):
    inputs = np.array(list(windows(panel, width, stride, policy))[::-1], dtype="<f8")
    count = len(inputs)
    raw = inputs.tobytes()
    lags = inputs[:, 1:25].reshape(count, 2, N, N)
    out = np.empty((count, 2, H, N, N))
    irf, fevd = out[:, 0], out[:, 1]
    work = np.empty_like(irf[:, 0])
    totals = np.empty_like(fevd[:, :, :1, :])

    def compute():
        irf[:, 0] = inputs[:, 25:]
        for h in range(1, H):
            np.matmul(irf[:, h - 1], lags[:, 0], out=irf[:, h])
            if h > 1:
                np.matmul(irf[:, h - 2], lags[:, 1], out=work)
                irf[:, h] += work
        np.square(irf, out=fevd)
        np.cumsum(fevd, axis=1, out=fevd)
        np.add.reduce(fevd, axis=2, keepdims=True, out=totals)
        fevd[:] /= totals

    times = []
    for _ in range(11):
        start = perf_counter_ns()
        compute()
        times.append(perf_counter_ns() - start)
    samples = {"numpy": times[2:]}
    companion = np.zeros((count, 2 * N, 2 * N))
    companion[:, :N] = inputs[:, 1:25].transpose(0, 2, 1)
    companion[:, N:, :N] = np.eye(N)
    state = np.zeros((count, 2 * N, N))
    state[:, :N] = inputs[:, 25:].transpose(0, 2, 1)
    max_diff = 0.0
    for h in range(H):
        max_diff = max(
            max_diff, float(np.max(np.abs(irf[:, h] - state[:, :N].transpose(0, 2, 1))))
        )
        state = companion @ state
    assert np.isfinite(out).all() and max_diff <= 1e-10
    np.testing.assert_allclose(fevd.sum(axis=2), 1.0, atol=1e-14, rtol=0)
    checksums = {"numpy": sha(out.astype("<f8", copy=False))}
    errors = {}
    rust = None
    for engine, cmd in (
        ("rust", ["target/release/kernel"]),
        ("clang", ["target/reference", str(count)]),
    ):
        run = subprocess.run(
            [*cmd, str(THREADS)], input=raw, capture_output=True, check=True
        )
        samples[engine] = list(map(int, run.stderr.splitlines()))
        checksums[engine] = sha(run.stdout)
        values = np.frombuffer(run.stdout, dtype="<f8").reshape(out.shape)
        if engine == "rust":
            rust = values
        errors[engine + "_vs_numpy"] = float(np.max(np.abs(values - out)))
    errors["rust_vs_clang"] = float(np.max(np.abs(rust - values)))
    assert all(v <= 1e-10 for v in errors.values()), errors
    assert all(len(v) == 9 and min(v) > 0 for v in samples.values())
    med = {k: statistics.median(v) for k, v in samples.items()}
    speeds = {k: v / med["rust"] for k, v in med.items()}
    print(name, med, speeds, errors, flush=True)
    return {
        "dataset": name,
        "observations": len(panel),
        "series": panel.shape[1],
        "window": width,
        "stride": stride,
        "windows": count,
        "principal_components": N - int(policy),
        "include_policy": policy,
        "response_rows": count * H * N,
        "output_values": out.size,
        "input_sha256": sha(raw),
        "output_sha256": checksums,
        "max_abs_error": errors,
        "companion_max_abs_error": max_diff,
        "samples_ns": samples,
        "median_ns": med,
        "speedup": speeds,
    }


def empirical(monthly, industries):
    import csv
    from io import BytesIO
    from tempfile import TemporaryDirectory

    from statsmodels.regression.linear_model import OLS

    def run(*args):
        return subprocess.check_output(["target/release/tvpvar-cli", *map(str, args)])

    def table(*args):
        data = np.loadtxt(BytesIO(run(*args)), skiprows=1, delimiter=",", ndmin=2)
        assert np.isfinite(data).all()
        return data

    file = "data/monthly.csv"
    names = next(csv.reader(Path(file).read_text().splitlines()))[1:]
    pair = monthly[:, [names.index("UNRATE"), -1]]
    cols = ["--columns", "UNRATE,FEDFUNDS"]
    var = [*cols, "var", file, 2]
    x = np.column_stack([np.ones(len(pair) - 2), pair[1:-1], pair[:-2]])
    models = [OLS(y, x).fit() for y in pair[2:].T]
    ids = np.arange(len(x)) // 12
    expected = {}
    for key in (
        "ols",
        "hc0",
        "hc1",
        "hc2",
        "hc3",
        "hac:12",
        "crv1:12",
        "crv2:12",
        "crv3:12",
    ):
        actual = table(*var, key).reshape(2, 5, 6)
        for j, fit in enumerate(models):
            if key == "ols":
                se = fit.bse
            elif key.startswith("hc"):
                se = fit.get_robustcov_results(cov_type=key).bse
            elif key == "hac:12":
                se = fit.get_robustcov_results(
                    cov_type="HAC", maxlags=12, use_correction=False
                ).bse
            elif key == "crv1:12":
                se = fit.get_robustcov_results(
                    cov_type="cluster", groups=ids, use_correction=True
                ).bse
            else:
                a = la.pinv(x)
                scores = []
                for group in np.unique(ids):
                    ix = ids == group
                    block = np.eye(ix.sum()) - x[ix] @ a[:, ix]
                    adjustment = (
                        la.inv(block) if key == "crv3:12" else la.inv(la.sqrtm(block))
                    )
                    scores.append(a[:, ix] @ adjustment @ fit.resid[ix])
                se = la.norm(scores, axis=0)
            np.testing.assert_allclose(actual[j, :, 2], fit.params, rtol=0, atol=1e-10)
            np.testing.assert_allclose(actual[j, :, 3], se, rtol=0, atol=1e-10)
        expected[key] = float(actual[1, 2, 3])
        actual_beta = actual[1, 2, 2]
    boot = table(*var, "bootstrap:12:99:17")
    assert np.all(boot[:, 3] > 0)
    np.testing.assert_array_equal(boot, table(*var, "bootstrap:12:99:17"))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "pair.json"
        rows = [{"UNRATE": u, "FEDFUNDS": r} for u, r in pair]
        path.write_text(json.dumps(rows))
        assert run("var", path, 2, "ols") == run(*var, "ols")
        rows[2]["UNRATE"] = None
        path.write_text(json.dumps(rows))
        for content, message in [
            (rows, "missing"),
            (np.repeat(pair[:, 0:1], 2, axis=1).tolist(), "rank"),
        ]:
            path.write_text(json.dumps(content))
            result = subprocess.run(
                ["target/release/tvpvar-cli", "var", path, "2", "ols"],
                capture_output=True,
                check=False,
            )
            assert result.returncode == 1 and message in result.stderr.decode()
        path.write_text(json.dumps(rows))
        filled = run("--carry", "var", path, 2, "ols")
        rows[2]["UNRATE"] = rows[1]["UNRATE"]
        path.write_text(json.dumps(rows))
        assert filled == run("var", path, 2, "ols")

    def projections(mode, h, *args):
        data = table(mode, file, 2, h, 3, 56, *args).reshape(-1, h, 109, 4, 6)
        irf = data[..., 4]
        energy = (irf**2).cumsum(1)
        np.testing.assert_allclose(
            data[..., 5], energy / energy.sum(3, keepdims=True), rtol=0, atol=1e-12
        )
        assert np.all(irf[:, 0, :56, -1] == 0)
        return data

    projections("gibbs-shares", 4, 3, 4, 17)
    actual = projections("pca-shares", 13)[0]
    z = (monthly - monthly.mean(0)) / monthly.std(0)
    u = la.svd(z[:, :56], full_matrices=False)[0][:, :3]
    c = la.svd(z[:, :-1], full_matrices=False)[0][:, :3]
    rate = z[:, -1:]
    clean = c - rate @ la.lstsq(np.hstack((u, rate)), c)[0][-1:]
    f = np.hstack((clean, rate))
    loads = la.lstsq(f, z[:, :-1])[0]
    loads[:3, :56] = la.lstsq(clean, z[:, :56])[0]
    loads[-1, :56] = 0
    design = np.column_stack((np.ones(len(z) - 2), f[1:-1], f[:-2]))
    b = la.lstsq(design, f[2:])[0]
    e = f[2:] - design @ b
    impact = la.cholesky(e.T @ e / len(e), lower=True)
    state = np.vstack((impact, np.zeros_like(impact)))
    companion = np.vstack((b[1:].T, np.eye(4, 8)))
    ref = []
    for _ in range(13):
        ref.append((loads.T @ state[:4]) * monthly.std(0)[:-1, None])
        state = companion @ state
    ref = np.array(ref)
    energy = (ref**2).cumsum(0)
    np.testing.assert_allclose(actual[:, :, -1, 4], ref[:, :, -1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        actual[:, :, -1, 5], energy[:, :, -1] / energy.sum(2), rtol=0, atol=1e-10
    )
    indicators = ["INDPRO", "UNRATE", "PAYEMS", "GS10"]
    measured = {
        s: [float(actual[h, names.index(s), -1, 4]) for h in (0, 1, 12)]
        + [float(actual[12, names.index(s), -1, 5])]
        for s in indicators
    }
    stress = table(
        "dma-risk", "data/industries.csv", 0.98, "1,0.99,0.99,0.1", "2,0.995,0.99,0.1"
    )
    assert stress.shape == (len(industries) - 2, 102)
    assert (stress[:, 52:-1] > 0).all()
    np.testing.assert_allclose(stress[:, 50:52].sum(1), 1.0, rtol=0, atol=1e-12)
    sv_args = [*cols, "sv-summary", file, 1, 4, 250, 250, 798, 17, 19]
    rows = list(csv.DictReader(run(*sv_args).decode().splitlines()))
    sv = [
        {
            key: float(row[key])
            for key in ("q05", "median", "q95", "split_rhat", "acceptance")
        }
        for row in rows
        if row["quantity"] == "log_variance"
    ]
    assert len(sv) == 2 and all(row["q05"] < row["median"] < row["q95"] for row in sv)
    return {
        "policy_irfs_and_fevd": measured,
        "policy_sd": float(impact[-1, -1] * monthly.std(0)[-1]),
        "var_beta": float(actual_beta),
        "var_se": expected,
        "sv_last": sv,
        "dma_rows": len(stress),
    }


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


verify_cli()
monthly = read("monthly")
funds = read("FEDFUNDS")[:, 0]
np.testing.assert_allclose(
    monthly[:, -1], np.diff(funds)[-len(monthly) - 14 : -14], atol=1e-14, rtol=0
)
industries = read("industries")
results = {
    "kernel": "VAR(2) IRF and cumulative FEVD",
    "tolerance": 1e-10,
    "profile": "opt-level=3 lto=fat codegen-units=1",
    "window_preparation": "standardized principal scores, ridge VAR penalty I, lower Cholesky",
    "timed": "response recursion and normalization including native worker launch and join",
    "excluded": "process startup, input, PCA, fitting, allocation of output buffers, serialization",
    "numpy_execution": "batched matmul, cumsum and reductions in a single Python thread",
    "runs": 9,
    "n": N,
    "horizons": H,
    "warmups": 2,
    "threads_native": THREADS,
    "blas_threads": 1,
    "host": platform.platform(),
    "measured_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    "arch": platform.machine(),
    "cpu": version("sysctl", "-n", "machdep.cpu.brand_string")
    if platform.system() == "Darwin"
    else platform.processor() or platform.machine(),
    "logical_cpus": os.cpu_count(),
    "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
    "empirical": empirical(monthly, industries),
    "statsmodels": statsmodels.__version__,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "rustc": version("rustc", "-V"),
    "clang": version("clang", "--version"),
    "rscript": shutil.which("Rscript"),
    "rustflags": os.environ["RUSTFLAGS"],
    "c_flags": os.environ["C_FLAGS"],
    "dataset_sha256": {**{k: v[0] for k, v in DATA.items()}, "macrodata": digest},
    "workloads": [
        benchmark("monthly", monthly, 120, 1, True),
        benchmark("industries", industries, 252, 5, False),
    ],
}
Path("target/results.json").write_text(
    json.dumps(results, indent=2, allow_nan=False) + "\n"
)
