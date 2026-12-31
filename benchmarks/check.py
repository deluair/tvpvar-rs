"""Check every response and variance share before recording timings."""

import hashlib
import json
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import scipy.linalg as la

N, H = 12, 40
data = Path("benchmarks/macrodata.csv")
digest = hashlib.sha256(data.read_bytes()).hexdigest()
assert digest == "d93c0d3a7a77ef83c3af14e46032bb1d02ae3a512b22ab94159a8ca226fcf708"
y = np.diff(np.loadtxt(data, delimiter=",", skiprows=1)[:, 2:], axis=0)


def verify_cli():
    from io import BytesIO
    from tempfile import TemporaryDirectory

    from scipy.special import softmax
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

        result = cli("dma", 0.98, "1,0.96,0.97,0.1", "2,0.99,0.97,0.1")
        scores, predictions = [], []
        for p, discount in [(1, 0.96), (2, 0.99)]:
            prec = np.diag([1.0] + [10.0, 10.0] + [40.0, 40.0] * (p - 1))
            rhs = np.zeros((1 + 2 * p, 2))
            sigma = np.eye(2)
            scores.append([])
            predictions.append([])
            for i in range(2, t):
                x = np.r_[1.0, obs[i - p : i][::-1].ravel()]
                prec *= discount
                rhs *= discount
                mean = x @ la.solve(prec, rhs)
                cov = sigma * (1 + x @ la.solve(prec, x))
                predictions[-1].append(mean)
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
            expected_rows.append(
                np.r_[i + 2, prior @ np.asarray(predictions)[:, i], weights]
            )
        np.testing.assert_allclose(result, expected_rows, atol=1e-11, rtol=1e-10)


verify_cli()
inputs = []
for end in range(80, len(y) + 1):
    w = y[end - 80 : end]
    z = (w - w.mean(0)) / w.std(0)
    x = np.column_stack((np.ones(78), z[1:-1], z[:-2]))
    # Ridge regularization for short rolling windows.
    b = la.solve(x.T @ x + np.eye(25), x.T @ z[2:], assume_a="pos")
    e = z[2:] - x @ b
    a = la.cholesky(e.T @ e / len(e), lower=True)
    inputs.append(np.vstack((b, a.T)))

inputs = np.array(inputs, dtype="<f8")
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
        irf[:, h].fill(0)
        for l in range(min(h, 2)):
            for k in range(N):
                np.multiply(
                    irf[:, h - l - 1, :, k, None], lags[:, l, None, k, :], out=work
                )
                irf[:, h] += work
    np.square(irf, out=fevd)
    np.cumsum(fevd, axis=1, out=fevd)
    np.add.reduce(fevd, axis=2, keepdims=True, out=totals)
    fevd[:] /= totals


def timed(fn):
    samples = []
    for _ in range(11):
        start = perf_counter_ns()
        fn()
        samples.append(perf_counter_ns() - start)
    return samples[2:]


samples = {"numpy": timed(compute)}
# Independent companion-power check using BLAS, outside the timed recurrence.
companion = np.zeros((count, 2 * N, 2 * N))
companion[:, :N] = inputs[:, 1:25].transpose(0, 2, 1)
companion[:, N:, :N] = np.eye(N)
state = np.zeros((count, 2 * N, N))
state[:, :N] = inputs[:, 25:].transpose(0, 2, 1)
for h in range(H):
    np.testing.assert_allclose(
        irf[:, h], state[:, :N].transpose(0, 2, 1), atol=1e-11, rtol=1e-10
    )
    state = companion @ state
np.testing.assert_allclose(fevd.sum(axis=2), 1.0, atol=1e-14, rtol=0)
assert np.isfinite(out).all()
expected = out.astype("<f8", copy=False).tobytes()
checksums = {"numpy": hashlib.sha256(expected).hexdigest()}
for name, cmd in (
    ("clang", ["target/reference", str(count)]),
    ("rust", ["target/release/kernel"]),
):
    run = subprocess.run(cmd, input=raw, capture_output=True, check=True)
    samples[name] = list(map(int, run.stderr.splitlines()))
    checksums[name] = hashlib.sha256(run.stdout).hexdigest()
    assert run.stdout == expected, (name, checksums)
assert all(len(v) == 9 and min(v) > 0 for v in samples.values())
med = {k: statistics.median(v) for k, v in samples.items()}


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


result = {
    "kernel": "rolling VAR(2) IRF + cumulative FEVD",
    "windows": count,
    "n": N,
    "horizons": H,
    "warmups": 2,
    "samples_ns": samples,
    "median_ns": med,
    "speedup": {k: v / med["rust"] for k, v in med.items() if k != "rust"},
    "sha256": checksums,
    "input_sha256": hashlib.sha256(raw).hexdigest(),
    "dataset_sha256": digest,
    "host": platform.platform(),
    "arch": platform.machine(),
    "cpu": version("sysctl", "-n", "machdep.cpu.brand_string")
    if platform.system() == "Darwin"
    else platform.processor() or platform.machine(),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "rustc": version("rustc", "-V"),
    "clang": version("clang", "--version"),
    "c_flags": "-O3 -ffp-contract=off",
}
Path("benchmarks/results.json").write_text(json.dumps(result, indent=2) + "\n")
print(med, result["speedup"], checksums["rust"])
