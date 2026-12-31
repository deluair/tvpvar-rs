#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export PYTHONOPTIMIZE=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
    arm64|aarch64) native="-mcpu=native" ;;
    *) native="-march=native" ;;
esac
export C_FLAGS="-std=c11 -O3 $native -pthread -Wall -Wextra -Werror"
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
clang $C_FLAGS benchmarks/reference.c -o target/reference
if [[ -x /tmp/sota-venv/bin/python ]]; then
    /tmp/sota-venv/bin/python benchmarks/check.py
elif python3 -c 'import scipy.linalg, numpy, statsmodels' 2>/dev/null; then
    python3 benchmarks/check.py
else
    uv run --no-project --with scipy --with statsmodels python benchmarks/check.py
fi
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print -quit)" ]]; then
    echo "Hosted workflows forbidden" >&2
    exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    forbidden=$(git ls-files -- '*.log' '*.dta' '.github/workflows/*.yml' '.github/workflows/*.yaml' '.prompt.txt' '.events.jsonl' '.last.md' '.status' '.runner.sh' '.run.log' '*.DONE' 'target/*' '*__pycache__*')
    [[ -z "$forbidden" ]] || { printf 'Unexpected tracked files\n%s\n' "$forbidden" >&2; exit 1; }
fi
echo "Local gates passed"
