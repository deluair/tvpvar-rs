#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export PYTHONOPTIMIZE=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
clang -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
if python3 -c 'import scipy.linalg, numpy' 2>/dev/null; then
    python3 benchmarks/check.py
else
    uv run --no-project --with scipy python benchmarks/check.py
fi
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print -quit)" ]]; then
    echo "Hosted workflows forbidden" >&2
    exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    forbidden=$(git ls-files -- '.github/workflows/*.yml' '.github/workflows/*.yaml' '.prompt.txt' '.events.jsonl' '.last.md' '.status' '.runner.sh' '.run.log' '*.DONE' 'target/*' '*__pycache__*')
    [[ -z "$forbidden" ]] || { printf 'Unexpected tracked files\n%s\n' "$forbidden" >&2; exit 1; }
fi
echo "Local gates passed"
