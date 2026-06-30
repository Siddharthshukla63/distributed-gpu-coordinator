#!/usr/bin/env bash
# run_cluster.sh - one-command driver for the GPU cluster coordinator.
#
# Usage:
#   ./scripts/run_cluster.sh build     # build the C++ extension + install pkg
#   ./scripts/run_cluster.sh train     # run the end-to-end training simulation
#   ./scripts/run_cluster.sh chaos     # run the failure-injection demo
#   ./scripts/run_cluster.sh bench     # run the performance benchmarks
#   ./scripts/run_cluster.sh test      # run the test suite
#   ./scripts/run_cluster.sh all       # build, test, train, chaos, bench
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"

build() {
  echo ">> Installing build deps and compiling the native ring engine..."
  $PY -m pip install -e . --break-system-packages -q || $PY -m pip install -e . -q
  echo ">> Build complete."
}

train() {
  echo ">> Running end-to-end training simulation..."
  $PY src/coordinator/main.py --config configs/cluster_config.yaml
}

chaos() {
  echo ">> Running chaos (node failure + recovery) demo..."
  $PY scripts/chaos_injector.py --world 4 --steps 40 --victim 2
}

bench() {
  echo ">> Running benchmarks..."
  $PY benchmarks/bench.py
}

test_suite() {
  echo ">> Running tests..."
  $PY -m pytest tests/ -v
}

case "${1:-all}" in
  build) build ;;
  train) train ;;
  chaos) chaos ;;
  bench) bench ;;
  test)  test_suite ;;
  all)   build && test_suite && train && chaos && bench ;;
  *) echo "unknown command: ${1:-}"; exit 1 ;;
esac
