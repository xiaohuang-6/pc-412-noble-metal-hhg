#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHONOPTIMIZE:-}" && "${PYTHONOPTIMIZE}" != "0" ]]; then
  echo "ERROR: Refusing PYTHONOPTIMIZE=${PYTHONOPTIMIZE}; assertions must stay active." >&2
  exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

TMPBIN="$(mktemp -t pc412_cpp_XXXXXX)"
trap 'rm -f "${TMPBIN}"' EXIT

echo "[1/4] Compiling zero-dependency ISO C++17 verifier..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror scripts/cpp_verifier.cpp -o "${TMPBIN}"

echo "[2/4] Running Theorems 1-4, C++17 verifier, and dynamic primary-source audit..."
python3 -B scripts/theorem1_projectors_gauge.py
python3 -B scripts/theorem2_noble_metal_optics.py
python3 -B scripts/theorem3_silver_1d_gauge_benchmark.py
python3 -B scripts/theorem4_silver_fcc_9band_sbe.py
"${TMPBIN}" results/cpp_summary.json
python3 -B scripts/audit_sources.py

echo "[3/4] Running 28/28 verification & adversarial manifest-tamper tests..."
python3 -B scripts/check_all.py --verify-only

echo "[4/4] Checking hygiene (PYC_COUNT=0)..."
PYC_COUNT=$(find . -name '*.pyc' -o -name '__pycache__' | wc -l)
if [[ "${PYC_COUNT}" -ne 0 ]]; then
  echo "ERROR: Found ${PYC_COUNT} bytecode artifacts." >&2
  exit 1
fi
echo "VERIFY_SH_PASS PYC_COUNT=0"
