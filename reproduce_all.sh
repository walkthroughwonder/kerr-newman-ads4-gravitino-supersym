#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---verify-fast}"
PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "================================================================================"
echo " PAPER III: 2D 1/4-BPS SPIN-3/2 GRAVITINO & SU(1,1|1) SUITE ($MODE)"
echo "================================================================================"

echo "[1/4] Running live 1/4-BPS Killing spinor integrability audit (Gate P3-00)..."
"$PY" src/p3_00_killing_spinor_audit.py

echo "[2/4] Running live 5-geometry 16-component Rarita-Schwinger self-audit (Gate P3-01)..."
"$PY" src/p3_01_rs16_tetrad_operator.py

if [[ "$MODE" == "--full" ]]; then
  echo "[2b/4] Full recomputation of all Paper III datasets & figures (takes ~12 min on single core)..."
  "$PY" src/p3_05_gravitino_exact_analytic.py
  "$PY" src/p3_06_bps_path_and_formula.py
  "$PY" src/p3_07_chiral_selection_and_fermionic_pt.py
  "$PY" src/p3_08_ccmm_index_and_susy_pairing.py
  "$PY" src/p3_09_symmetries_ghosts_and_transversality.py
  "$PY" src/render_fig_paper3_gravitino.py
fi

echo "[3/4] Running 14-gate non-circular verification harness..."
"$PY" src/verify_all_paper3.py

echo "[4/4] Verifying SHA-256 cryptographic manifest..."
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 -c MANIFEST_SHA256.txt
else
  sha256sum -c MANIFEST_SHA256.txt
fi

echo "ALL PAPER III CHECKS PASSED CLEANLY!"
