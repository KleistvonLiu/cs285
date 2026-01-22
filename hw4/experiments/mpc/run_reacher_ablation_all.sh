#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

CONFIG_FILE="${ROOT_DIR}/hw4/experiments/mpc/reacher_ablation.yaml"
UPDATE_SCRIPT="${ROOT_DIR}/hw4/experiments/mpc/update_reacher_ablation.sh"
PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHONPATH_VALUE="${PYTHONPATH_VALUE:-${ROOT_DIR}/hw4}"

# TODO: replace each pair with your two target values.
MPCA_SEQ_VALUES=(500 1500)
MPC_HORIZON_VALUES=(5 15)
ENSEMBLE_VALUES=(1 5)

# TODO: set the baseline values you want to keep fixed.
BASE_MPCA_SEQ=1000
BASE_MPC_HORIZON=10
BASE_ENSEMBLE=3

reset_baseline() {
  bash "${UPDATE_SCRIPT}" "mpc_num_action_sequences" "${BASE_MPCA_SEQ}"
  bash "${UPDATE_SCRIPT}" "mpc_horizon" "${BASE_MPC_HORIZON}"
  bash "${UPDATE_SCRIPT}" "ensemble_size" "${BASE_ENSEMBLE}"
}

run_one() {
  local param="$1"
  local value="$2"

  echo "==> Resetting to baseline"
  reset_baseline
  echo "==> Setting ${param}=${value}"
  bash "${UPDATE_SCRIPT}" "${param}" "${value}"
  echo "==> Running training"
  PYTHONPATH="${PYTHONPATH_VALUE}" \
    "${PYTHON_BIN}" "${ROOT_DIR}/hw4/cs285/scripts/run_hw4.py" -cfg "${CONFIG_FILE}"
}

for value in "${MPCA_SEQ_VALUES[@]}"; do
  run_one "mpc_num_action_sequences" "${value}"
done

for value in "${MPC_HORIZON_VALUES[@]}"; do
  run_one "mpc_horizon" "${value}"
done

for value in "${ENSEMBLE_VALUES[@]}"; do
  run_one "ensemble_size" "${value}"
done
