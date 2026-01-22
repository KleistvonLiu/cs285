#!/usr/bin/env bash
set -euo pipefail

FILE="/home/kleist/Documents/Courses/cs285/homework_fall2023/hw4/experiments/mpc/reacher_ablation.yaml"

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <param> <value>"
  echo "Param must be one of: mpc_num_action_sequences, mpc_horizon, ensemble_size"
  exit 1
fi

PARAM="$1"
VALUE="$2"

case "${PARAM}" in
  mpc_num_action_sequences|mpc_horizon|ensemble_size)
    ;;
  *)
    echo "Unknown param: ${PARAM}"
    echo "Param must be one of: mpc_num_action_sequences, mpc_horizon, ensemble_size"
    exit 1
    ;;
esac

sed -i \
  -e "s/^${PARAM}:.*/${PARAM}: ${VALUE}/" \
  "${FILE}"

echo "Updated ${FILE}:"
grep -nE "^(mpc_num_action_sequences|mpc_horizon|ensemble_size):" "${FILE}"
