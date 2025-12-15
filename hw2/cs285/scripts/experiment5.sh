#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT="cs285/scripts/run_hw2.py"
LOG_DIR="${LOG_DIR:-logs}"

# 建议从 repo 根目录运行（能找到 cs285/scripts/run_hw2.py）
if [[ ! -f "$SCRIPT" ]]; then
  echo "Error: cannot find $SCRIPT. Please run this script from the repo root." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"

lambdas=(0 0.95 0.98 0.99 1)

for lam in "${lambdas[@]}"; do
  exp_name="lunar_lander_lambda${lam}"
  log_file="${LOG_DIR}/${exp_name}.log"

  echo "================================================================="
  echo "Running LunarLander-v2 with noisy actions | gae_lambda=${lam}"
  echo "exp_name=${exp_name}"
  echo "log=${log_file}"
  echo "================================================================="

  "${PYTHON_BIN}" "${SCRIPT}" \
    --env_name LunarLander-v2 --ep_len 1000 \
    --discount 0.99 -n 300 -l 3 -s 128 -b 2000 -lr 0.001 \
    --use_reward_to_go --use_baseline --gae_lambda "${lam}" \
    --exp_name "${exp_name}" \
    |& tee "${log_file}"
done

echo "All runs finished. Logs saved to: ${LOG_DIR}/"