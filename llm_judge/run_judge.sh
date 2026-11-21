#!/usr/bin/env bash
# Qwen lives in a separate environment; never source the SALMONN overlay here.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${GPU_MODULE:-}" ]]; then
  module load "${GPU_MODULE}"
  module load "${CUDA_MODULE:-CUDA/12.8.0}"
fi
if [[ -n "${QWEN_ENV_SCRIPT:-}" ]]; then source "${QWEN_ENV_SCRIPT}"; fi
QWEN_PYTHON="${QWEN_PYTHON:-python}"
QWEN_MODEL="${QWEN_MODEL:-Qwen/Qwen3-32B}"
# Existing site overlays can validate their compiled kernels before server startup.
if declare -F qwen_runtime_preflight >/dev/null; then qwen_runtime_preflight; fi
export VLLM_CACHE_ROOT="${PWD}/.cache/vllm/${SLURM_JOB_ID:-terminal}"
export TRITON_CACHE_DIR="${PWD}/.cache/triton/judge/${SLURM_JOB_ID:-terminal}"
PORT="${QWEN_PORT:-$((24000 + ${SLURM_JOB_ID:-0} % 16000))}"
mkdir -p logs
"${QWEN_PYTHON}" -m vllm.entrypoints.cli.main serve "${QWEN_MODEL}" \
  --served-model-name qwen3-32b-judge --host 127.0.0.1 --port "${PORT}" \
  --tensor-parallel-size 1 --max-model-len 8192 --max-num-batched-tokens 8192 \
  --max-num-seqs 16 --gpu-memory-utilization 0.90 --generation-config vllm \
  --attention-backend FLASH_ATTN --enforce-eager \
  >"logs/${SLURM_JOB_ID:-terminal}-qwen-server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true; wait "${SERVER_PID}" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<360; attempt++)); do
  if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then break; fi
  kill -0 "${SERVER_PID}" || { echo 'Qwen server exited' >&2; exit 2; }
  sleep 5
done
curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null
ARGS=(--variant "${VARIANT:-full}" --dataset "${DATASET:-gigaspeech}" --base-url "http://127.0.0.1:${PORT}/v1")
[[ -z "${CHECKPOINT:-}" ]] || ARGS+=(--checkpoint "${CHECKPOINT}")
[[ -z "${OUTPUT_ROOT:-}" ]] || ARGS+=(--output-root "${OUTPUT_ROOT}")
"${QWEN_PYTHON}" scripts/evaluate.py judge "${ARGS[@]}"
