#!/usr/bin/env bash
set -euo pipefail

# =========================
# Settings you have to set as your own
# =========================
MODEL_ROOT="/mnt/shared/llm"
TOKEN_FILE="/mnt/.secrets/model_tokens"
LOG_DIR="/mnt/logs/vllm"


# format in this file:
# llama=xxx
# mistral=xxx
# baichuan=xxx

# =========================
# Check arguments
# =========================
# =========================
# Default values
# =========================
MODEL_ID=""
NUM_GPUS=1
PORT_NUM=8100
MAX_LEN=8192
EXTRA_ARGS=()

# =========================
# Parse arguments
# =========================
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL_ID="$2"
      shift 2
      ;;
    --num-gpus)
      NUM_GPUS="$2"
      shift 2
      ;;
    --port)
      PORT_NUM="$2"
      shift 2
      ;;
    --max-len)
      MAX_LEN="$2"
      shift 2
      ;;
    --help|-h)
      echo "Usage:"
      echo "  bash $0 \\"
      echo "    --model <org/model-name> \\"
      echo "    [--num-gpus N] \\"
      echo "    [--port PORT] \\"
      echo "    [--max-len MAX_LEN] \\"
      echo "    [extra vLLM args...]"
      exit 0
      ;;
    *)
      # unknown arg → pass through
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done


if [[ -z "$MODEL_ID" ]]; then
  echo "[ERROR] --model is required"
  exit 1
fi


# make sure in this format: org/model 
if [[ "$MODEL_ID" != */* ]]; then
  echo "[ERROR] Invalid model id format: $MODEL_ID"
  echo "Expected format: <org>/<model-name>"
  exit 1
fi

MODEL_FAMILY="${MODEL_ID%%/*}"
MODEL_NAME="${MODEL_ID##*[\\/]}"

# =========================
# Model / HF cache config
# =========================

export HF_HOME="$MODEL_ROOT"
export HF_HUB_CACHE="$MODEL_ROOT"
export TRANSFORMERS_CACHE="$MODEL_ROOT"

# =========================
# Load model API token
# =========================

if [ ! -f "$TOKEN_FILE" ]; then
  echo "[ERROR] Token file not found: $TOKEN_FILE"
  exit 1
fi

TOKEN_KEY=""

case "$MODEL_FAMILY" in
  meta-llama)
    TOKEN_KEY="llama"
    ;;
  openai)
    TOKEN_KEY="openai"
    ;;
  anthropic)
    TOKEN_KEY="anthropic"
    ;;
  *)
    # Unknown model family: skip silently
    ;;
esac

if [ -n "$TOKEN_KEY" ]; then
  MODEL_API_TOKEN="$(
    grep -E "^${TOKEN_KEY}\s*=" "$TOKEN_FILE" \
    | head -n1 \
    | cut -d= -f2- \
    | tr -d '[:space:]'
  )"

  if [ -n "$MODEL_API_TOKEN" ]; then
    export HF_TOKEN="$MODEL_API_TOKEN"
    export HUGGINGFACE_HUB_TOKEN="$MODEL_API_TOKEN"
  fi
fi


# =========================
# Verify model is loadable from Hugging Face
# =========================
python - <<EOF
from huggingface_hub import repo_exists
import sys

model_id = "$MODEL_ID"
if not repo_exists(model_id):
    print(f"[ERROR] Hugging Face repo not found or not accessible: {model_id}")
    sys.exit(1)
EOF

# =========================
# Server config
# =========================
HOST=0.0.0.0
PORT=$PORT_NUM
DTYPE=float16
GPU_UTIL=0.85
MAX_NUM_SEQS=1

# =========================
# Logging
# =========================
mkdir -p "$LOG_DIR"

TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="$LOG_DIR/vllm_${MODEL_NAME}_${TS}.log"

touch "$LOG_FILE"

# =========================
# Write startup config to log + terminal
# =========================
{
  echo "======================================"
  echo "Starting vLLM OpenAI server"
  echo "Model:        $MODEL_ID"
  echo "Host:         $HOST"
  echo "Port:         $PORT"
  echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-ALL}"
  echo "Tensor parallel size: $NUM_GPUS"
  echo "Max model len:        $MAX_LEN"
  echo "Max num seqs:         $MAX_NUM_SEQS"
  echo "GPU memory util:      $GPU_UTIL"
  echo "Log file:             $LOG_FILE"
  echo "Start time:           $(date)"
  echo "======================================"
  echo
} | tee "$LOG_FILE"

# =========================
# Launch vLLM OpenAI server
# =========================
uv run python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT" \
  --dtype "$DTYPE" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --trust-remote-code \
  --tensor-parallel-size "$NUM_GPUS" \
  --disable-custom-all-reduce \
  --enforce-eager \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOG_FILE"
