#!/bin/bash
# Long-term Forecasting: ETTh1 dataset (look_back=96, pred_window=96).
# Runs few-shot reasoning with dynamic features and memory retrieval.
# Usage:
#   bash scripts/long_term/ETTh.sh

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
cd "$PROJECT_ROOT"

if [ -f .env ]; then
  set -a
  . ./.env
  set +a
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.deepseek.com}"

export OPENAI_API_KEY="sk-84cf9bb401674b649d34cc5ecbf36a6a"
if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "OPENAI_API_KEY is not set. Put your DeepSeek API key in .env or export it before running." >&2
  exit 1
fi

echo "=========================================="
echo " Long-term Forecasting: ETTm1 (96->96)"
echo "=========================================="
python entry/ETTh/ETTh_96_96_image.py

echo "=========================================="
echo " Done."
echo "=========================================="
