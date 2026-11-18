#!/bin/bash
# Evaluate EPF (NP dataset, look_back=168, pred_window=24).
# Selects the best prediction trajectory via LLM + heuristic scoring (uqmem).
# Usage:
#   bash scripts/evaluate/EPF.sh

set -e

export MEMCAST_RESULT_BASE="${MEMCAST_RESULT_BASE:-./results/EPF/result_uq}"
export MEMCAST_RESULT_TAG=""
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
cd "$PROJECT_ROOT"

if [ -f .env ]; then
  set -a
  . ./.env
  set +a
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.gpt.ge/v1}"

echo "=========================================="
echo " Evaluate: EPF / NP (168->24)"
echo "=========================================="
python evaluate/EPF/evaluate_EPF_uqmem.py

echo "=========================================="
echo " Done."
echo "=========================================="
