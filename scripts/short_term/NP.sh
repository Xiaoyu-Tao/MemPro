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
echo " Short-term Forecasting: NP (168->24)"
echo "=========================================="
python entry/EPF/EPF_168_24_image.py

echo "=========================================="
echo " Done."
echo "=========================================="
