#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BTO_ENABLED="${BTO_ENABLED:-1}"

case "${BTO_ENABLED,,}" in
  1|true|yes|on) BTO_FLAG="--bto" ;;
  0|false|no|off) BTO_FLAG="--no-bto" ;;
  *) echo "BTO_ENABLED must be 1/0, true/false, yes/no, or on/off" >&2; exit 2 ;;
esac

python "${ROOT_DIR}/examples/qwen2vl_bto_infer.py" \
  --model "${ROOT_DIR}/checkpoint-735-merged1" \
  --target-tokens 75 \
  --qk-layer -2 \
  --attn-implementation flash_attention_2 \
  "${BTO_FLAG}" \
  "$@"
