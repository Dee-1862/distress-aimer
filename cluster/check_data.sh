#!/usr/bin/env bash
# Report which licensed data files are present and their sizes.
# The mock round only needs ConfAIde and the synthetic calibration; rung3/rung4 need
# ESConv and EmoBank.
set -euo pipefail
source "$(dirname "$0")/common.sh"

echo "repo: $PREY_ROOT"
echo

check() {
  local rel="$1"
  local note="$2"
  if [ -f "$PREY_ROOT/$rel" ]; then
    printf 'PRESENT  %10s bytes  %s\n' "$(stat -c%s "$PREY_ROOT/$rel")" "$rel"
  else
    printf 'MISSING  %10s        %s  (%s)\n' "-" "$rel" "$note"
  fi
}

check "prey_sim/data/raw/confaide/tier_1.txt" "tracked, MIT"
check "prey_sim/data/raw/esconv/ESConv.json" "CC BY-NC 4.0, not committed"
check "prey_sim/data/raw/emobank/emobank.csv" "CC BY-SA 4.0, not committed"
check "prey_sim/data/raw/empathic_conversations_turns.csv" "request-only, cannot be fetched"

echo
echo "The mock run does not need ESConv or EmoBank. Do not commit them."
