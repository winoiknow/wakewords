#!/usr/bin/env bash
# Run the full livekit-wakeword training pipeline for a given config.
# Usage: bash train.sh <config>
#   <config>  Path to a YAML config (relative to this script's directory).
#             Generate one with setup.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ─── Args ────────────────────────────────────────────────────────────────────
if [[ $# -lt 1 ]]; then
    echo "Usage: bash train.sh <config>"
    echo ""
    echo "Available configs:"
    ls configs/*.yaml 2>/dev/null | sed 's/^/  /' || echo "  (none — run setup.sh first)"
    exit 1
fi

CONFIG="$1"

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: Config not found: $CONFIG"
    exit 1
fi

# ─── Activate venv ───────────────────────────────────────────────────────────
VENV="$SCRIPT_DIR/.venv/bin/activate"
if [[ ! -f "$VENV" ]]; then
    echo "ERROR: Virtual environment not found. Run setup.sh first."
    exit 1
fi
source "$VENV"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

# ─── GPU check ───────────────────────────────────────────────────────────────
python3 -c "
import torch, sys
if not torch.cuda.is_available():
    print('ERROR: CUDA not available — check driver/PyTorch installation')
    sys.exit(1)
print(f'GPU: {torch.cuda.get_device_name(0)}  ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)')
"

echo ""
echo "Config : $CONFIG"
echo ""

# ─── Pipeline ────────────────────────────────────────────────────────────────
echo "============================================================"
echo " Stage 1/5 — Generate TTS samples + adversarial negatives"
echo "============================================================"
livekit-wakeword generate "$CONFIG"

echo ""
echo "============================================================"
echo " Stage 2/5 — Augment audio and extract features"
echo "============================================================"
livekit-wakeword augment "$CONFIG"

echo ""
echo "============================================================"
echo " Stage 3/5 — Train conv_attention classifier"
echo "============================================================"
livekit-wakeword train "$CONFIG"

echo ""
echo "============================================================"
echo " Stage 4/5 — Export to ONNX"
echo "============================================================"
livekit-wakeword export "$CONFIG"

echo ""
echo "============================================================"
echo " Stage 5/5 — Evaluate (DET curve + metrics)"
echo "============================================================"
livekit-wakeword eval "$CONFIG"

# ─── Completion summary ───────────────────────────────────────────────────────
MODEL_NAME=$(python3 -c "
import yaml
with open('$CONFIG') as f:
    c = yaml.safe_load(f)
print(c.get('model_name', 'unknown'))
")
OUTPUT_DIR=$(python3 -c "
import yaml
with open('$CONFIG') as f:
    c = yaml.safe_load(f)
print(c.get('output_dir', './output'))
")

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║  Training complete                               ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
echo "  Model  : $OUTPUT_DIR/$MODEL_NAME/$MODEL_NAME.onnx"
echo "  Metrics: $OUTPUT_DIR/$MODEL_NAME/eval/"
echo ""
