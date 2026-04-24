#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ENV_NAME="repulsive-curves"
MODE="${1:-auto}"

if command -v mamba >/dev/null 2>&1; then
    CONDA_CMD="mamba"
elif command -v conda >/dev/null 2>&1; then
    CONDA_CMD="conda"
else
    echo "Neither mamba nor conda was found. Install Miniforge first."
    exit 1
fi

echo "Project root: $(pwd)"
echo "Environment: $ENV_NAME"
echo "Installer: $CONDA_CMD"
echo

if conda env list | grep -E "^[[:space:]]*$ENV_NAME[[:space:]]" >/dev/null 2>&1; then
    echo "Environment '$ENV_NAME' already exists. Updating base dependencies..."
    "$CONDA_CMD" env update -n "$ENV_NAME" -f environment-base.yml --prune
else
    echo "Creating environment '$ENV_NAME' with base dependencies..."
    "$CONDA_CMD" env create -f environment-base.yml
fi

TRY_CUDA="false"

if [ "$MODE" = "cpu" ]; then
    TRY_CUDA="false"
elif [ "$MODE" = "cuda" ]; then
    TRY_CUDA="true"
else
    if command -v nvidia-smi >/dev/null 2>&1; then
        TRY_CUDA="true"
    fi
fi

if [ "$TRY_CUDA" = "true" ]; then
    echo
    echo "CUDA requested/detected. Trying CUDA PyTorch..."
    if "$CONDA_CMD" env update -n "$ENV_NAME" -f environment-cuda.yml; then
        if conda run -n "$ENV_NAME" python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); raise SystemExit(0 if torch.cuda.is_available() else 1)"; then
            echo "CUDA PyTorch is working."
        else
            echo "CUDA verification failed. Falling back to CPU PyTorch."
            "$CONDA_CMD" env update -n "$ENV_NAME" -f environment-cpu.yml
        fi
    else
        echo "CUDA install failed. Falling back to CPU PyTorch."
        "$CONDA_CMD" env update -n "$ENV_NAME" -f environment-cpu.yml
    fi
else
    echo
    echo "Installing CPU PyTorch..."
    "$CONDA_CMD" env update -n "$ENV_NAME" -f environment-cpu.yml
fi

echo
echo "Installing this project in editable mode..."
conda run -n "$ENV_NAME" python -m pip install --no-deps -e .

echo
echo "Checking commands..."
conda run -n "$ENV_NAME" repcurve-flow --help >/dev/null
conda run -n "$ENV_NAME" repcurve-view --help >/dev/null
conda run -n "$ENV_NAME" repcurve-plot-energy --help >/dev/null

echo
echo "Setup complete."
echo
echo "Activate with:"
echo "  conda activate $ENV_NAME"
echo
echo "Commands:"
echo "  repcurve-flow --help"
echo "  repcurve-view --help"
echo "  repcurve-plot-energy --help"