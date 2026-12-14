#!/usr/bin/env bash
# Creates the ML Python environment in ./.venv of the current directory
# Usage: ./create_env.sh            (recreate with: RECREATE=1 ./create_env.sh)
set -euo pipefail

WORKDIR="$(pwd)"
VENV="$WORKDIR/.venv"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"  # override for CUDA builds

if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

if [[ -d "$VENV" && "${RECREATE:-0}" == "1" ]]; then
    rm -rf "$VENV"
fi

if [[ ! -d "$VENV" ]]; then
    uv venv --python "$PYTHON_VERSION" "$VENV"
fi

export VIRTUAL_ENV="$VENV"

uv pip install --index-url "$TORCH_INDEX" torch torchvision

uv pip install \
    numpy \
    scikit-learn \
    opencv-python-headless \
    matplotlib \
    pillow \
    ipykernel

"$VENV/bin/python" -m ipykernel install --user --name myml --display-name "Python (myml)"

"$VENV/bin/python" - <<'EOF'
import cv2, sklearn, numpy, torch, torchvision, matplotlib, PIL
print("opencv      ", cv2.__version__)
print("scikit-learn", sklearn.__version__)
print("numpy       ", numpy.__version__)
print("torch       ", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         ", torch.cuda.get_device_name(0))
print("torchvision ", torchvision.__version__)
print("matplotlib  ", matplotlib.__version__)
print("Pillow      ", PIL.__version__)
EOF

echo
echo "Done. Activate with:  source $VENV/bin/activate"
echo "Notebook kernel:      Python (myml)"
