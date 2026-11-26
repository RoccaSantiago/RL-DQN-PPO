#!/usr/bin/env bash
# Crea el entorno virtual e instala todo (Linux).
# Uso:  bash setup_gpu.sh
set -e
cd "$(dirname "$0")"

# Indice de PyTorch con CUDA. Si tu driver/CUDA es otro, saca el comando correcto de
# https://pytorch.org/get-started/locally/ y cambia esta URL (ej. cu126, cu128, cu130).
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python

$PY -m pip install --upgrade pip
$PY -m pip install torch --index-url "$TORCH_INDEX"
$PY -m pip install -r requirements.txt

$PY -c "import torch; print('torch', torch.__version__, '| CUDA disponible:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sin GPU')"
$PY -c "import gymnasium as gym, minatar; gym.make('Reacher-v5'); print('MuJoCo y MinAtar OK')"
