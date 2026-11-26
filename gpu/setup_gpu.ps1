# Crea el entorno virtual e instala todo (Windows / PowerShell).
# Uso:  .\setup_gpu.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Indice de PyTorch con CUDA. Si tu driver/CUDA es otro, sacá el comando correcto de
# https://pytorch.org/get-started/locally/ y cambiá esta URL (ej. cu126, cu128, cu130).
$TORCH_INDEX = "https://download.pytorch.org/whl/cu128"

if (-not (Test-Path ".venv")) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"

& $py -m pip install --upgrade pip
& $py -m pip install torch --index-url $TORCH_INDEX
& $py -m pip install -r requirements.txt

& $py -c "import torch; print('torch', torch.__version__, '| CUDA disponible:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sin GPU')"
& $py -c "import gymnasium as gym, minatar; gym.make('Reacher-v5'); print('MuJoCo y MinAtar OK')"
