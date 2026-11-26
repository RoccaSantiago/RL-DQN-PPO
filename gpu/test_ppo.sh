#!/usr/bin/env bash
# Muestra al ultimo modelo PPO entrenado moviendo el brazo.
#   bash test_ppo.sh                              # ultimo modelo en runs/ppo_*
#   bash test_ppo.sh runs/<carpeta>/model_final.pt
# Con pantalla abre una ventana; sin pantalla (PC remota) guarda un GIF.
cd "$(dirname "$0")"
MODEL="$1"
[ -z "$MODEL" ] && MODEL=$(ls -t runs/ppo_Reacher*/model_*.pt 2>/dev/null | head -n1)
[ -z "$MODEL" ] && { echo "No hay modelos de PPO en runs/. Entrena primero con bash run_ppo.sh"; exit 1; }
echo "Modelo: $MODEL"
if [ -n "$DISPLAY" ]; then
    .venv/bin/python ppo_reacher.py --eval "$MODEL" --eval-episodes 10 --render --slow 3 --pause 1.5
else
    export MUJOCO_GL=egl   # render sin pantalla
    .venv/bin/python ppo_reacher.py --eval "$MODEL" --eval-episodes 5 \
        --video "$(dirname "$MODEL")/test_$(basename "$MODEL" .pt).gif"
fi
