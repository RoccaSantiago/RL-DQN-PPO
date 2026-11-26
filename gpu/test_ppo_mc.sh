#!/usr/bin/env bash
# Muestra al ultimo modelo PPO de MountainCar manejando el auto.
#   bash test_ppo_mc.sh                           # ultimo modelo en runs/ppo_MountainCar*
#   bash test_ppo_mc.sh runs/<carpeta>/model_final.pt
# Con pantalla abre una ventana; sin pantalla guarda un GIF.
cd "$(dirname "$0")"
MODEL="$1"
[ -z "$MODEL" ] && MODEL=$(ls -t runs/ppo_MountainCar*/model_*.pt 2>/dev/null | head -n1)
[ -z "$MODEL" ] && { echo "No hay modelos de PPO MountainCar en runs/. Entrena primero con bash run_ppo_mc.sh"; exit 1; }
echo "Modelo: $MODEL"
if [ -n "$DISPLAY" ]; then
    .venv/bin/python ppo_mountaincar.py --eval "$MODEL" --eval-episodes 10 --render
else
    .venv/bin/python ppo_mountaincar.py --eval "$MODEL" --eval-episodes 10 \
        --video "$(dirname "$MODEL")/test_$(basename "$MODEL" .pt).gif"
fi
