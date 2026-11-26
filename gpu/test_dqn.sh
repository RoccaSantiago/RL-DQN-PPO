#!/usr/bin/env bash
# Muestra jugando al ultimo modelo DQN entrenado y guarda un GIF del primer episodio.
#   bash test_dqn.sh                              # ultimo modelo en runs/dqn_*
#   bash test_dqn.sh runs/<carpeta>/model_final.pt
# Sin pantalla (PC remota) no abre ventana: solo guarda el GIF.
cd "$(dirname "$0")"
MODEL="$1"
[ -z "$MODEL" ] && MODEL=$(ls -t runs/dqn_*/model_*.pt 2>/dev/null | head -n1)
[ -z "$MODEL" ] && { echo "No hay modelos de DQN en runs/. Entrena primero con bash run_dqn.sh"; exit 1; }
VIDEO="$(dirname "$MODEL")/test_$(basename "$MODEL" .pt).gif"
echo "Modelo: $MODEL"
RENDER=""
[ -n "$DISPLAY" ] && RENDER="--render"
.venv/bin/python dqn_minatar.py --eval "$MODEL" --eval-episodes 5 --video "$VIDEO" $RENDER
