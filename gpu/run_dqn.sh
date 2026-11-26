#!/usr/bin/env bash
# Entrena DQN en MinAtar. Los argumentos extra se pasan al script.
#   bash run_dqn.sh --game breakout --double-dqn
# Sin pantalla (PC remota) no se puede mostrar el juego: se entrena sin ventana.
cd "$(dirname "$0")"
NORENDER=""
[ -z "$DISPLAY" ] && NORENDER="--no-render-train"
.venv/bin/python dqn_minatar.py $NORENDER "$@"
