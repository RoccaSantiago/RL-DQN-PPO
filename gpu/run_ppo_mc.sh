#!/usr/bin/env bash
# Entrena PPO en MountainCar-v0 (implementacion minima del TP). Los argumentos extra se pasan al script.
# Sin pantalla (PC remota) se entrena sin ventana.
cd "$(dirname "$0")"
NORENDER=""
[ -z "$DISPLAY" ] && NORENDER="--no-render-train"
.venv/bin/python ppo_mountaincar.py $NORENDER "$@"
