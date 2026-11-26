#!/usr/bin/env bash
# Entrena PPO en Reacher-v5 (MuJoCo). Los argumentos extra se pasan al script.
#   bash run_ppo.sh --num-envs 4
# Sin pantalla (PC remota) no se puede mostrar el brazo: se entrena sin ventana.
cd "$(dirname "$0")"
NORENDER=""
[ -z "$DISPLAY" ] && NORENDER="--no-render-train"
.venv/bin/python ppo_reacher.py $NORENDER "$@"
