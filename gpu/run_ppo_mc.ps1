# Entrena PPO en MountainCar-v0 (implementacion minima del TP). Los argumentos extra se pasan al script.
# Ejemplos:
#   .\run_ppo_mc.ps1
#   .\run_ppo_mc.ps1 --no-render-train --seed 2
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe ppo_mountaincar.py @args
