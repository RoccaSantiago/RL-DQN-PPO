# Entrena PPO en Reacher-v5 (MuJoCo). Los argumentos extra se pasan al script.
# Ejemplos:
#   .\run_ppo.ps1
#   .\run_ppo.ps1 --num-envs 4 --total-timesteps 2000000
#   .\run_ppo.ps1 --eval runs\<carpeta>\model_final.pt --render
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe ppo_reacher.py @args
