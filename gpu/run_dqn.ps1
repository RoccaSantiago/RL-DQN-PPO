# Entrena DQN en MinAtar. Los argumentos extra se pasan al script.
# Ejemplos:
#   .\run_dqn.ps1
#   .\run_dqn.ps1 --game breakout --double-dqn
#   .\run_dqn.ps1 --eval runs\<carpeta>\model_final.pt --render
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe dqn_minatar.py @args
