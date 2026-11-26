# Muestra en una ventana al ultimo modelo PPO entrenado moviendo el brazo.
# Uso:
#   .\test_ppo.ps1                                   # ultimo modelo en runs\ppo_*, con ventana
#   .\test_ppo.ps1 -Slow 5                           # mas lento (1 = tiempo real)
#   .\test_ppo.ps1 -Episodes 20                      # mas episodios
#   .\test_ppo.ps1 -Model runs\<carpeta>\model_final.pt
#   .\test_ppo.ps1 -Video                            # guarda un GIF en vez de abrir ventana
param([string]$Model = "", [int]$Episodes = 10, [double]$Slow = 3, [double]$Pause = 1.5, [switch]$Video)
Set-Location $PSScriptRoot

if (-not $Model) {
    $m = Get-ChildItem runs -Directory -Filter "ppo_Reacher*" -ErrorAction SilentlyContinue |
        ForEach-Object { Get-ChildItem $_.FullName -Filter "model_*.pt" } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $m) { Write-Host "No hay modelos de PPO en runs\. Entrena primero con .\run_ppo.ps1"; exit 1 }
    $Model = $m.FullName
}
Write-Host "Modelo: $Model"

$cmd = @("ppo_reacher.py", "--eval", $Model, "--eval-episodes", $Episodes)
if ($Video) {
    $gif = Join-Path (Split-Path $Model) "test_$([IO.Path]::GetFileNameWithoutExtension($Model)).gif"
    $cmd += @("--video", $gif)
} else {
    $cmd += @("--render", "--slow", $Slow, "--pause", $Pause)
}
& .\.venv\Scripts\python.exe @cmd
