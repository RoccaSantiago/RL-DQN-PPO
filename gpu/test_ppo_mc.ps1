# Muestra al ultimo modelo PPO de MountainCar manejando el auto.
# Uso:
#   .\test_ppo_mc.ps1                                # ultimo modelo en runs\ppo_MountainCar*, con ventana
#   .\test_ppo_mc.ps1 -Model runs\<carpeta>\model_final.pt
#   .\test_ppo_mc.ps1 -Video                         # guarda un GIF en vez de abrir ventana
param([string]$Model = "", [int]$Episodes = 10, [switch]$Video)
Set-Location $PSScriptRoot

if (-not $Model) {
    $m = Get-ChildItem runs -Directory -Filter "ppo_MountainCar*" -ErrorAction SilentlyContinue |
        ForEach-Object { Get-ChildItem $_.FullName -Filter "model_*.pt" } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $m) { Write-Host "No hay modelos de PPO MountainCar en runs\. Entrena primero con .\run_ppo_mc.ps1"; exit 1 }
    $Model = $m.FullName
}
Write-Host "Modelo: $Model"

$cmd = @("ppo_mountaincar.py", "--eval", $Model, "--eval-episodes", $Episodes)
if ($Video) {
    $gif = Join-Path (Split-Path $Model) "test_$([IO.Path]::GetFileNameWithoutExtension($Model)).gif"
    $cmd += @("--video", $gif)
} else {
    $cmd += "--render"
}
& .\.venv\Scripts\python.exe @cmd
