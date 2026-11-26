# Muestra jugando al ultimo modelo DQN entrenado y guarda un GIF del primer episodio.
# Uso:
#   .\test_dqn.ps1                                   # ultimo modelo en runs\dqn_*
#   .\test_dqn.ps1 -Model runs\<carpeta>\model_final.pt
#   .\test_dqn.ps1 -NoWindow                         # solo GIF, sin ventana
param([string]$Model = "", [int]$Episodes = 5, [switch]$NoWindow)
Set-Location $PSScriptRoot

if (-not $Model) {
    $m = Get-ChildItem runs -Directory -Filter "dqn_*" -ErrorAction SilentlyContinue |
        ForEach-Object { Get-ChildItem $_.FullName -Filter "model_*.pt" } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $m) { Write-Host "No hay modelos de DQN en runs\. Entrena primero con .\run_dqn.ps1"; exit 1 }
    $Model = $m.FullName
}
$video = Join-Path (Split-Path $Model) "test_$([IO.Path]::GetFileNameWithoutExtension($Model)).gif"
Write-Host "Modelo: $Model"

$cmd = @("dqn_minatar.py", "--eval", $Model, "--eval-episodes", $Episodes, "--video", $video)
if (-not $NoWindow) { $cmd += "--render" }
& .\.venv\Scripts\python.exe @cmd
