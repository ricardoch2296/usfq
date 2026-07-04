# Ejecuta un notebook en el contenedor GPU del servidor U.
# Uso: .\scripts\ejecutar-notebook-remoto.ps1 talleres\complexcnn_finetune.ipynb

param(
    [Parameter(Mandatory = $true)]
    [string]$Notebook
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not (Test-Path "$RepoRoot\.env.prod")) {
    $RepoRoot = Split-Path $PSScriptRoot -Parent
}
$EnvFile = Join-Path $RepoRoot ".env.prod"

function Get-EnvValue($name) {
    Get-Content $EnvFile | Where-Object { $_ -match "^\s*$name=" } | ForEach-Object {
        ($_ -split "=", 2)[1].Trim()
    }
}

function Resolve-ServerIp($serverName) {
    $map = @{
        "H200" = "172.28.230.10"
        "Deep Learning Server A100" = "172.21.230.10"
        "A100" = "172.21.230.10"
        "DGX Station" = "172.21.230.11"
        "DGX" = "172.21.230.11"
        "DGX2 Station" = "172.21.230.12"
        "DGX2" = "172.21.230.12"
        "Work Station Lab 01" = "172.21.230.21"
        "Work Station Lab 02" = "172.21.230.22"
        "Work Station Lab 03" = "172.21.230.23"
    }
    if ($map.ContainsKey($serverName)) { return $map[$serverName] }
    throw "Servidor desconocido: $serverName. Ver servidores.md en la skill servidor-u-gpu."
}

$serverName = Get-EnvValue "SSH_SERVER_NAME"
if (-not $serverName) { $serverName = "H200" }
$hostIp = Get-EnvValue "SSH_HOST"
if (-not $hostIp) { $hostIp = Resolve-ServerIp $serverName }
$hostAlias = ($serverName -replace '\s+', '-').ToLower() + "-usfq"
$user = Get-EnvValue "SSH_USER"
$password = Get-EnvValue "SSH_PASSWORD"
$container = Get-EnvValue "DOCKER_CONTAINER"
$workdir = Get-EnvValue "REMOTE_WORKDIR"
$wakeCmd = Get-EnvValue "SERVER_WAKE_CMD"

$plink = "C:\Program Files\PuTTY\plink.exe"
$pscp = "C:\Program Files\PuTTY\pscp.exe"
$hostKey = "SHA256:D8A6iA6lCo7QpNTRgOmzqLKF3V+yXv302SUg/HYPaaY"

$notebookPath = Resolve-Path $Notebook
$notebookName = Split-Path $notebookPath -Leaf
$remoteNotebook = "$workdir/talleres/$notebookName"

Write-Host "Subiendo $notebookName al servidor..."
& $pscp -batch -hostkey $hostKey -pw $password "$notebookPath" "${user}@${hostIp}:${remoteNotebook}"

$remoteScript = @"
set -e
$wakeCmd || true
mkdir -p $workdir/talleres
CONTAINER=`$(docker ps --format '{{.Names}}' | grep -E 'colab.*$user|$container' | head -1)
if [ -z "`$CONTAINER" ]; then
  echo "No se encontro contenedor colab para $user"
  docker ps --format '{{.Names}}'
  exit 1
fi
echo "Contenedor: `$CONTAINER"
docker exec `$CONTAINER bash -lc '
  cd $workdir/talleres
  pip install -q lightning papermill torchmetrics rich 2>/dev/null || pip install lightning papermill torchmetrics rich
  python -c "import torch; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"\")"
  tmux has-session -t nbrun 2>/dev/null && tmux kill-session -t nbrun || true
  tmux new-session -d -s nbrun "papermill $notebookName ${notebookName%.ipynb}_out.ipynb 2>&1 | tee ${notebookName%.ipynb}.log"
  echo "Notebook corriendo en tmux sesion nbrun"
  echo "Ver progreso: tmux attach -t nbrun"
  echo "Ver log: tail -f $workdir/talleres/${notebookName%.ipynb}.log"
'
"@

Write-Host "Lanzando ejecucion en GPU (tmux nbrun)..."
& $plink -batch -hostkey $hostKey -ssh "${user}@${hostIp}" -pw $password $remoteScript

Write-Host ""
Write-Host "Listo. Para ver progreso en el servidor:"
Write-Host "  ssh $hostAlias"
Write-Host "  tmux attach -t nbrun"
