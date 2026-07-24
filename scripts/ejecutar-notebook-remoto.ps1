# Ejecuta un .ipynb en el servidor U (GPU) y baja resultados a local.
# Uso:
#   .\scripts\ejecutar-notebook-remoto.ps1 talleres\complexcnn_finetune.ipynb
#   .\scripts\ejecutar-notebook-remoto.ps1 talleres\simplecnn.ipynb -Esperar
#   .\scripts\ejecutar-notebook-remoto.ps1 talleres\complexcnn_finetune.ipynb -Esperar -IncluirDatos

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Notebook,

    [switch]$Esperar,
    [switch]$IncluirDatos,
    [switch]$SoloDescargar
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
$EnvFile = Join-Path $RepoRoot ".env.prod"

if (-not (Test-Path $EnvFile)) {
    throw "No existe .env.prod en la raiz del repo."
}

function Get-EnvValue($name) {
    $line = Get-Content $EnvFile | Where-Object { $_ -match "^\s*$name=" } | Select-Object -First 1
    if (-not $line) { return $null }
    ($line -split "=", 2)[1].Trim()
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
    throw "Servidor desconocido: $serverName"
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
if (-not $wakeCmd) { $wakeCmd = "jtoken" }

if (-not $password) { throw "Falta SSH_PASSWORD en .env.prod" }

$plink = "C:\Program Files\PuTTY\plink.exe"
$pscp = "C:\Program Files\PuTTY\pscp.exe"
$hostKey = "SHA256:D8A6iA6lCo7QpNTRgOmzqLKF3V+yXv302SUg/HYPaaY"

$notebookPath = Resolve-Path $Notebook
$notebookName = Split-Path $notebookPath -Leaf
$baseName = [System.IO.Path]::GetFileNameWithoutExtension($notebookName)

# Ruta relativa dentro de talleres/ (si aplica)
$rel = $notebookPath.Path
$talleresRoot = Join-Path $RepoRoot "talleres"
if ($rel.StartsWith($talleresRoot)) {
    $relUnderTalleres = $rel.Substring($talleresRoot.Length).TrimStart('\', '/')
} else {
    $relUnderTalleres = $notebookName
}

$remoteTalleres = "$workdir/talleres"
$remoteNotebook = "$remoteTalleres/$relUnderTalleres".Replace('\', '/')
$remoteDir = (Split-Path $remoteNotebook -Parent).Replace('\', '/')
$remoteLog = "$remoteDir/${baseName}.log"
$remoteDone = "$remoteDir/${baseName}.DONE"
$tmuxSession = "nb-$baseName"

function Invoke-Remote($cmd) {
    & $plink -batch -hostkey $hostKey -ssh "${user}@${hostIp}" -pw $password $cmd
    if ($LASTEXITCODE -ne 0) { throw "Error remoto: $cmd" }
}

function Sync-FromRemote {
    param([string]$RemotePath, [string]$LocalPath)
    $localParent = Split-Path $LocalPath -Parent
    if (-not (Test-Path $localParent)) {
        New-Item -ItemType Directory -Path $localParent -Force | Out-Null
    }
    & $pscp -batch -hostkey $hostKey -pw $password -r "${user}@${hostIp}:${RemotePath}" "$LocalPath" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  (no encontrado en remoto: $RemotePath)"
    } else {
        Write-Host "  Descargado: $LocalPath"
    }
}

Write-Host "Servidor: $serverName ($hostIp)"
Write-Host "Notebook local:  $notebookPath"
Write-Host "Notebook remoto: $remoteNotebook"

if (-not $SoloDescargar) {
    Write-Host "`n[1/4] Subiendo notebook..."
    Invoke-Remote "mkdir -p `"$remoteDir`""
    & $pscp -batch -hostkey $hostKey -pw $password "$notebookPath" "${user}@${hostIp}:${remoteNotebook}"
    if ($LASTEXITCODE -ne 0) { throw "Fallo al subir notebook" }

    if ($IncluirDatos) {
        Write-Host "`n[2/4] Subiendo datos (datacifar/ y talleres/data/)..."
        Invoke-Remote "mkdir -p `"$remoteTalleres/datacifar`" `"$remoteTalleres/data`""
        $datacifar = Join-Path $RepoRoot "datacifar"
        $tarFile = Join-Path $datacifar "cifar-10-python.tar.gz"
        if (Test-Path $tarFile) {
            & $pscp -batch -hostkey $hostKey -pw $password "$tarFile" "${user}@${hostIp}:${remoteTalleres}/datacifar/"
        } elseif (Test-Path $datacifar) {
            & $pscp -batch -hostkey $hostKey -pw $password -r "$datacifar" "${user}@${hostIp}:${remoteTalleres}/datacifar"
        }
        $localData = Join-Path $talleresRoot "data"
        if (Test-Path $localData) {
            & $pscp -batch -hostkey $hostKey -pw $password -r "$localData" "${user}@${hostIp}:${remoteTalleres}/data"
        }
    } else {
        Write-Host "`n[2/4] Datos: omitido (usa -IncluirDatos para subir datacifar/ o talleres/data/)"
    }

    Write-Host "`n[3/4] Lanzando ejecucion en GPU (tmux: $tmuxSession)..."
    $containerPattern = if ($container) { $container.Replace('-', '_') } else { "colab_$user" }
    $remoteRun = @"
set -e
$wakeCmd 2>/dev/null || true
CONTAINER=`$(docker ps --format '{{.Names}}' | grep -iE 'colab_${user}|colab.*${user}' | head -1)
RUNNER='cd `"$remoteDir`" && pip3 install --user --break-system-packages -q torch torchvision lightning papermill torchmetrics rich 2>/dev/null || pip3 install --user -q torch torchvision lightning papermill torchmetrics rich
python3 -c "import torch; print(\"CUDA:\", torch.cuda.is_available())"
if [ -d `"$remoteTalleres/datacifar`" ] && [ ! -d ./data/cifar-10-batches-py ]; then mkdir -p ./data && cp `"$remoteTalleres/datacifar/cifar-10-python.tar.gz`" ./data/ 2>/dev/null || true; fi
tmux kill-session -t $tmuxSession 2>/dev/null || true
rm -f `"$remoteDone`"
tmux new-session -d -s $tmuxSession "python3 -m papermill `"$notebookName`" `"$notebookName`" 2>&1 | tee `"$remoteLog`"; echo done > `"$remoteDone`""'
if [ -n "`$CONTAINER" ]; then
  echo Contenedor: `$CONTAINER
  docker exec `$CONTAINER bash -lc "`$RUNNER"
else
  echo "Sin contenedor colab_$user; ejecutando en host H200"
  bash -lc "`$RUNNER"
fi
echo OK sesion $tmuxSession
"@
    Invoke-Remote $remoteRun
} else {
    Write-Host "`nModo solo descarga (sin subir ni ejecutar)."
}

if ($Esperar -or $SoloDescargar) {
    Write-Host "`nEsperando fin de ejecucion..."
    $maxWait = 7200
    $elapsed = 0
    while ($elapsed -lt $maxWait) {
        $check = & $plink -batch -hostkey $hostKey -ssh "${user}@${hostIp}" -pw $password "test -f $remoteDone && echo READY || echo WAIT"
        if ($check -match "READY") { break }
        Start-Sleep -Seconds 30
        $elapsed += 30
        Write-Host "  ... $($elapsed)s"
    }
    if ($elapsed -ge $maxWait) {
        Write-Host "Timeout. Revisa: ssh $hostAlias -> tmux attach -t $tmuxSession"
        exit 1
    }
}

Write-Host "`n[4/4] Bajando resultados a local..."
Sync-FromRemote $remoteNotebook $notebookPath.Path

$localNotebookDir = Split-Path $notebookPath.Path -Parent
Sync-FromRemote "$remoteDir/logs" (Join-Path $localNotebookDir "logs")
Sync-FromRemote "$remoteDir/data" (Join-Path $localNotebookDir "data")
Sync-FromRemote "$remoteDir/lightning_logs" (Join-Path $localNotebookDir "lightning_logs")
Sync-FromRemote "$remoteTalleres/logs" (Join-Path $talleresRoot "logs")
Sync-FromRemote "$remoteLog" (Join-Path $localNotebookDir "${baseName}.log")

Write-Host "`nListo."
if (-not $Esperar -and -not $SoloDescargar) {
    Write-Host "Ejecutando en segundo plano. Cuando termine:"
    Write-Host "  .\scripts\ejecutar-notebook-remoto.ps1 `"$Notebook`" -SoloDescargar -Esperar"
    Write-Host "O: ssh $hostAlias -> tmux attach -t $tmuxSession"
}
