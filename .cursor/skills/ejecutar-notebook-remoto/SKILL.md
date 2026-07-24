---
name: ejecutar-notebook-remoto
description: >-
  Sube un .ipynb a talleres/ en el servidor USFQ (GPU), lo ejecuta con nbconvert
  en tmux y baja el notebook con outputs, logs y checkpoints a local. Invocar con
  /ejecutar-notebook-remoto y la ruta del ipynb. Requiere VPN y .env.prod.
disable-model-invocation: true
---

# Ejecutar notebook en servidor U

## Cuándo usar

- `/ejecutar-notebook-remoto talleres/mi_notebook.ipynb`
- El usuario quiere correr un `.ipynb` en la **GPU del H200** (u otro servidor) y tener el resultado **en local**.

## Requisitos

- VPN USFQ activa.
- `.env.prod` con `SSH_SERVER_NAME`, `SSH_USER`, `SSH_PASSWORD`, `REMOTE_WORKDIR`, etc.
- PuTTY (`plink`, `pscp`) instalado.
- Contraseña SSH válida.

## Comando

Desde la raíz del repo:

```powershell
.\scripts\ejecutar-notebook-remoto.ps1 talleres\<archivo>.ipynb -Esperar -IncluirDatos
```

| Argumento | Qué hace |
|-----------|----------|
| `talleres\foo.ipynb` | Notebook a ejecutar (obligatorio) |
| `-Esperar` | Espera a que termine y baja resultados |
| `-IncluirDatos` | Sube `datacifar/` y `talleres/data/` al servidor |
| `-SoloDescargar` | No sube ni ejecuta; espera y baja si ya corrió |

## Flujo del script

1. Resuelve IP desde `SSH_SERVER_NAME` (default **H200**).
2. Sube el `.ipynb` a `$REMOTE_WORKDIR/talleres/`.
3. Opcional: sube datos CIFAR (`datacifar/`).
4. `jtoken` → contenedor `colab-<usuario>` → ejecuta en **tmux** con **papermill** (sobreescribe el mismo `.ipynb` con outputs).
5. Baja a local:
   - El mismo `.ipynb` **con outputs**
   - `logs/`, `data/`, `lightning_logs/` si existen
   - `.log` de ejecución

## Rol del agente

1. Si piden ejecutar un ipynb en GPU → invocar este flujo con la ruta exacta.
2. Para CIFAR-10, usar **`-IncluirDatos`** si existe `datacifar/cifar-10-python.tar.gz`.
3. Entrenamientos largos → siempre **`-Esperar`** o indicar cómo bajar después con `-SoloDescargar -Esperar`.
4. Si SSH falla → revisar VPN y contraseña en `.env.prod`; no inventar credenciales.
5. No modificar el notebook salvo que el taller lo pida; el script ejecuta **tal cual**.

## Sin `-Esperar`

El notebook corre en tmux (`nb-<nombre>`). Para bajar resultados cuando acabe:

```powershell
.\scripts\ejecutar-notebook-remoto.ps1 talleres\complexcnn_finetune.ipynb -SoloDescargar -Esperar
```

## Ver progreso en vivo

```powershell
ssh h200-usfq
tmux attach -t nb-complexcnn_finetune
```

## Más contexto

Conexión manual al servidor: skill [servidor-u-gpu](servidor-u-gpu/SKILL.md).
