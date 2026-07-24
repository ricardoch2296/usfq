---
name: servidor-u-gpu
description: >-
  Conecta Cursor al servidor de IA de la USFQ (VPN, SSH, contenedor Docker colab,
  tmux). IP según SSH_SERVER_NAME (default H200). Usar con GPU, servidor U, jtoken.
disable-model-invocation: true
---

# Servidor U — GPU e infraestructura IA

## Cuándo usar

- El usuario invoca `/servidor-u-gpu` o pide correr código en el servidor de la U.
- Tareas de ML/IA que necesitan GPU grande (entrenamientos, notebooks pesados).
- Problemas de conexión SSH, contenedor apagado, o sesiones tmux.

## Antes de conectar (checklist)

- [ ] VPN de la infraestructura USFQ **activa**.
- [ ] Extensiones en Cursor (oficiales de **Microsoft**):
  - Remote Explorer, Remote - SSH, Dev Containers, Docker, Python
- [ ] `.env.prod` con usuario, contraseña y **`SSH_SERVER_NAME`** (no hace falta poner la IP).

## Cómo resolver host e IP

1. Leer `SSH_SERVER_NAME` de `.env.prod` (default **H200** si falta o el usuario no dice nada).
2. Buscar la IP en la tabla de [servidores.md](servidores.md).
3. Alias SSH: `{nombre-minúsculas}-usfq` → ej. H200 → `h200-usfq`, A100 → `deep learning server a100` → usar nombre corto si el usuario dice "A100" mapear a **Deep Learning Server A100**.

| SSH_SERVER_NAME (ejemplos) | IP |
|----------------------------|-----|
| H200 | 172.28.230.10 |
| Deep Learning Server A100 / A100 | 172.21.230.10 |
| DGX Station / DGX | 172.21.230.11 |
| DGX2 Station / DGX2 | 172.21.230.12 |
| Work Station Lab 01 | 172.21.230.21 |
| Work Station Lab 02 | 172.21.230.22 |
| Work Station Lab 03 | 172.21.230.23 |

Solo usar `SSH_HOST` en `.env.prod` si hace falta **forzar** una IP fuera de la tabla.

## Conexión SSH desde Cursor

1. Panel **Remote Explorer** → **SSH**.
2. Nueva conexión:
   ```
   ssh ${SSH_USER}@${IP_resuelta}
   ```
3. Guardar en `~/.ssh/config` con `Host` = alias (ej. `h200-usfq`).
4. Conectar → **Linux** → contraseña `SSH_PASSWORD`.

Ver [ssh-config.ejemplo](ssh-config.ejemplo) y tabla completa en [servidores.md](servidores.md).

## Contenedor Docker (colab)

Tras conectar por SSH:

1. Instalar **Docker** en el host remoto.
2. **Containers** → label **container name**.
3. Contenedor `DOCKER_CONTAINER` (ej. `colab-rchaves`).
4. Si apagado: `SERVER_WAKE_CMD` (ej. `jtoken`) → refrescar.
5. Clic derecho → **Attach** al contenedor.
6. **Open Folder** → `REMOTE_WORKDIR` (ej. `/home/rchaves`).

## Ejecutar talleres con GPU

1. Revisar en local (`talleres/`).
2. Ejecutar remoto con skill **`/ejecutar-notebook-remoto`** o script `scripts/ejecutar-notebook-remoto.ps1`.
3. Entrenamientos largos → usar `-Esperar` o tmux manual.

```bash
nvidia-smi
python script.py
```

## tmux

```bash
tmux new -s entrenamiento    # crear
# Ctrl+B, luego D            # desacoplar
tmux attach -t entrenamiento # volver
```

## Rol del agente

1. **No pedir IP** si ya está la tabla: usar `SSH_SERVER_NAME` → IP.
2. Default **H200** si el usuario no nombra otro servidor.
3. Leer `.env.prod` para usuario, contraseña, contenedor y carpeta.
4. Proponer tmux antes de entrenamientos largos.
5. Nunca commitear `.env.prod` ni pegar contraseñas en el chat.

## Problemas frecuentes

| Síntoma | Qué hacer |
|---------|-----------|
| No conecta SSH | VPN; revisar `SSH_SERVER_NAME` y tabla |
| Contenedor apagado | `jtoken` en terminal del host |
| Entrenamiento se cortó | Usar tmux |

## Más detalle

- [servidores.md](servidores.md) — mapa nombre → IP
- [reference.md](reference.md) — flujo y variables `.env.prod`
