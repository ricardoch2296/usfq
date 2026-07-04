# Referencia — Infraestructura IA USFQ

## Variables en `.env.prod`

| Variable | Obligatoria | Uso |
|----------|-------------|-----|
| `SSH_SERVER_NAME` | Sí (default H200) | Nombre del servidor; la **IP se resuelve** con [servidores.md](servidores.md) |
| `SSH_USER` | Sí | Primera parte del correo institucional |
| `SSH_PASSWORD` | Sí | Contraseña del portal de acceso remoto |
| `DOCKER_CONTAINER` | Sí | ej. `colab-rchaves` |
| `REMOTE_WORKDIR` | Sí | ej. `/home/rchaves` |
| `SERVER_WAKE_CMD` | No | Default `jtoken` |
| `SSH_HOST` | No | Solo override manual de IP |

**No hace falta** `SSH_HOST` ni `SSH_HOST_ALIAS` en `.env.prod` — la skill los deduce del servidor.

## Flujo

```
SSH_SERVER_NAME → IP (tabla servidores.md)
  → ssh SSH_USER@IP
    → jtoken → Attach contenedor → REMOTE_WORKDIR
```

## Sincronizar talleres

```powershell
scp -r talleres h200-usfq:/home/rchaves/
```

(Alias según servidor: `h200-usfq`, etc.)
