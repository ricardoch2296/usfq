# Mapa servidor → IP (acceso remoto IA USFQ)

| SSH_SERVER_NAME | IP |
|-----------------|-----|
| Work Station Lab 01 | 172.21.230.21 |
| Work Station Lab 02 | 172.21.230.22 |
| Work Station Lab 03 | 172.21.230.23 |
| DGX Station | 172.21.230.11 |
| DGX2 Station | 172.21.230.12 |
| Deep Learning Server A100 | 172.21.230.10 |
| **H200** (default) | **172.28.230.10** |

Alias SSH sugerido: `{nombre-minúsculas}-usfq` (ej. `h200-usfq`, `a100-usfq`).

Si `.env.prod` define `SSH_HOST`, usar esa IP en lugar de la tabla.
