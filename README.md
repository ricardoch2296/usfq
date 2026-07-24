# usfq — Laboratorios de IA con Cursor

Repositorio personal para laboratorios y deberes de **Inteligencia Artificial** (USFQ), con configuración de Cursor (rules y skills).

## Entorno

```powershell
conda activate usfq
```

## Estructura

```
usfq/
├── .cursor/
│   ├── rules/          # Reglas del proyecto (estilo laboratorio IA)
│   └── skills/         # Flujos invocables (/nombre-skill)
├── talleres/           # Copias aquí los archivos del taller
└── README.md
```

## Uso rápido

1. Abre esta carpeta en Cursor.
2. Copia los archivos del taller directamente en `talleres/`.
3. Invoca **`/resolver-taller`** o pega el enunciado en el chat.

## Skills

| Skill | Cuándo usarla |
|-------|----------------|
| `/resolver-taller` | Resolver un laboratorio paso a paso |
| `/explicar-codigo` | Entender código sin modificarlo |
| `/revisar-entrega` | Revisar antes de entregar |
| `/servidor-u-gpu` | Conectar al servidor U (GPU, SSH, Docker, tmux) |
| `/ejecutar-notebook-remoto` | Ejecutar un `.ipynb` en GPU y bajar resultados a local |

## GitHub

Repositorio: https://github.com/ricardoch2296/usfq

```powershell
git push
```

## Servidor U (GPU)

Para entrenamientos pesados, usa `/servidor-u-gpu`. Requiere VPN activa y extensiones Remote SSH + Docker en Cursor.

Credenciales del servidor U en `.env.prod` (copiar desde `.env.prod.example`). Ese archivo no se sube a Git.

## Convenciones

- Código simple, sin tipado ni extras innecesarios.
- Solo lo que pide el enunciado; comentarios mínimos en español.
- Mantener el formato del taller si ya trae plantilla o código base.
