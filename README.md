# usfq — Talleres universitarios con Cursor

Repositorio personal para resolver talleres y prácticas de la USFQ con configuración de **Cursor** (rules, skills y convenciones).

## Estructura

```
usfq/
├── .cursor/
│   ├── rules/          # Reglas que Cursor aplica en cada sesión
│   └── skills/         # Flujos invocables (/nombre-skill)
├── talleres/           # Un subdirectorio por materia o taller
│   └── _plantilla/     # Copia esto al empezar un taller nuevo
└── README.md
```

## Uso rápido

1. Clona o abre esta carpeta en Cursor.
2. Crea un taller: copia `talleres/_plantilla` → `talleres/nombre-materia`.
3. Pega el enunciado en `talleres/.../ENUNCIADO.md`.
4. Invoca la skill **`/resolver-taller`** con el contexto del taller.

## Skills disponibles

| Skill | Cuándo usarla |
|-------|----------------|
| `/resolver-taller` | Resolver un ejercicio paso a paso con explicación |
| `/explicar-codigo` | Entender código existente sin modificarlo |
| `/revisar-entrega` | Revisar antes de entregar (calidad, requisitos, estilo) |

## Sincronizar con GitHub

```powershell
git remote add origin https://github.com/ricardo2296/usfq.git
git push -u origin main
```

## Notas

- Las reglas en `.cursor/rules/` priorizan aprendizaje: explicaciones claras y código que puedas defender en clase.
- No subas credenciales, datos personales ni material con copyright de la universidad sin permiso.
