---
name: resolver-taller
description: >-
  Resuelve un laboratorio de IA paso a paso: lee el enunciado completo, responde
  solo lo pedido e implementa código simple. Invocar con /resolver-taller.
disable-model-invocation: true
---

# Resolver taller

## Cuándo usar

El usuario invoca `/resolver-taller` o pide resolver un ejercicio de `talleres/`.

## Requisitos antes de empezar

Si falta el enunciado o la ruta, **detener** y preguntar:

> ¿Qué taller es? Indica los archivos en `talleres/` o pega el enunciado.

No inventar requisitos del profesor.

## Flujo

### 1. Leer todo el enunciado

- Leer los archivos que el usuario haya copiado en `talleres/`.
- Listar: objetivo, **preguntas a responder**, entregables, restricciones y formato.
- Revisar si ya hay código o notebook base; **mantener ese estilo**.

### 2. Planificar (breve)

- Plan de 3–5 pasos solo para laboratorios largos.
- Confirmar con el usuario si hace falta instalar algo fuera de lo usual del curso.

### 3. Implementar y responder

- Trabajar **solo** en `talleres/`.
- Responder **cada pregunta** del enunciado; nada más.
- Código simple, sin type hints ni patrones avanzados salvo que el taller lo exija.
- Comentarios mínimos en español.
- Entorno: `conda activate usfq`.

### 4. Validar

- Verificar cumplimiento punto por punto.
- Comprobar que no hay archivos ni funcionalidad extra no pedida.
- Confirmar que el notebook tiene **outputs** si la entrega lo exige.
- Respuestas markdown: breves, en español, sin tono de IA ni relleno.
- Indicar cómo ejecutar o correr el notebook.

### 5. Cerrar

- Resumen breve de qué falta para entregar (ej. “falta correr celdas” / “falta responder pregunta X”).
- No declarar “listo para entregar” si no hay outputs ni respuestas pedidas.

## Evitar

- Features, análisis o archivos que el enunciado no pide.
- Código con “olor a IA”: demasiado perfecto, sobrecomentado o sobreabstracto.
- Modificar `.cursor/` o archivos fuera de `talleres/`.
