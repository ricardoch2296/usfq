---
name: resolver-taller
description: >-
  Resuelve un taller o práctica USFQ paso a paso: entiende el enunciado, planifica,
  implementa y valida. Invocar con /resolver-taller o mencionando la skill explícitamente.
disable-model-invocation: true
---

# Resolver taller

## Cuándo usar

El usuario invoca `/resolver-taller` o pide resolver un ejercicio de `talleres/`.

## Requisitos antes de empezar

Si falta el enunciado o la ruta del taller, **detener** y preguntar:

> ¿Qué taller es? Indica la ruta (ej. `talleres/estructuras/semana-3`) o pega el enunciado.

No inventar requisitos del profesor.

## Flujo

### 1. Entender

- Leer `ENUNCIADO.md` del taller (o el texto que pegue el usuario).
- Listar: objetivo, entradas/salidas, restricciones y criterios de evaluación.
- Confirmar lenguaje, framework y archivos donde debe ir la solución.

### 2. Planificar

- Proponer un plan de 3–7 pasos numerados.
- Señalar supuestos si el enunciado es ambiguo.
- **Esperar confirmación** si el plan cambia el alcance (ej. añadir librerías no mencionadas).

### 3. Implementar

- Trabajar solo dentro del directorio del taller activo.
- Código claro, acorde al nivel del curso.
- Explicar brevemente cada bloque relevante al terminar cada paso grande.

### 4. Validar

- Verificar cumplimiento punto por punto del enunciado.
- Indicar cómo ejecutar y probar (comandos concretos).
- Sugerir casos de prueba manual si no hay tests.

### 5. Cerrar

- Resumen de qué se hizo y qué aprendió el estudiante (3 bullets).
- Opcional: actualizar `NOTAS.md` del taller si el usuario lo pide.

## Evitar

- Saltar la fase de plan sin enunciado claro.
- Soluciones opacas o demasiado avanzadas para el curso.
- Modificar `.cursor/` o archivos globales del repo sin permiso.
