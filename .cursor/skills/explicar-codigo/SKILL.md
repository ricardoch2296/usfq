---
name: explicar-codigo
description: >-
  Explica código de un laboratorio en talleres/: qué hace y flujo. Solo lectura salvo
  que el usuario pida cambios. Invocar con /explicar-codigo.
disable-model-invocation: true
---

# Explicar código

## Cuándo usar

Invocación explícita: `/explicar-codigo` o "explícame este código".

## Flujo

1. Identificar archivo(s) o selección del usuario en `talleres/`.
2. Explicar en este orden:
   - **Propósito** en una frase.
   - **Entradas y salidas**.
   - **Flujo** paso a paso (lista breve).
   - **Partes clave** (funciones, modelos, algoritmos del curso).
   - **Complejidad** si aplica al laboratorio.
3. Responder dudas con ejemplos pequeños.
4. Solo sugerir mejoras si las pide; no refactorizar sin permiso.

## Tono

Claro y directo, como para repasar antes de presentar el laboratorio en clase.
