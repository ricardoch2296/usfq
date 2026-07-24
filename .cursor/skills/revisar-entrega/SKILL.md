---
name: revisar-entrega
description: >-
  Revisa una entrega de laboratorio antes de subirla: cumplimiento del enunciado,
  outputs de ejecución (prints, métricas, gráficas), coherencia de respuestas
  con resultados reales, estilo estudiantil y checklist. Invocar con /revisar-entrega.
disable-model-invocation: true
---

# Revisar entrega

## Cuándo usar

Antes de entregar un laboratorio: `/revisar-entrega`.

Si el usuario acaba de correr el notebook (local o con `/ejecutar-notebook-remoto`), **priorizar** la revisión de outputs antes del resto del checklist.

## Flujo

### 1. Identificar archivos

- Leer el enunciado y los entregables en `talleres/`.
- Localizar notebook(s), scripts o respuestas markdown del taller.

### 2. Revisar outputs de ejecución

**Leer el `.ipynb` completo** (no solo el código). Por cada celda con salida, anotar:

| Tipo | Qué buscar |
|------|------------|
| Prints / stdout | `test_acc`, loss, épocas, tiempos, shapes, errores |
| Gráficas | `image/png` en outputs (curvas de entrenamiento, confusion matrix, ejemplos) |
| Tablas / rich output | DataFrames, métricas por clase |
| Errores | tracebacks, warnings relevantes |

**Estado de ejecución:**

- `execution_count: null` y `outputs: []` → celda **sin correr**; marcar como bloqueante si el taller exige outputs.
- Celdas con outputs nuevos o recientes → usar esos valores como fuente de verdad para la revisión.

Si **no hay outputs** en celdas que deberían tenerlos, indicarlo y sugerir correr el notebook (`conda activate usfq` o `/ejecutar-notebook-remoto`).

### 3. Cruzar respuestas con resultados

Para **cada pregunta** del enunciado que pida interpretar, comparar o justificar:

1. Leer la respuesta markdown del estudiante.
2. Contrastar con los prints/gráficas reales del notebook.
3. Señalar:
   - **Incoherencias**: cifras distintas, conclusiones que no cuadran con la gráfica, comparaciones sin datos.
   - **Respuestas genéricas** que pueden mejorarse citando valores concretos (ej. “el modelo converge” → “test_acc ≈ 0.72 vs 0.65 del baseline”).
   - **Preguntas sin respuesta** aunque el output ya esté disponible.
   - **Resultados inventados** o placeholders (“pendiente”, “~X%”) cuando ya hay métricas en el notebook.

**Regla:** no inventar métricas. Solo sugerir texto basado en lo que aparece en los outputs leídos.

### 4. Checklist general

#### Cumplimiento

- [ ] Todas las **preguntas** del enunciado tienen respuesta.
- [ ] Entregables y formatos pedidos por el profesor.
- [ ] Límites (páginas, librerías, archivos) respetados.
- [ ] Nada extra que no pidieran.

#### Outputs y coherencia

- [ ] Celdas clave ejecutadas (entrenamiento, evaluación, gráficas pedidas).
- [ ] Métricas impresas visibles (no solo en logs externos).
- [ ] Respuestas alineadas con los números y figuras del notebook.
- [ ] Comparaciones entre experimentos usan valores de **esta** ejecución.

#### Estilo entrega

- [ ] Respuestas markdown cortas; sin ensayos ni tono de IA.
- [ ] Sin celdas, archivos ni análisis que no pidieran.
- [ ] Notebook con outputs si aplica (gráficas, métricas, test_acc).

#### Estilo laboratorio

- [ ] Código simple; sin type hints ni complejidad innecesaria.
- [ ] Coherente con plantilla o código base del taller si existía.
- [ ] Comentarios mínimos y en español.
- [ ] No parece generado con exceso de “pulido” de IA.

#### Calidad

- [ ] Ejecuta con `conda activate usfq` (o el comando que indique el taller).
- [ ] Sin prints de debug ni código muerto.

#### Académico

- [ ] Resultados reales o claramente marcados como pendientes de correr.
- [ ] Referencias citadas si el taller lo exige.

## Formato de respuesta

1. **Veredicto**: listo / casi listo / faltan puntos.
2. **Outputs detectados**: resumen breve de métricas, prints y gráficas encontradas (o aviso si faltan).
3. **Respuestas vs resultados**: por pregunta relevante, coherencia OK / incoherente / mejorable, con cifras del notebook cuando aplique.
4. **Bloqueantes**: lo que impide entregar (sin outputs, respuestas contradictorias, preguntas sin responder).
5. **Mejoras opcionales**: priorizadas (alta / media / baja); incluir **borradores concretos** de respuestas mejoradas solo cuando haya outputs que respalden el texto.
6. **Checklist final** para el usuario.

No reescribir todo el proyecto; señalar cambios concretos con rutas de archivo y, si ayuda, el valor exacto del print o la celda.
