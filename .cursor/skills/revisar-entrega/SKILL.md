---
name: revisar-entrega
description: >-
  Revisa una entrega de laboratorio antes de subirla: cumplimiento del enunciado,
  estilo estudiantil y checklist. Invocar con /revisar-entrega.
disable-model-invocation: true
---

# Revisar entrega

## Cuándo usar

Antes de entregar un laboratorio: `/revisar-entrega`.

## Checklist

### Cumplimiento

- [ ] Todas las **preguntas** del enunciado tienen respuesta.
- [ ] Entregables y formatos pedidos por el profesor.
- [ ] Límites (páginas, librerías, archivos) respetados.
- [ ] Nada extra que no pidieran.

### Estilo laboratorio

- [ ] Código simple; sin type hints ni complejidad innecesaria.
- [ ] Coherente con plantilla o código base del taller si existía.
- [ ] Comentarios mínimos y en español.
- [ ] No parece generado con exceso de “pulido” de IA.

### Calidad

- [ ] Ejecuta con `conda activate usfq` (o el comando que indique el taller).
- [ ] Sin prints de debug ni código muerto.

### Académico

- [ ] Resultados reales o claramente marcados como pendientes de correr.
- [ ] Referencias citadas si el taller lo exige.

## Formato de respuesta

1. **Veredicto**: listo / casi listo / faltan puntos.
2. **Bloqueantes**: lo que impide entregar.
3. **Mejoras opcionales**: priorizadas (alta / media / baja).
4. **Checklist final** para el usuario.

No reescribir todo el proyecto; señalar cambios concretos con rutas de archivo.
