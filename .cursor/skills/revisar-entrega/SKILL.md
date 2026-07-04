---
name: revisar-entrega
description: >-
  Revisa una entrega de taller antes de subirla: cumplimiento del enunciado, errores
  comunes, estilo y checklist de entrega. Invocar con /revisar-entrega.
disable-model-invocation: true
---

# Revisar entrega

## Cuándo usar

Antes de entregar un taller: `/revisar-entrega`.

## Checklist

### Cumplimiento

- [ ] Todos los puntos del enunciado están cubiertos.
- [ ] Formatos de archivo y nombres pedidos por el profesor.
- [ ] Límites (páginas, líneas, librerías permitidas) respetados.

### Calidad

- [ ] El código compila/ejecuta con las instrucciones documentadas.
- [ ] Sin código muerto ni prints de debug innecesarios.
- [ ] Nombres y estructura coherentes con el curso.

### Académico

- [ ] Referencias citadas si el taller lo exige.
- [ ] No hay plagio evidente de snippets sin atribución cuando corresponda.

## Formato de respuesta

1. **Veredicto**: listo / casi listo / faltan puntos.
2. **Bloqueantes**: lo que impide entregar.
3. **Mejoras opcionales**: priorizadas (alta / media / baja).
4. **Checklist final** para el usuario.

No reescribir todo el proyecto; señalar cambios concretos con rutas de archivo.
