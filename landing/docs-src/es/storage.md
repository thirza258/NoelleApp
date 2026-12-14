---
title: Almacenamiento
nav: Almacenamiento
description: Descubre en qué se va el espacio en disco, limpia modelos sin usar y descargas parciales, y mueve la caché de modelos.
section: Using Noelle
order: 14
slug: storage
---

Los modelos ocupan mucho. La página **Almacenamiento** muestra en qué se va el espacio y te ayuda a recuperarlo.

## El Asesor de almacenamiento

En la parte superior de la página, el asesor resume la caché de Hugging Face:

- **Modelos activos**: usados en los últimos 90 días.
- **Sin usar en 90+ días**: candidatos a eliminar, de mayor a menor, cada uno con un botón **Eliminar**.
- **Descargas parciales** y **revisiones antiguas**: se pueden limpiar sin riesgo.
- **Builds locales**: copias de 4-bit creadas en la pestaña Optimizar.

**Limpieza potencial** es el espacio que liberarías si eliminaras todo lo anterior.

## Herramientas de limpieza

- **Limpiar descargas parciales** elimina los archivos de descargas sin terminar.
- **Limpiar revisiones antiguas** elimina las versiones de modelos a las que ya no apunta ninguna rama ni etiqueta.
- Haz clic derecho en un repositorio para eliminarlo o para eliminar una de sus revisiones.
- **Mover caché…** traslada toda la caché a otra unidad.
- **Añadir modelos en caché** registra modelos completos que ya están en la caché de Hugging Face (por ejemplo,
  descargados con otras herramientas).

## Dónde guarda Noelle las cosas

| Ubicación | Contenido |
|---|---|
| `~/.noelle/` (o `NOELLE_HOME`) | Ajustes, el registro de modelos y los experimentos, builds locales (`models/`), entornos de runtime, bases de conocimiento (`vector_store/`), exportaciones y registros |
| `~/.cache/huggingface/hub` (o `HF_HOME`) | Modelos descargados, compartidos con otras herramientas de Hugging Face |
| Llavero del sistema | Tu token de Hugging Face |

## Entornos de runtime

Los usuarios avanzados pueden ejecutar el runtime de modelos en un entorno de Python separado (**Ajustes › Entornos**), por
ejemplo para probar una versión más reciente de PyTorch. `noelle env export NAME -o noelle-env.yaml` escribe un archivo de bloqueo con todos los paquetes
en versiones fijas, y `noelle env import noelle-env.yaml` reconstruye el mismo entorno en otra máquina.
