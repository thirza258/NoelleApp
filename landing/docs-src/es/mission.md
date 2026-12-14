---
title: Modo Mission
nav: Modo Mission
description: Describe lo que quieres construir y deja que Noelle proponga un stack de IA local que encaje en tu hardware y lo configure paso a paso.
section: Using Noelle
order: 10
slug: mission
---

El modo Mission convierte un objetivo escrito con tus propias palabras en una configuración local que funciona. Abre **Mission**, describe lo que
quieres construir y haz clic en **Planificar misión**.

## Qué escribir

Describe la tarea, los idiomas y lo que sepas del hardware. Por ejemplo:

- *A local Indonesian legal assistant for my PDF contracts* (un asistente legal local en indonesio para mis contratos en PDF)
- *A fast coding assistant for Python* (un asistente de programación rápido para Python)
- *Transcribe my meeting recordings* (transcribir las grabaciones de mis reuniones)
- *I need Indonesian document QA. I have 16 GB RAM and an RTX 3060.* (necesito preguntas y respuestas sobre documentos en indonesio; tengo 16 GB de RAM y una RTX 3060)

Noelle reconoce:

| En tu objetivo | Ejemplos |
|---|---|
| **Tarea** | chat, programación, preguntas sobre documentos (RAG), traducción, comprensión de imágenes, voz a texto, texto a voz, generación de imágenes, búsqueda semántica |
| **Idiomas** | indonesio, inglés, chino, japonés, javanés, sundanés, malayo y más, o «multilingual» (multilingüe) |
| **Prioridades** | «fast» (rápido), «best quality» (máxima calidad), «low memory» (poca memoria), «long documents» (documentos largos) |
| **Requisitos de licencia** | «commercial» (comercial), «for my company» (para mi empresa): las licencias restrictivas quedan más abajo en la clasificación |
| **Hardware** | «RTX 3060», «8 GB VRAM», «M2 con 24 GB»; si no indicas nada, Noelle usa este ordenador |

## El plan

Noelle busca en el Hugging Face Hub, puntúa cada candidato para el hardware de destino y propone un stack:

- un **modelo de lenguaje** con el build que conviene usar (por ejemplo, 4-bit NF4 en una tarjeta NVIDIA o 4-bit MLX en un Mac),
- un **modelo de embeddings** y un **almacén vectorial** local cuando trabajas con documentos,
- el modelo adecuado para tareas de voz, imagen o visión,
- la **memoria estimada** de todo el stack y **alternativas** por las que puedes cambiar.

Cada elección indica sus motivos: el tamaño y la puntuación en tu hardware, la compatibilidad con el idioma, si está entrenado para código
y si ya está descargado.

## Ejecutar el plan

El plan es una lista de pasos que puedes ejecutar uno a uno o todos a la vez:

1. **Descargar** los modelos.
2. **Crear** una versión de 4-bit cuando el build recomendado tenga que crearse localmente.
3. **Indexar** tus documentos en una base de conocimiento (solo en tareas con documentos).
4. **Probar** el modelo de lenguaje con un dataset integrado adecuado; el resultado se guarda en el
   [Laboratorio de Evaluación](docs:evaluation).
5. **Servir** el modelo en la [API local](docs:api) con un alias como `noelle-chat` o `noelle-code`.

Cada paso que descarga algo, convierte un modelo o inicia el servidor **te pregunta antes**. Si rechazas un
paso, el plan se detiene ahí. Haz clic en **Exportar plan** para guardar el plan en Markdown.

> El modo Mission es un planificador transparente basado en reglas: ninguna IA oculta decide por ti. Cada recomendación sale de
> las mismas puntuaciones de compatibilidad que ves en Discover.
