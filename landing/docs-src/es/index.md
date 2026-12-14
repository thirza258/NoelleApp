---
title: Documentación de Noelle
nav: Resumen
description: Aprende a instalar Noelle, a encontrar y ejecutar modelos de IA abiertos en local, a evaluarlos con tus propias tareas y a usarlos desde tus aplicaciones.
section: Get started
order: 1
slug: ""
---

Noelle es una aplicación de escritorio gratuita para macOS, Windows y Linux que ejecuta modelos de IA abiertos del Hugging Face Hub
**en tu propio ordenador**. Te ayuda a elegir modelos que encajan en tu hardware, a ejecutarlos, a medir qué tal resuelven
tus tareas y a usarlos desde otras aplicaciones, sin enviar tus datos a ninguna parte.

<div class="doc-cards">
  <a href="docs:install"><b>Instalar Noelle</b><span>Instaladores para macOS, Windows y Linux, y el asistente de configuración.</span></a>
  <a href="docs:quickstart"><b>Inicio rápido</b><span>De la descarga a tu primer chat en pocos minutos.</span></a>
  <a href="docs:mission"><b>Modo Mission</b><span>Describe un objetivo y deja que Noelle proponga y monte el stack.</span></a>
  <a href="docs:models"><b>Modelos y builds</b><span>Puntuaciones de compatibilidad, opciones de ejecución, perfiles y builds de 4-bit.</span></a>
  <a href="docs:evaluation"><b>Laboratorio de Evaluación</b><span>Compara modelos con datasets y guarda un historial de cada ejecución.</span></a>
  <a href="docs:knowledge"><b>Conocimiento</b><span>Conversa con tus documentos y mide la calidad de la recuperación.</span></a>
  <a href="docs:api"><b>API local</b><span>Endpoints compatibles con OpenAI, alias y enrutamiento automático.</span></a>
  <a href="docs:mcp"><b>Servidor MCP</b><span>Deja que Claude Code, Cursor y otros agentes usen tus modelos locales.</span></a>
</div>

## Cómo está organizado Noelle

| Página | Qué haces en ella |
|---|---|
| **Discover** | Explora el catálogo de Hugging Face. Cada modelo muestra una puntuación de 0 a 100 para tu máquina. |
| **Mission** | Describe lo que quieres construir; Noelle propone modelos y los configura paso a paso. |
| **Espacio de trabajo** | Un modelo cada vez: análisis, descarga, ajustes del runtime y un playground para su tipo. |
| **Conocimiento** | Bases de conocimiento creadas a partir de tus documentos, búsqueda y evaluación de la recuperación. |
| **Evaluar** | Ejecuta datasets con varios modelos; historial y una matriz de rendimiento. |
| **Comparar** | Un prompt, hasta cuatro modelos lado a lado. |
| **Almacenamiento** | Uso del disco, el Asesor de almacenamiento y herramientas de limpieza. |
| **API** | El servidor local compatible con OpenAI, los alias y fragmentos de código listos para copiar. |

## Qué se ejecuta dónde

Noelle tiene dos partes. La **aplicación** que ves se encarga de la exploración, las descargas y los ajustes. El **runtime de modelos** es un
proceso separado que carga los modelos y genera las respuestas. El runtime funciona sin conexión y nunca recibe tu
token de Hugging Face; y si un modelo se queda sin memoria, solo se reinicia el runtime: la aplicación conserva tu trabajo.

> ¿Es tu primera vez con la IA local? Empieza por el [inicio rápido](docs:quickstart). Te guía con tu primer modelo en pocos
> minutos.
