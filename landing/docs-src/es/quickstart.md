---
title: Inicio rápido
nav: Inicio rápido
description: Encuentra un modelo que encaje en tu ordenador, descárgalo y conversa con él en pocos minutos.
section: Get started
order: 3
slug: quickstart
---

Esta guía te lleva desde una instalación recién hecha hasta un modelo de chat local que funciona.

## 1. Encuentra un modelo que encaje

Abre **Discover** y elige **Texto y lenguaje**. Cada tarjeta lleva una insignia con una **puntuación de 0 a 100** para tu
ordenador:

- **Verde**: se ejecuta de forma nativa con precisión completa.
- **Amarillo**: necesita un build de 4-bit para caber en memoria.
- **Rojo**: demasiado grande, o solo puede recurrir a la CPU, con lentitud.

Ordena por **Más descargas** para ver primero los modelos más conocidos. En una máquina de 16 GB, buenas primeras opciones son modelos de
1 a 4 mil millones de parámetros, como `Qwen/Qwen2.5-1.5B-Instruct` o `HuggingFaceTB/SmolLM2-1.7B-Instruct`.

## 2. Revisa el análisis

Haz clic en una tarjeta para abrirla en el **Espacio de trabajo**. La barra lateral muestra la puntuación; la pestaña **Analysis** la explica y
enumera todas las formas de ejecutar el modelo (precisión completa, 8-bit, 4-bit MLX, GGUF, …) con la memoria que necesita cada una. Consulta
[Modelos y builds](docs:models) para más detalles.

## 3. Descarga

Haz clic en **Descargar** en la barra lateral. Las descargas se reanudan si se interrumpen y cada archivo se comprueba con su
checksum. Puedes seguir el progreso en la barra superior o en la página **Almacenamiento**.

## 4. Carga el modelo y conversa

Cuando termine la descarga, haz clic en **Cargar modelo**, escribe un mensaje en el **Playground de texto** y pulsa **Enter**.
Cada respuesta muestra el tiempo hasta el primer token y la velocidad en tokens por segundo.

> Consejo: el menú **Perfil** (Equilibrado, Calidad, Rápido, Poca memoria, Contexto máximo) elige por ti el mejor build. Si
> antes hay que crear el build recomendado, Noelle te lo indica y la pestaña **Optimizar** lo crea con un clic.

## 5. Siguientes pasos

- Deja que Noelle elija los modelos para todo un proyecto con el [modo Mission](docs:mission).
- Descubre qué modelo rinde mejor en tus tareas en el [Laboratorio de Evaluación](docs:evaluation).
- Conversa con tus propios documentos usando [Conocimiento](docs:knowledge).
- Usa el modelo desde tu código con la [API local](docs:api).
