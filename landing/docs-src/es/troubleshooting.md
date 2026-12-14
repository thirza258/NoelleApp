---
title: Solución de problemas
nav: Solución de problemas
description: Soluciones a problemas habituales: falta de memoria, modelos con acceso restringido, código remoto bloqueado, herramientas GGUF, generación lenta, avisos del instalador y errores de la API.
section: Reference
order: 31
slug: troubleshooting
---

## Memoria insuficiente («Out of memory») al cargar o generar

El modelo necesita más memoria de la que hay libre. Elige el perfil **Poca memoria** o un build de 4-bit en la pestaña **Analysis**,
cierra otros modelos (en la mayoría de los portátiles solo cabe un modelo grande) y cierra las aplicaciones que consumen mucha memoria. El runtime se recupera
solo; si se ha detenido, haz clic en **Reiniciar runtime** en el aviso.

## «El runtime de modelos se detuvo inesperadamente»

Haz clic en **Reiniciar runtime**. **Mostrar registro** muestra las últimas líneas que escribió el runtime. Los registros están en `~/.noelle/logs/`
(`app.log`, `worker-stderr.log`, `server-access.log`, `mcp.log`).

## Un modelo indica que tiene acceso restringido (401 o 403)

Abre el modelo en huggingface.co, acepta su licencia con tu cuenta y, después, añade un token de Hugging Face en
**Ajustes › Cuenta** (basta con un token de lectura).

## «Código remoto bloqueado»

El repositorio incluye código Python que se ejecuta al cargar el modelo. Revísalo y, después, elige **Permitir una vez**,
**Confiar en el repositorio** o **Confiar en el editor** en la barra lateral del Espacio de trabajo. Consulta
[Modelos y builds](docs:models#repositories-that-run-their-own-code).

## Los modelos GGUF necesitan llama.cpp

Noelle se ofrece a descargar las herramientas oficiales de llama.cpp la primera vez que las necesitas. También puedes instalarlas, actualizarlas o
eliminarlas en **Ajustes › Componentes**.

## La generación es lenta

Revisa la insignia del modelo y la pestaña **Analysis**: una insignia roja o «CPU fallback» significa que el modelo no cabe en tu
GPU. En un Mac, un build **4-bit MLX** suele ser varias veces más rápido que la precisión completa; en un PC sin una
GPU potente, un build **GGUF** es la mejor opción.

## macOS: «No se puede abrir Noelle»

Abre **Ajustes del Sistema › Privacidad y seguridad**, desplázate hacia abajo y haz clic en **Abrir igualmente**. Solo tienes que hacerlo una vez.

## Windows: «Windows protegió su PC»

Haz clic en **Más información › Ejecutar de todas formas**.

## Errores de la API

| Estado | Causa | Solución |
|---|---|---|
| 401 | Hay una clave de API configurada | Envía `Authorization: Bearer <key>` |
| 404 `model_not_found` | Modelo o alias desconocido | Usa un nombre de `GET /v1/models` |
| 415 | El cuerpo no se envió como JSON | Añade `Content-Type: application/json` |
| 421 | Petición dirigida a otro nombre de host | Usa `http://127.0.0.1:8765` o `http://localhost:8765` |
| 503 `worker_unavailable` | El runtime de modelos no está en ejecución | Abre Noelle e inicia o reinicia el runtime |

## MCP: «Noelle's API server is not running»

Inicia el servidor en la página **API** de Noelle; las herramientas MCP `chat`, `embed` y las de conocimiento lo utilizan.
