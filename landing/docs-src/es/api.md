---
title: API local
nav: API local
description: Usa tus modelos locales desde cualquier cliente compatible con OpenAI, con alias, enrutamiento automático, generación de imágenes y búsqueda en bases de conocimiento.
section: Developers
order: 20
slug: api
---

Noelle incluye un **servidor de API compatible con OpenAI** para que tus scripts, aplicaciones y herramientas puedan usar tus modelos locales.
Abre la página **API** y haz clic en **Iniciar servidor**. Por defecto escucha en `http://127.0.0.1:8765/v1`.

## Ejemplo rápido

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="HuggingFaceTB/SmolLM2-360M-Instruct",
    messages=[{"role": "user", "content": "Write a haiku about rain."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

La página API tiene fragmentos listos para copiar para curl, Python, Cursor, Continue y LangChain.

## Endpoints

| Método | Ruta | |
|---|---|---|
| GET | `/v1/models` | Modelos descargados, tus alias y `auto` |
| POST | `/v1/chat/completions` | Chat, con streaming (Server-Sent Events) |
| POST | `/v1/embeddings` | Vectores de un modelo de embeddings local |
| POST | `/v1/audio/transcriptions` | Voz a texto a partir de un archivo subido |
| POST | `/v1/images/generations` | Texto a imagen, devuelta en base64 (`b64_json`) |
| GET | `/v1/knowledge` | Tus bases de conocimiento |
| POST | `/v1/knowledge/query` | Busca en una base de conocimiento: `{"collection", "query", "top_k"}` |
| GET | `/health` | Estado del servidor y del runtime |

El nombre del modelo es el que aparece en la página API (normalmente, el id del repositorio de Hugging Face). Los builds locales aparecen
con su nombre de build.

## Alias

Los alias son nombres estables que apuntan a un modelo, por ejemplo `noelle-chat` o `noelle-code`. Tus aplicaciones usan el alias,
y puedes cambiar el modelo que hay detrás en la página API sin tocar el código. Las respuestas indican el modelo que
respondió realmente, también en la cabecera `x-noelle-model`.

## Enrutamiento automático: `"model": "auto"`

Con `"model": "auto"`, Noelle elige un modelo descargado para cada petición:

| Petición | Orden de preferencia |
|---|---|
| Chat que parece código | el alias `noelle-code` |
| Otro chat | el alias `noelle-chat`, un modelo que ya esté cargado, el modelo de texto usado más recientemente |
| Embeddings | el alias `noelle-embed`, un modelo de embeddings cargado, el modelo de embeddings de tu base de conocimiento, el más reciente |
| Imágenes | el alias `noelle-image`, el modelo de imagen más reciente |

Las cabeceras `x-noelle-routed-model` y `x-noelle-route-reason` te indican qué se eligió y por qué.

## Imágenes

```bash
curl http://127.0.0.1:8765/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "auto", "prompt": "a lighthouse at dusk, watercolor", "size": "512x512", "seed": 7}'
```

`size` debe tener la forma `WIDTHxHEIGHT`, con ambos lados múltiplos de 8 entre 256 y 2048. Solo se admiten `"n": 1` y
`"response_format": "b64_json"`; `steps` y `seed` son extras opcionales.

## Seguridad

- El servidor solo escucha en este ordenador (`127.0.0.1`).
- Solo responde a peticiones dirigidas a `127.0.0.1`, `localhost` o `[::1]`, lo que impide que los sitios web lleguen a él
  mediante trucos de DNS, y los endpoints JSON exigen `Content-Type: application/json`.
- Configura una **clave de API** en la página API para exigir `Authorization: Bearer <key>` a todos los clientes, incluidos otros
  programas de este ordenador.
