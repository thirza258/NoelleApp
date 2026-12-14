---
title: Conocimiento
nav: Conocimiento
description: Crea bases de conocimiento locales a partir de tus documentos, conversa con ellas con citas y mide la calidad de la recuperación.
section: Using Noelle
order: 13
slug: knowledge
---

**Conocimiento** convierte tus documentos en bases de conocimiento buscables que los modelos de chat pueden usar para responder con
citas. Todo (la lectura de archivos, los embeddings y la búsqueda) ocurre en tu ordenador.

## Crear una base de conocimiento

1. Abre **Conocimiento** y haz clic en **Nueva base de conocimiento**.
2. Ponle un nombre y elige un **modelo de embeddings**. Para inglés, `sentence-transformers/all-MiniLM-L6-v2` es pequeño y
   rápido; para indonesio y otros idiomas, `BAAI/bge-m3` funciona bien. Si el modelo aún no está descargado, Noelle
   se ofrece a descargarlo.
3. En la pestaña **Documentos**, añade archivos o una carpeta entera.

Entre los archivos compatibles están PDF, Word (`.docx`), Markdown, texto plano, HTML, CSV, JSON y código fuente. Las carpetas ocultas,
como `.git`, se omiten. Los PDF escaneados sin capa de texto aparecen como omitidos.

## Búsqueda

La pestaña **Buscar** lanza una consulta sobre la base y muestra los mejores pasajes con su puntuación, archivo y página, además de
un botón para copiar una cita.

## Conversar con tus documentos

En el playground de texto del Espacio de trabajo, marca **Documentos** y elige una base de conocimiento. Las respuestas citan sus fuentes, y el
panel **Fuentes** muestra los pasajes utilizados. Marca también **Búsqueda web** para añadir resultados de tu propia instancia de
[SearXNG](https://docs.searxng.org/) (configura su dirección en **Ajustes › Fundamentación**).

## Medir la calidad de la recuperación

La pestaña **Evaluar** comprueba si se devuelven los documentos correctos para tus preguntas. Añade casos (una pregunta y
los nombres de archivo, o partes de rutas, que deberían encontrarse) o impórtalos como JSONL:

```json
{"query": "How do I reset the router?", "relevant": ["router-manual.pdf"]}
{"query": "What is the refund period?", "relevant": ["policies/refunds.md"]}
```

Elige **k** (cuántos resultados cuentan) y ejecuta. Noelle informa de:

| Métrica | Significado |
|---|---|
| **Tasa de aciertos@k** | Proporción de preguntas con al menos un documento relevante entre los k primeros |
| **Recall@k** | Proporción de los documentos esperados que se encontraron |
| **Precisión@k** | Proporción de los k primeros resultados que son relevantes |
| **MRR** | Lo arriba que aparece, de media, el primer resultado relevante |
| **nDCG@k** | Calidad de la ordenación, que premia los resultados relevantes situados cerca de los primeros puestos |

Selecciona una segunda base de conocimiento para comparar **A vs B**: por ejemplo, los mismos documentos con dos tamaños de fragmento o dos
modelos de embeddings.

## Ajustes

Cada base de conocimiento tiene su propio **tamaño de fragmento** y su propio **solapamiento** (512 y 64 tokens por defecto), que se aplican a los documentos
que añadas después. El modelo de embeddings queda fijado en cuanto la base contiene documentos.
