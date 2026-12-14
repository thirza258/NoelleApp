---
title: Laboratorio de Evaluación
nav: Laboratorio de Evaluación
description: Compara modelos locales con datasets integrados o propios, conserva un historial reproducible y usa la precisión y la velocidad como control en tu CI.
section: Using Noelle
order: 12
slug: evaluation
---

El Laboratorio de Evaluación responde a *¿qué modelo es el mejor para mi trabajo?* con cifras de tu propia máquina.

## Ejecutar una evaluación

1. Abre **Evaluar** y marca los modelos que quieres comparar (modelos de texto descargados y builds locales).
2. Elige un dataset, o haz clic en el icono de subida para importar uno propio.
3. Deja la **temperatura 0** para obtener respuestas repetibles y haz clic en **Ejecutar evaluación**.

Los modelos se ejecutan uno tras otro en la GPU y cada uno se carga una sola vez. Si no caben todos en memoria, Noelle libera cada
modelo antes de cargar el siguiente. La clasificación se va rellenando en directo; haz clic en un modelo para ver cada caso con su salida,
su puntuación y sus tiempos.

## Datasets integrados

| Dataset | Qué comprueba |
|---|---|
| `reasoning-math` | Problemas aritméticos breves con enunciado (respuesta numérica) |
| `json-output` | JSON válido con las claves, los tipos y los valores correctos |
| `instruction-following` | Reglas de formato: una sola palabra, todo en mayúsculas, listas, rangos numéricos |
| `sentiment` | Clasificación positiva / negativa / neutral |
| `coding-python` | Funciones pequeñas de Python, comprobadas de forma estática: el código generado nunca se ejecuta |
| `indonesian-qa` | Cultura general en indonesio |
| `translation-en-id` | Traducción inglés → indonesio |
| `chat-latency` | Prompts cotidianos, solo tiempos |

## Tus propios datasets

Un dataset es un archivo JSONL: una primera línea opcional que lo describe y, después, un caso por línea.

```json
{"_dataset": {"name": "support", "title": "Support tickets", "description": "Routing questions"}}
{"id": "t1", "prompt": "Customer: my card was charged twice. Which team? Answer billing, tech or sales.", "expected": "billing", "scorer": "choice", "choices": ["billing", "tech", "sales"]}
{"id": "t2", "prompt": "What is 12 x 8? Answer with just the number.", "expected": 96, "scorer": "numeric"}
```

| Puntuador | Aprueba cuando |
|---|---|
| `exact` | La respuesta es igual a `expected` (sin tener en cuenta mayúsculas ni puntuación) |
| `contains` / `contains_all` | Aparece alguna / todas las frases de `expected` |
| `regex` | Todos los patrones de `expected` coinciden y ninguno de `forbid` lo hace |
| `numeric` | El último número de la respuesta es igual a `expected` (`tolerance` opcional) |
| `choice` | La primera de las `choices` que se menciona es `expected` |
| `json` | La respuesta es JSON y supera las comprobaciones `required`, `types`, `equals`, `patterns`, `items` o `value` |
| `none` | Sin puntuación: solo tiempos |

Los casos también pueden usar `messages` en lugar de `prompt`, un prompt `system`, `tags` y su propio `max_new_tokens`.

## Historial y matriz de rendimiento

Cada ejecución se guarda como un **experimento** con la huella del dataset, los ajustes de generación, el hardware y la
revisión exacta de cada modelo. Abre ejecuciones anteriores desde **Historial** y expórtalas como JSON o Markdown. La
**Matriz de rendimiento** combina todas las ejecuciones terminadas: velocidad mediana, tiempo hasta el primer token, memoria máxima y precisión por
modelo, build y dispositivo. Las ejecuciones de Comparar también aparecen en el historial.

## Comparar

Para echar un vistazo rápido sin dataset, **Comparar** ejecuta un prompt en hasta cuatro modelos lado a lado y muestra el tiempo hasta el
primer token, los tokens por segundo, la memoria máxima y el tiempo de carga.

## Desde la línea de comandos y en CI

```bash
noelle eval --list-datasets
noelle eval -m HuggingFaceTB/SmolLM2-360M-Instruct -d builtin:sentiment -d ./support.jsonl \
    -t "accuracy>=0.7" -t "tok_s>=20" --json results.json --markdown report.md
noelle eval --recipe nightly.yaml --baseline last-week.json --max-regression 0.1
```

`noelle eval` termina con el código **1** cuando falla un umbral o la comparación con la referencia, así que puede servir de control en un
pipeline de CI. Una receta agrupa una ejecución completa:

```yaml
name: nightly
models: [HuggingFaceTB/SmolLM2-360M-Instruct, local/SmolLM2-360M-Instruct-mlx-4bit]
datasets: [builtin:instruction-following, ./support.jsonl]
params: {max_new_tokens: 256, temperature: 0}
thresholds: [accuracy>=0.7, tok_s>=25]
```
