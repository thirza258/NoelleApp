---
title: Línea de comandos
nav: Línea de comandos
description: Referencia del comando noelle: analyze, run, eval, mcp, download, env y más.
section: Developers
order: 22
slug: cli
---

El mismo programa `noelle` que abre la aplicación también tiene comandos para scripts y CI. Tras instalar el paquete de Linux
queda en tu PATH; en macOS usa `/Applications/Noelle.app/Contents/MacOS/Noelle`, y en Windows el
`Noelle.exe` de tu carpeta de instalación. Desde el código fuente, usa `python -m noelle`.

| Comando | Para qué sirve |
|---|---|
| `noelle` | Abre la aplicación |
| `noelle setup` | Abre el asistente de configuración |
| `noelle analyze REPO` | Puntuación de compatibilidad, opciones de ejecución y recomendación para esta máquina |
| `noelle run -m MODEL "prompt"` | Envía un prompt a un modelo local y transmite la respuesta en streaming |
| `noelle eval …` | Ejecuta el Laboratorio de Evaluación desde la terminal |
| `noelle mcp` | Servidor de Model Context Protocol por stdio |
| `noelle download REPO` | Descarga verificada y reanudable en la caché de Hugging Face |
| `noelle env …` | Gestiona entornos de runtime separados |
| `noelle server` | El servidor de API por sí solo (normalmente se inicia desde la aplicación) |

## noelle analyze

```bash
noelle analyze Qwen/Qwen2.5-7B-Instruct
noelle analyze Qwen/Qwen2.5-7B-Instruct --profile low_memory --json
```

Perfiles: `balanced`, `quality`, `fast`, `low_memory`, `max_context`.

## noelle run

```bash
noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct "Explain KV caching in two sentences." --metrics
cat notes.txt | noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct --system "Summarise the text."
```

Opciones: `--system`, `--precision`, `--device`, `--max-new-tokens`, `--temperature`, `--metrics` (escribe en stderr el tiempo hasta el
primer token y la velocidad).

## noelle eval

```bash
noelle eval --list-datasets
noelle eval -m MODEL [-m MODEL …] -d builtin:NAME|FILE.jsonl [-d …] \
    [-t "accuracy>=0.8"] [-t "tok_s>=20"] [-t "ttft_ms<=1000"] \
    [--baseline previous.json --max-regression 0.1] \
    [--json results.json] [--markdown report.md] [--recipe recipe.yaml] [--no-save]
```

Códigos de salida: **0** si se superaron todas las comprobaciones, **1** si falló un umbral o la comparación con la referencia, **2** si hubo un error. Métricas para
los umbrales: `accuracy`, `score`, `tok_s`, `ttft_ms`, `ttft_ms_p95`, `latency_ms`, `errors`. Consulta el
[Laboratorio de Evaluación](docs:evaluation) para ver los formatos de dataset y de receta.

## noelle mcp

```bash
noelle mcp                  # serve MCP on stdin/stdout
noelle mcp --print-config   # JSON to paste into an MCP client
noelle mcp --api-url http://127.0.0.1:9000
```

Consulta [Servidor MCP](docs:mcp).

## noelle download

```bash
noelle download HuggingFaceTB/SmolLM2-360M-Instruct
noelle download bartowski/Qwen2.5-7B-Instruct-GGUF --include "*Q4_K_M.gguf"
```

Opciones: `--revision`, `--include` / `--exclude` (patrones), `--local-dir`, `--max-workers`, `--retries`,
`--dry-run`. Los archivos se comprueban con sus checksums publicados.

## noelle env

```bash
noelle env create lab --profile base --profile rag
noelle env list
noelle env verify lab
noelle env export lab -o noelle-env.yaml
noelle env import noelle-env.yaml --name lab-copy
noelle env remove lab
```

Perfiles: `base`, `diffusion`, `rag`, `server`, `peft`, `mlx`, `cuda-quant`, `gguf`.
