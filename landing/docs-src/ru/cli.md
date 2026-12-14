---
title: Командная строка
nav: Командная строка
description: Справочник по команде noelle — analyze, run, eval, mcp, download, env и другие.
section: Developers
order: 22
slug: cli
---

Та же программа `noelle`, которая открывает приложение, содержит команды для скриптов и CI. После установки пакета для Linux она
доступна в PATH; в macOS используйте `/Applications/Noelle.app/Contents/MacOS/Noelle`, а в Windows — `Noelle.exe` из папки
установки. При запуске из исходного кода используйте `python -m noelle`.

| Команда | Назначение |
|---|---|
| `noelle` | Открыть приложение |
| `noelle setup` | Открыть помощник настройки |
| `noelle analyze REPO` | Оценка совместимости, варианты запуска и рекомендация для этой машины |
| `noelle run -m MODEL "prompt"` | Отправить один запрос локальной модели и получить ответ в потоковом режиме |
| `noelle eval …` | Запустить Лабораторию оценки из терминала |
| `noelle mcp` | Сервер Model Context Protocol через stdio |
| `noelle download REPO` | Скачивание в кэш Hugging Face с проверкой и возобновлением |
| `noelle env …` | Управление отдельными окружениями среды выполнения |
| `noelle server` | API-сервер отдельно от приложения (обычно запускается из приложения) |

## noelle analyze

```bash
noelle analyze Qwen/Qwen2.5-7B-Instruct
noelle analyze Qwen/Qwen2.5-7B-Instruct --profile low_memory --json
```

Профили: `balanced`, `quality`, `fast`, `low_memory`, `max_context`.

## noelle run

```bash
noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct "Explain KV caching in two sentences." --metrics
cat notes.txt | noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct --system "Summarise the text."
```

Параметры: `--system`, `--precision`, `--device`, `--max-new-tokens`, `--temperature`, `--metrics` (выводит в stderr время до
первого токена и скорость).

## noelle eval

```bash
noelle eval --list-datasets
noelle eval -m MODEL [-m MODEL …] -d builtin:NAME|FILE.jsonl [-d …] \
    [-t "accuracy>=0.8"] [-t "tok_s>=20"] [-t "ttft_ms<=1000"] \
    [--baseline previous.json --max-regression 0.1] \
    [--json results.json] [--markdown report.md] [--recipe recipe.yaml] [--no-save]
```

Коды выхода: **0** — все проверки пройдены, **1** — не пройден порог или сравнение с эталоном, **2** — ошибка. Метрики для
порогов: `accuracy`, `score`, `tok_s`, `ttft_ms`, `ttft_ms_p95`, `latency_ms`, `errors`. Форматы наборов данных и рецептов описаны в
разделе [Лаборатория оценки](docs:evaluation).

## noelle mcp

```bash
noelle mcp                  # serve MCP on stdin/stdout
noelle mcp --print-config   # JSON to paste into an MCP client
noelle mcp --api-url http://127.0.0.1:9000
```

См. [MCP-сервер](docs:mcp).

## noelle download

```bash
noelle download HuggingFaceTB/SmolLM2-360M-Instruct
noelle download bartowski/Qwen2.5-7B-Instruct-GGUF --include "*Q4_K_M.gguf"
```

Параметры: `--revision`, `--include` / `--exclude` (шаблоны), `--local-dir`, `--max-workers`, `--retries`,
`--dry-run`. Файлы проверяются по опубликованным контрольным суммам.

## noelle env

```bash
noelle env create lab --profile base --profile rag
noelle env list
noelle env verify lab
noelle env export lab -o noelle-env.yaml
noelle env import noelle-env.yaml --name lab-copy
noelle env remove lab
```

Профили: `base`, `diffusion`, `rag`, `server`, `peft`, `mlx`, `cuda-quant`, `gguf`.
