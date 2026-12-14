---
title: MCP-сервер
nav: MCP-сервер
description: Дайте Claude Code, Cursor и другим агентам доступ к вашим локальным моделям, базам знаний и поиску по Hugging Face через Model Context Protocol.
section: Developers
order: 21
slug: mcp
---

`noelle mcp` запускает сервер [Model Context Protocol](https://modelcontextprotocol.io), чтобы кодирующие агенты, такие как
Claude Code и Cursor, могли использовать Noelle как набор инструментов.

## Настройка

**Claude Code:**

```bash
claude mcp add noelle -- noelle mcp
```

**Другие клиенты (Cursor, Claude Desktop, …):** выполните `noelle mcp --print-config` и вставьте выведенный JSON в
конфигурацию MCP клиента. В нём указана правильная команда для вашей установки, например:

```json
{
  "mcpServers": {
    "noelle": { "command": "/Applications/Noelle.app/Contents/MacOS/Noelle", "args": ["mcp"] }
  }
}
```

После установки пакета для Linux команда `noelle` доступна в PATH. В macOS используйте
`/Applications/Noelle.app/Contents/MacOS/Noelle`, а в Windows — `Noelle.exe` из папки установки.

## Инструменты

| Инструмент | Что делает |
|---|---|
| `hardware_info` | Ваш ускоритель, доступная память, пропускная способность памяти и установленные движки |
| `list_local_models` | Модели, скачанные или собранные в Noelle |
| `search_models` | Поиск по Hugging Face с оценкой совместимости для этой машины |
| `inspect_model` | Всё, что есть на вкладке Analysis: варианты запуска, рекомендация, контекст, скорость |
| `chat` | Ответ в чате от локальной модели (`"model": "auto"` позволяет Noelle выбрать модель) |
| `embed` | Векторы эмбеддингов от локальной модели эмбеддингов |
| `list_knowledge_bases`, `query_knowledge_base` | Поиск по вашим базам знаний |

`chat`, `embed` и инструменты баз знаний работают через [локальный API](docs:api), поэтому сначала **запустите сервер** на странице
API. Если вы задали ключ API, MCP-сервер прочитает его из настроек Noelle.

## Конфиденциальность

MCP-сервер общается только с API-сервером на этом компьютере — любой другой адрес он отклоняет — и никогда не записывает в журнал ваши
запросы или ключ API. Он не может ничего скачивать, удалять или запускать за пределами этих инструментов.
