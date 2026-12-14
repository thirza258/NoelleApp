---
title: Servidor MCP
nav: Servidor MCP
description: Deja que Claude Code, Cursor y otros agentes usen tus modelos locales, tus bases de conocimiento y la búsqueda de Hugging Face mediante el Model Context Protocol.
section: Developers
order: 21
slug: mcp
---

`noelle mcp` ejecuta un servidor de [Model Context Protocol](https://modelcontextprotocol.io), para que agentes de programación como
Claude Code y Cursor puedan usar Noelle como un conjunto de herramientas.

## Configuración

**Claude Code:**

```bash
claude mcp add noelle -- noelle mcp
```

**Otros clientes (Cursor, Claude Desktop, …):** ejecuta `noelle mcp --print-config` y pega el JSON que muestra en
la configuración MCP del cliente. Contiene el comando correcto para tu instalación, por ejemplo:

```json
{
  "mcpServers": {
    "noelle": { "command": "/Applications/Noelle.app/Contents/MacOS/Noelle", "args": ["mcp"] }
  }
}
```

El comando `noelle` queda en tu PATH después de instalar el paquete de Linux. En macOS usa
`/Applications/Noelle.app/Contents/MacOS/Noelle`, y en Windows el `Noelle.exe` de tu carpeta de instalación.

## Herramientas

| Herramienta | Qué hace |
|---|---|
| `hardware_info` | Tu acelerador, la memoria utilizable, el ancho de banda de memoria y los motores instalados |
| `list_local_models` | Modelos descargados o creados en Noelle |
| `search_models` | Búsqueda en Hugging Face con una puntuación de compatibilidad para esta máquina |
| `inspect_model` | Todo lo que muestra la pestaña Analysis: opciones de ejecución, recomendación, contexto, velocidad |
| `chat` | Una respuesta de chat de un modelo local (`"model": "auto"` deja que Noelle elija) |
| `embed` | Vectores de embeddings de un modelo de embeddings local |
| `list_knowledge_bases`, `query_knowledge_base` | Busca en tus bases de conocimiento |

`chat`, `embed` y las herramientas de conocimiento pasan por la [API local](docs:api), así que antes **inicia el servidor** en la página
API. Si configuraste una clave de API, el servidor MCP la lee de los ajustes de Noelle.

## Privacidad

El servidor MCP solo se comunica con el servidor de API de este ordenador (rechaza cualquier otra dirección) y nunca registra tus
prompts ni la clave de API. No puede descargar, eliminar ni ejecutar nada fuera de estas herramientas.
