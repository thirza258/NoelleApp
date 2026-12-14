---
title: MCP 服务器
nav: MCP 服务器
description: 通过 Model Context Protocol，让 Claude Code、Cursor 等代理使用你的本地模型、知识库和 Hugging Face 搜索。
section: Developers
order: 21
slug: mcp
---

`noelle mcp` 会运行一个 [Model Context Protocol](https://modelcontextprotocol.io) 服务器，让 Claude Code 和 Cursor 等编程代理把 Noelle 当作一组工具来使用。

## 设置

**Claude Code**：

```bash
claude mcp add noelle -- noelle mcp
```

**其他客户端（Cursor、Claude Desktop……）**：运行 `noelle mcp --print-config`，然后把它输出的 JSON 粘贴到客户端的 MCP 配置中。其中包含适用于你的安装的正确命令，例如：

```json
{
  "mcpServers": {
    "noelle": { "command": "/Applications/Noelle.app/Contents/MacOS/Noelle", "args": ["mcp"] }
  }
}
```

安装 Linux 软件包后，`noelle` 命令就会出现在你的 PATH 中。在 macOS 上请使用 `/Applications/Noelle.app/Contents/MacOS/Noelle`，在 Windows 上请使用安装文件夹中的 `Noelle.exe`。

## 工具

| 工具 | 作用 |
|---|---|
| `hardware_info` | 你的加速器、可用内存、内存带宽和已安装的引擎 |
| `list_local_models` | 在 Noelle 中下载或构建的模型 |
| `search_models` | Hugging Face 搜索，并附带针对这台电脑的适配评分 |
| `inspect_model` | Analysis 标签页中的全部内容：运行选项、推荐、上下文、速度 |
| `chat` | 使用本地模型完成一次聊天补全（`"model": "auto"` 让 Noelle 自动选择） |
| `embed` | 由本地嵌入模型生成的嵌入向量 |
| `list_knowledge_bases`、`query_knowledge_base` | 搜索你的知识库 |

`chat`、`embed` 和知识库工具都通过[本地 API](docs:api) 工作，所以请先在 API 页面上**启动服务器**。如果你设置了 API 密钥，MCP 服务器会从 Noelle 的设置中读取它。

## 隐私

MCP 服务器只与这台电脑上的 API 服务器通信——它会拒绝任何其他地址——并且永远不会记录你的提示词或 API 密钥。除了这些工具之外，它无法下载、删除或运行任何东西。
