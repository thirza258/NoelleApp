---
title: 本地 API
nav: 本地 API
description: 通过任何兼容 OpenAI 的客户端使用你的本地模型，支持别名、自动路由、图像生成和知识库搜索。
section: Developers
order: 20
slug: api
---

Noelle 内置一个**兼容 OpenAI 的 API 服务器**，让你的脚本、应用和工具都能使用你的本地模型。打开 **API** 页面并点击**启动服务器**。默认监听地址为 `http://127.0.0.1:8765/v1`。

## 快速示例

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

API 页面提供了适用于 curl、Python、Cursor、Continue 和 LangChain 的代码片段，可直接复制使用。

## 端点

| 方法 | 路径 | |
|---|---|---|
| GET | `/v1/models` | 已下载的模型、你的别名以及 `auto` |
| POST | `/v1/chat/completions` | 聊天，支持流式输出（Server-Sent Events） |
| POST | `/v1/embeddings` | 由本地嵌入模型生成的向量 |
| POST | `/v1/audio/transcriptions` | 将上传文件中的语音转为文字 |
| POST | `/v1/images/generations` | 文字生成图像，以 base64（`b64_json`）返回 |
| GET | `/v1/knowledge` | 你的知识库 |
| POST | `/v1/knowledge/query` | 搜索知识库：`{"collection", "query", "top_k"}` |
| GET | `/health` | 服务器和运行时状态 |

模型名称即 API 页面上显示的名称（通常是 Hugging Face 仓库 ID）。本地构建以其构建名称列出。

## 别名

别名是指向某个模型的固定名称——例如 `noelle-chat` 或 `noelle-code`。你的应用使用别名，而你可以在 API 页面上切换别名背后的模型，无需修改任何代码。响应会报告实际作答的模型，该信息也会出现在 `x-noelle-model` 响应头中。

## 自动路由：`"model": "auto"`

使用 `"model": "auto"` 时，Noelle 会为每个请求挑选一个已下载的模型：

| 请求 | 优先顺序 |
|---|---|
| 看起来与代码相关的聊天 | `noelle-code` 别名 |
| 其他聊天 | `noelle-chat` 别名、已加载的模型、最近使用的文本模型 |
| 嵌入 | `noelle-embed` 别名、已加载的嵌入模型、你的知识库所用的嵌入模型、最近使用的嵌入模型 |
| 图像 | `noelle-image` 别名、最近使用的图像模型 |

`x-noelle-routed-model` 和 `x-noelle-route-reason` 响应头会告诉你选择了哪个模型以及原因。

## 图像

```bash
curl http://127.0.0.1:8765/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "auto", "prompt": "a lighthouse at dusk, watercolor", "size": "512x512", "seed": 7}'
```

`size` 必须采用 `WIDTHxHEIGHT` 格式，且宽和高都必须是 8 的倍数，取值范围为 256 到 2048。仅支持 `"n": 1` 和 `"response_format": "b64_json"`；`steps` 和 `seed` 是可选的额外参数。

## 安全

- 服务器只在这台电脑上监听（`127.0.0.1`）。
- 它只响应发往 `127.0.0.1`、`localhost` 或 `[::1]` 的请求，从而防止网站借助 DNS 手段访问它；JSON 端点要求 `Content-Type: application/json`。
- 在 API 页面上设置 **API 密钥**后，所有客户端（包括这台电脑上的其他程序）都必须发送 `Authorization: Bearer <key>`。
