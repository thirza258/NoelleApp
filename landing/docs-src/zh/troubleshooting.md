---
title: 故障排除
nav: 故障排除
description: 常见问题的解决方法——内存不足、受限模型、远程代码被阻止、GGUF 工具、生成缓慢、安装程序警告和 API 错误。
section: Reference
order: 31
slug: troubleshooting
---

## 加载或生成时提示“内存不足”

模型所需的内存超过了可用内存。在 **Analysis** 标签页中选择**低内存**配置文件或某个 4-bit 构建，关闭其他模型（大多数笔记本电脑只能容纳一个大型模型），并退出占用大量内存的应用。运行时会自行恢复；如果它已停止，请点击横幅中的**重启运行时**。

## “模型运行时意外停止”

点击**重启运行时**。**显示日志**会显示运行时最后写入的几行内容。日志位于 `~/.noelle/logs/`（`app.log`、`worker-stderr.log`、`server-access.log`、`mcp.log`）。

## 模型提示它是受限模型（401 或 403）

在 huggingface.co 上打开该模型，用你的账户接受其许可证，然后在**设置 › 账户**中添加 Hugging Face token（只读 token 即可）。

## “远程代码已被阻止”

该仓库附带在模型加载时运行的 Python 代码。请先查看这些代码，然后在工作区侧边栏中选择**允许一次**、**信任仓库**或**信任发布者**。参见[模型与构建](docs:models#repositories-that-run-their-own-code)。

## GGUF 模型需要 llama.cpp

当你第一次需要时，Noelle 会提出下载官方的 llama.cpp 工具。你也可以在**设置 › 组件**中安装、更新或移除它们。

## 生成速度很慢

查看模型的徽章和 **Analysis** 标签页：红色徽章或“CPU 回退”表示该模型无法装入你的 GPU。在 Mac 上，**4-bit MLX** 构建通常比全精度快好几倍；在没有强劲 GPU 的 PC 上，**GGUF** 构建是最佳选择。

## macOS：“无法打开 Noelle”

打开**系统设置 › 隐私与安全性**，向下滚动并点击**仍要打开**。这一步只需要做一次。

## Windows：“Windows 已保护你的电脑”

点击**更多信息 › 仍要运行**。

## API 错误

| 状态码 | 原因 | 解决方法 |
|---|---|---|
| 401 | 设置了 API 密钥 | 发送 `Authorization: Bearer <key>` |
| 404 `model_not_found` | 未知的模型或别名 | 使用 `GET /v1/models` 返回的名称 |
| 415 | 请求体未以 JSON 格式发送 | 添加 `Content-Type: application/json` |
| 421 | 请求发往了其他主机名 | 使用 `http://127.0.0.1:8765` 或 `http://localhost:8765` |
| 503 `worker_unavailable` | 模型运行时未在运行 | 打开 Noelle，启动或重启运行时 |

## MCP：“Noelle 的 API 服务器未在运行”

在 Noelle 的 **API** 页面上启动服务器；MCP 工具 `chat`、`embed` 和知识库工具都依赖它。
