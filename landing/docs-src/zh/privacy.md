---
title: 隐私与安全
nav: 隐私与安全
description: Noelle 如何保证 100% 本地处理、零遥测、安全的凭据存储和网络透明。
section: Reference
order: 30
slug: privacy
---

**生效日期**：2026 年 11 月 1 日 &bull; **版本**：1.1  
**项目**：Noelle（[noelle.nevatal.id](https://noelle.nevatal.id)）&bull; **生态系统**：[nevatal.id](https://nevatal.id)

Noelle 建立在**本地数据主权**原则之上：你的提示词、文档、嵌入和生成的回答**永远不会离开你的电脑**。

---

## 1. 本地数据边界与主权保证

Noelle 是一个 100% 本地运行的桌面模型实验室和推理网关。与那些通过互联网传输你的敏感数据的云端 AI 平台和软件即服务（SaaS）提供商不同：

- **本地推理**：所有模型生成、摘要和聊天补全都使用隔离的原生运行时（例如 llama.cpp 和本地后端），直接在你的本地硬件（CPU/GPU）上执行。
- **本地知识与文档**：你为 RAG（检索增强生成）建立索引的任何文件、PDF、笔记或代码库，都会被分块并嵌入到存储在你自己磁盘上的本地向量索引中。
- **零提示词泄露**：除非你主动配置了外部远程提供商，否则任何提示词、文档片段、聊天记录或评估指标都不会被发送给外部云端 AI 提供商（例如 OpenAI、Anthropic 或 OpenRouter）。
- **零遥测与零跟踪**：Noelle **不包含任何遥测**，没有分析跟踪器，没有广告像素，也不需要账号。此外，Noelle 会明确禁用第三方 Python 库中的后台遥测（例如 Hugging Face Hub 遥测）。

---

## 2. 哪些内容会通过网络传输

Noelle 仅在执行你明确发起的操作时才与外部网络通信：

| 操作 | 目标 | 发送的数据 | 安全与验证 |
|---|---|---|---|
| **浏览 Discover 页面** | `huggingface.co` | 模型搜索关键词和元数据请求 | 加密 HTTPS；匿名请求 |
| **下载模型** | `huggingface.co` | 获取模型权重文件的标准 GET 请求 | HTTPS；根据已公布的 SHA256 校验和进行验证 |
| **受限 / 限制访问的模型** | `huggingface.co` | 你个人的 Hugging Face 用户访问 token | 仅在获得授权时通过 HTTPS 安全传输 |
| **可选组件** | `github.com` | 获取官方 llama.cpp 发布版本的 GET 请求 | 明确征求用户同意；在执行前验证校验和 |
| **聊天中的网页搜索（可选）** | 用户配置的 SearXNG | 搜索查询字符串 | 仅发送到你私有的自托管 SearXNG 端点 |

**不存在任何自动或未经请求的后台下载**。可选工具和运行时更新始终会显示其文件大小、来源仓库、目标路径和 SHA256 校验和，并需要你手动确认。

---

## 3. 运行时与进程隔离

模型在一个专用的、隔离的子进程中运行，与主用户界面相互独立：

- **强制离线模式**：运行时进程启动时会启用 Hugging Face 离线模式（`HF_HUB_OFFLINE=1`），确保它在推理期间无法建立未经授权的出站连接。
- **Token 隔离**：运行时进程**永远不会收到你的 Hugging Face API token** 或系统凭据。
- **本地进程间通信**：桌面应用与工作进程服务之间的通信仅限于 localhost，并使用一个临时的、以密码学方式随机生成的会话级 token。

---

## 4. 凭据与密钥管理

- **操作系统凭据保管库**：你的 Hugging Face 用户访问 token 和可选的 API 密钥只存储在操作系统原生的安全凭据存储中：
  - **macOS**：钥匙串服务（Keychain Services）
  - **Windows**：Windows 凭据管理器
  - **Linux**：Secret Service API（Freedesktop Secret Service / Keyring）
- **无明文泄露**：凭据永远不会写入纯文本配置文件、调试日志或崩溃转储。

---

## 5. 本地 API 安全与 DNS 重绑定防护

Noelle 包含一个兼容 OpenAI 的本地 HTTP 服务器，用于开发者集成（CLI、MCP 和外部编程代理）：

- **仅绑定 localhost**：严格绑定到回环接口（`127.0.0.1` 和 `::1`）。
- **Host 请求头验证**：拒绝 `Host` 请求头与 `127.0.0.1`、`localhost` 或 `[::1]` 不匹配的任何 HTTP 请求，从而抵御恶意网站发起的 DNS 重绑定攻击。
- **强制 Content-Type**：端点严格要求 `Content-Type: application/json` 请求头，以防止跨源表单提交。
- **可选的 API 密钥认证**：可以配置一个可选的本地 bearer token，以限制本地系统上其他无特权程序对 API 的访问。

---

## 6. 模型代码执行保护措施

Hugging Face 上的某些模型仓库会分发自定义的 Python 执行脚本（`trust_remote_code=True`）。Noelle 默认阻止自动执行任意仓库代码：

- 远程代码执行会被隔离，直到你明确审查并授予权限。
- 权限可以仅授予一次、按仓库记住，或按发布者允许。参见[模型与构建](docs:models#repositories-that-run-their-own-code)。

---

## 7. 网站、Cookie 与服务器日志（首页与文档）

访问 Noelle 网站（[noelle.nevatal.id](https://noelle.nevatal.id)）时：

- **无 Cookie 或跟踪器**：我们不使用广告 Cookie、第三方分析工具（如 Google Analytics）或跨站跟踪信标。
- **本地存储**：网站仅使用浏览器的 `localStorage` 来保存你的主题偏好（`light` 或 `dark`）。
- **服务器访问日志**：我们自托管的 Nginx Web 服务器会记录标准的临时连接日志（IP 地址、用户代理、请求时间戳），仅用于缓解 DDoS 攻击、缓存和性能诊断。这些日志永远不会与个人身份信息合并，也不会与第三方共享。

---

## 8. 数据保留、可移植性与用户权利

由于所有数据都保存在你的本地硬件上，你对自己的资产拥有 100% 的控制权：

- **模型权重与缓存**：你可以直接通过应用中的存储标签页，或删除 `~/.cache/noelle/`，来清除已下载的模型或单个量化版本。
- **聊天历史与评估**：基准测试运行和对话会话可以随时清除，或以标准格式导出。
- **凭据移除**：你可以通过设置助手或操作系统的凭据管理器，立即撤销或清除已保存的 Hugging Face token。

---

## 9. 联系与咨询

Noelle 是 **[nevatal.id](https://nevatal.id)** 生态系统中基于 MIT 许可证发布的开源项目。另请参阅我们的[服务条款](docs:terms)。

如有隐私方面的咨询、安全漏洞披露，或关于本部署的问题，请直接通过以下方式联系我们：  
📧 **[nevatalapp@gmail.com](mailto:nevatalapp@gmail.com)**
