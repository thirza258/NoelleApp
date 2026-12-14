---
title: Noelle 文档
nav: 概览
description: 了解如何安装 Noelle、在本地查找并运行开源 AI 模型、用你自己的任务评估模型，以及在你的应用中使用它们。
section: Get started
order: 1
slug: ""
---

Noelle 是一款适用于 macOS、Windows 和 Linux 的免费桌面应用，可以**在你自己的电脑上**运行来自 Hugging Face Hub 的开源 AI 模型。它帮你挑选适合你硬件的模型、运行模型、衡量模型在你的任务上表现如何，并在其他应用中使用它们——全程无需把你的数据发送到任何地方。

<div class="doc-cards">
  <a href="docs:install"><b>安装 Noelle</b><span>适用于 macOS、Windows 和 Linux 的安装程序，以及设置助手。</span></a>
  <a href="docs:quickstart"><b>快速开始</b><span>从下载到第一次对话，只需几分钟。</span></a>
  <a href="docs:mission"><b>Mission 模式</b><span>描述一个目标，让 Noelle 提出并搭建技术栈。</span></a>
  <a href="docs:models"><b>模型与构建</b><span>兼容性评分、运行选项、配置文件和 4-bit 构建。</span></a>
  <a href="docs:evaluation"><b>评估实验室</b><span>在数据集上比较模型，并保存每次运行的历史记录。</span></a>
  <a href="docs:knowledge"><b>知识库</b><span>与你的文档对话，并衡量检索质量。</span></a>
  <a href="docs:api"><b>本地 API</b><span>兼容 OpenAI 的端点、别名和自动路由。</span></a>
  <a href="docs:mcp"><b>MCP 服务器</b><span>让 Claude Code、Cursor 等代理使用你的本地模型。</span></a>
</div>

## Noelle 的结构

| 页面 | 你可以在这里做什么 |
|---|---|
| **Discover** | 浏览 Hugging Face 目录。每个模型都会显示针对你电脑的 0–100 评分。 |
| **Mission** | 描述你想构建的东西；Noelle 会推荐模型并逐步完成设置。 |
| **工作区** | 一次处理一个模型：分析、下载、运行时设置，以及适合该模型类型的 Playground。 |
| **知识库** | 用你的文档构建知识库，进行搜索和检索评估。 |
| **评估** | 在多个模型上运行数据集；查看历史记录和性能矩阵。 |
| **比较** | 一个提示词，最多四个模型并排比较。 |
| **存储** | 磁盘占用、存储顾问和清理工具。 |
| **API** | 兼容 OpenAI 的本地服务器、别名和可直接复制的代码片段。 |

## 各部分在哪里运行

Noelle 由两部分组成。你看到的**应用**负责浏览、下载和设置。**模型运行时**是一个独立进程，负责加载模型和生成回答。运行时可离线工作，永远不会收到你的 Hugging Face token；如果某个模型耗尽了内存，只有运行时会重启——应用会保留你的工作。

> 刚接触本地 AI？从[快速开始](docs:quickstart)入手吧。它会在几分钟内带你运行第一个模型。
