---
title: 安装 Noelle
nav: 安装
description: 在 macOS、Windows 或 Linux 上安装 Noelle，运行设置助手并添加 Hugging Face token。
section: Get started
order: 2
slug: install
---

Noelle 为每个平台提供常规的安装程序。从[下载页面](download:)获取最新版本——它会为你的系统选择正确的文件——或者在 [SourceForge 项目页面](https://sourceforge.net/projects/noelleapp/)上浏览[所有安装程序和旧版本](files:)。

## 系统要求

| | 最低配置 | 推荐配置 |
|---|---|---|
| **macOS** | 搭载 Apple Silicon（M1 或更新）的 macOS 13 | 16 GB 统一内存 |
| **Windows** | Windows 10 或 11，64 位 | 8 GB 以上显存的 NVIDIA GPU |
| **Linux** | Ubuntu 22.04 / Debian 12，64 位 | 8 GB 以上显存的 NVIDIA GPU |
| **内存** | 8 GB（小型模型） | 16 GB 可以以 4-bit 运行 70 亿参数模型 |
| **磁盘** | 10 GB 可用空间 | 如果要保留多个模型，需 50 GB 以上 |

GPU 是可选的。没有 GPU 时，Noelle 会在 CPU 上运行较小的模型，并提前告诉你哪些模型会很慢。

## macOS

1. 打开 `Noelle-1.1.1-macos-arm64.pkg` 并按步骤操作。如果你没有管理员密码，请选择**仅为我安装**。
2. 或者打开 `.dmg`，将 **Noelle** 拖入**应用程序**。
3. 首次打开 Noelle 时，macOS 可能会提示无法验证开发者。打开**系统设置 › 隐私与安全性**，向下滚动并点击**仍要打开**。

## Windows

1. 运行 `Noelle-1.1.1-windows-x64-setup.exe`。
2. 如果 SmartScreen 显示“Windows 已保护你的电脑”，点击**更多信息 › 仍要运行**。
3. 安装向导允许你粘贴 Hugging Face token（可选），并会创建“开始”菜单快捷方式。

## Linux

```bash
sudo apt install ./noelle_1.1.1_amd64.deb
```

然后从应用菜单中打开 **Noelle AI Studio**。`.tar.gz` 压缩包是便携版替代方案：解压后运行 `Noelle/Noelle` 即可。

## 设置助手

首次启动时，设置助手会带你完成三个步骤。你可以随时从**设置 › 关于**或使用 `noelle setup` 再次运行它。

1. **Hugging Face token**（可选）——仅在使用受限模型（例如某些 Llama 版本）时需要。它保存在你的系统钥匙串中（macOS 上为钥匙串，Windows 上为凭据管理器，Linux 上为 Secret Service），绝不写入文件。
2. **硬件检查**——你的 GPU 和内存能运行哪些模型。
3. **可选下载**——用于 GGUF 模型的 llama.cpp 工具，以及一个小型入门聊天模型。除非你勾选，否则不会下载任何内容。

## 卸载

- **macOS**：从“应用程序”（或 `~/Applications`）中删除 **Noelle**。
- **Windows**：**设置 › 应用 › 安装的应用 › Noelle › 卸载**。
- **Linux**：`sudo apt remove noelle`。

你的设置、实验和知识库位于 `~/.noelle`，下载的模型位于共享的 Hugging Face 缓存（`~/.cache/huggingface`）中。如果想删除所有内容，也请删除这些文件夹——参见[存储](docs:storage)。

## 从源代码运行

```bash
git clone https://github.com/thirza258/NoelleApp
cd NoelleApp
python3 -m venv .venv
.venv/bin/pip install -e ".[all]"
.venv/bin/python -m noelle
```

需要 Python 3.11 或更高版本。在 NVIDIA 系统上，请先安装 PyTorch 的 CUDA 版本。
