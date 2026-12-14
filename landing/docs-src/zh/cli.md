---
title: 命令行
nav: 命令行
description: noelle 命令参考——analyze、run、eval、mcp、download、env 等。
section: Developers
order: 22
slug: cli
---

用于打开应用的 `noelle` 程序同样提供了用于脚本和 CI 的命令。安装 Linux 软件包后，它就会出现在你的 PATH 中；在 macOS 上请使用 `/Applications/Noelle.app/Contents/MacOS/Noelle`，在 Windows 上请使用安装文件夹中的 `Noelle.exe`。从源代码运行时，请使用 `python -m noelle`。

| 命令 | 用途 |
|---|---|
| `noelle` | 打开应用 |
| `noelle setup` | 打开设置助手 |
| `noelle analyze REPO` | 针对这台电脑的兼容性评分、运行选项和推荐 |
| `noelle run -m MODEL "prompt"` | 向本地模型发送一个提示词，并以流式输出回答 |
| `noelle eval …` | 在终端中运行评估实验室 |
| `noelle mcp` | 基于 stdio 的 Model Context Protocol 服务器 |
| `noelle download REPO` | 经过校验、可断点续传地下载到 Hugging Face 缓存 |
| `noelle env …` | 管理独立的运行时环境 |
| `noelle server` | 单独运行 API 服务器（通常从应用中启动） |

## noelle analyze

```bash
noelle analyze Qwen/Qwen2.5-7B-Instruct
noelle analyze Qwen/Qwen2.5-7B-Instruct --profile low_memory --json
```

配置文件：`balanced`、`quality`、`fast`、`low_memory`、`max_context`。

## noelle run

```bash
noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct "Explain KV caching in two sentences." --metrics
cat notes.txt | noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct --system "Summarise the text."
```

选项：`--system`、`--precision`、`--device`、`--max-new-tokens`、`--temperature`、`--metrics`（将首 token 时间和速度输出到 stderr）。

## noelle eval

```bash
noelle eval --list-datasets
noelle eval -m MODEL [-m MODEL …] -d builtin:NAME|FILE.jsonl [-d …] \
    [-t "accuracy>=0.8"] [-t "tok_s>=20"] [-t "ttft_ms<=1000"] \
    [--baseline previous.json --max-regression 0.1] \
    [--json results.json] [--markdown report.md] [--recipe recipe.yaml] [--no-save]
```

退出码：**0** 表示所有检查均通过，**1** 表示某个阈值或基线检查未通过，**2** 表示出错。可用于阈值的指标：`accuracy`、`score`、`tok_s`、`ttft_ms`、`ttft_ms_p95`、`latency_ms`、`errors`。数据集和配方的格式请参阅[评估实验室](docs:evaluation)。

## noelle mcp

```bash
noelle mcp                  # serve MCP on stdin/stdout
noelle mcp --print-config   # JSON to paste into an MCP client
noelle mcp --api-url http://127.0.0.1:9000
```

请参阅 [MCP 服务器](docs:mcp)。

## noelle download

```bash
noelle download HuggingFaceTB/SmolLM2-360M-Instruct
noelle download bartowski/Qwen2.5-7B-Instruct-GGUF --include "*Q4_K_M.gguf"
```

选项：`--revision`、`--include` / `--exclude`（匹配模式）、`--local-dir`、`--max-workers`、`--retries`、`--dry-run`。文件会根据其公布的校验和进行验证。

## noelle env

```bash
noelle env create lab --profile base --profile rag
noelle env list
noelle env verify lab
noelle env export lab -o noelle-env.yaml
noelle env import noelle-env.yaml --name lab-copy
noelle env remove lab
```

配置文件：`base`、`diffusion`、`rag`、`server`、`peft`、`mlx`、`cuda-quant`、`gguf`。
