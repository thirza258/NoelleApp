---
title: 评估实验室
nav: 评估实验室
description: 在内置或自定义数据集上比较本地模型，保留可复现的历史记录，并在 CI 中根据准确率和速度设置门槛。
section: Using Noelle
order: 12
slug: evaluation
---

评估实验室用来自你自己电脑的数据回答“*哪个模型最适合我的工作*？”这个问题。

## 运行评估

1. 打开**评估**，勾选要比较的模型（已下载的文本模型和本地构建）。
2. 选择一个数据集，或点击上传图标导入你自己的数据集。
3. 保持**温度为 0**，以获得可重复的回答，然后点击**运行评估**。

模型会在 GPU 上依次运行，每个模型只加载一次。如果它们无法同时装入内存，Noelle 会在加载下一个模型之前卸载当前模型。排行榜会实时更新；点击某个模型即可查看每个用例的输出、得分和耗时。

## 内置数据集

| 数据集 | 检查内容 |
|---|---|
| `reasoning-math` | 简短的算术应用题（数字答案） |
| `json-output` | 键、类型和值均正确的有效 JSON |
| `instruction-following` | 格式规则：一个词、全部大写、列表、数字范围 |
| `sentiment` | 正面 / 负面 / 中性分类 |
| `coding-python` | 小型 Python 函数，以静态方式检查——生成的代码永远不会被运行 |
| `indonesian-qa` | 印尼语常识 |
| `translation-en-id` | 英语 → 印尼语翻译 |
| `chat-latency` | 日常提示词，仅计时 |

## 你自己的数据集

数据集是一个 JSONL 文件：第一行可以是对数据集的描述（可选），之后每行一个用例。

```json
{"_dataset": {"name": "support", "title": "Support tickets", "description": "Routing questions"}}
{"id": "t1", "prompt": "Customer: my card was charged twice. Which team? Answer billing, tech or sales.", "expected": "billing", "scorer": "choice", "choices": ["billing", "tech", "sales"]}
{"id": "t2", "prompt": "What is 12 x 8? Answer with just the number.", "expected": 96, "scorer": "numeric"}
```

| 评分器 | 通过条件 |
|---|---|
| `exact` | 回答等于 `expected`（忽略大小写和标点） |
| `contains` / `contains_all` | `expected` 中的任意一个 / 全部短语出现在回答中 |
| `regex` | `expected` 中的每个模式都能匹配，且 `forbid` 中的模式都不匹配 |
| `numeric` | 回答中的最后一个数字等于 `expected`（可选 `tolerance`） |
| `choice` | 回答中最先提到的 `choices` 选项是 `expected` |
| `json` | 回答是 JSON，并通过 `required`、`types`、`equals`、`patterns`、`items` 或 `value` 检查 |
| `none` | 不评分——仅计时 |

用例也可以使用 `messages` 代替 `prompt`，还可以设置 `system` 提示词、`tags` 以及自己的 `max_new_tokens`。

## 历史记录与性能矩阵

每次运行都会保存为一个**实验**，其中包含数据集指纹、生成设置、硬件以及每个模型的确切版本。从**历史记录**中打开以往的运行，并将其导出为 JSON 或 Markdown。**性能矩阵**汇总所有已完成的运行：按模型、构建和设备列出速度中位数、首 token 时间、峰值内存和准确率。来自比较的运行也会出现在历史记录中。

## 比较

如果只想快速查看而不使用数据集，**比较**可以在最多四个模型上并排运行同一个提示词，并显示首 token 时间、每秒 token 数、峰值内存和加载时间。

## 命令行与 CI

```bash
noelle eval --list-datasets
noelle eval -m HuggingFaceTB/SmolLM2-360M-Instruct -d builtin:sentiment -d ./support.jsonl \
    -t "accuracy>=0.7" -t "tok_s>=20" --json results.json --markdown report.md
noelle eval --recipe nightly.yaml --baseline last-week.json --max-regression 0.1
```

当某个阈值或基线比较未通过时，`noelle eval` 会以代码 **1** 退出，因此可以用作 CI 流水线的门槛。配方（recipe）可以打包一次完整的运行：

```yaml
name: nightly
models: [HuggingFaceTB/SmolLM2-360M-Instruct, local/SmolLM2-360M-Instruct-mlx-4bit]
datasets: [builtin:instruction-following, ./support.jsonl]
params: {max_new_tokens: 256, temperature: 0}
thresholds: [accuracy>=0.7, tok_s>=25]
```
