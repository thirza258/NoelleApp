---
title: コマンドライン
nav: コマンドライン
description: noelle コマンドのリファレンス — analyze、run、eval、mcp、download、env など。
section: Developers
order: 22
slug: cli
---

アプリを開くのと同じ `noelle` プログラムには、スクリプトや CI 向けのコマンドも用意されています。Linux パッケージをインストールするとパスが通ります。macOS では `/Applications/Noelle.app/Contents/MacOS/Noelle` を、Windows ではインストールフォルダ内の `Noelle.exe` を使用します。ソースから実行する場合は `python -m noelle` を使用します。

| コマンド | 用途 |
|---|---|
| `noelle` | アプリを開く |
| `noelle setup` | セットアップアシスタントを開く |
| `noelle analyze REPO` | このマシン向けの互換性スコア、実行オプション、推奨を表示 |
| `noelle run -m MODEL "prompt"` | ローカルモデルにプロンプトを 1 つ送信し、回答をストリーミング表示 |
| `noelle eval …` | ターミナルから評価ラボを実行 |
| `noelle mcp` | stdio で動作する Model Context Protocol サーバー |
| `noelle download REPO` | Hugging Face キャッシュへの、検証付きで再開可能なダウンロード |
| `noelle env …` | 独立したランタイム環境を管理 |
| `noelle server` | API サーバーを単体で起動（通常はアプリから起動） |

## noelle analyze

```bash
noelle analyze Qwen/Qwen2.5-7B-Instruct
noelle analyze Qwen/Qwen2.5-7B-Instruct --profile low_memory --json
```

プロファイル：`balanced`、`quality`、`fast`、`low_memory`、`max_context`。

## noelle run

```bash
noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct "Explain KV caching in two sentences." --metrics
cat notes.txt | noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct --system "Summarise the text."
```

オプション：`--system`、`--precision`、`--device`、`--max-new-tokens`、`--temperature`、`--metrics`（最初のトークンまでの時間と速度を stderr に出力）。

## noelle eval

```bash
noelle eval --list-datasets
noelle eval -m MODEL [-m MODEL …] -d builtin:NAME|FILE.jsonl [-d …] \
    [-t "accuracy>=0.8"] [-t "tok_s>=20"] [-t "ttft_ms<=1000"] \
    [--baseline previous.json --max-regression 0.1] \
    [--json results.json] [--markdown report.md] [--recipe recipe.yaml] [--no-save]
```

終了コード：**0** すべてのチェックに合格、**1** しきい値またはベースラインのチェックに失敗、**2** エラー。しきい値に使える指標：`accuracy`、`score`、`tok_s`、`ttft_ms`、`ttft_ms_p95`、`latency_ms`、`errors`。データセットとレシピの形式については、[評価ラボ](docs:evaluation)を参照してください。

## noelle mcp

```bash
noelle mcp                  # serve MCP on stdin/stdout
noelle mcp --print-config   # JSON to paste into an MCP client
noelle mcp --api-url http://127.0.0.1:9000
```

[MCP サーバー](docs:mcp)を参照してください。

## noelle download

```bash
noelle download HuggingFaceTB/SmolLM2-360M-Instruct
noelle download bartowski/Qwen2.5-7B-Instruct-GGUF --include "*Q4_K_M.gguf"
```

オプション：`--revision`、`--include` / `--exclude`（パターン）、`--local-dir`、`--max-workers`、`--retries`、`--dry-run`。ファイルは公開されているチェックサムで検証されます。

## noelle env

```bash
noelle env create lab --profile base --profile rag
noelle env list
noelle env verify lab
noelle env export lab -o noelle-env.yaml
noelle env import noelle-env.yaml --name lab-copy
noelle env remove lab
```

プロファイル：`base`、`diffusion`、`rag`、`server`、`peft`、`mlx`、`cuda-quant`、`gguf`。
