---
title: MCP サーバー
nav: MCP サーバー
description: Model Context Protocol を通じて、Claude Code、Cursor などのエージェントからローカルモデル、ナレッジベース、Hugging Face 検索を使えるようにします。
section: Developers
order: 21
slug: mcp
---

`noelle mcp` は [Model Context Protocol](https://modelcontextprotocol.io) サーバーを起動し、Claude Code や Cursor などのコーディングエージェントが Noelle をツールセットとして使えるようにします。

## セットアップ

**Claude Code：**

```bash
claude mcp add noelle -- noelle mcp
```

**その他のクライアント（Cursor、Claude Desktop など）：** `noelle mcp --print-config` を実行し、出力された JSON をクライアントの MCP 設定に貼り付けます。この JSON には、お使いのインストール環境に合ったコマンドが含まれています。例：

```json
{
  "mcpServers": {
    "noelle": { "command": "/Applications/Noelle.app/Contents/MacOS/Noelle", "args": ["mcp"] }
  }
}
```

Linux パッケージをインストールすると、`noelle` コマンドにパスが通ります。macOS では `/Applications/Noelle.app/Contents/MacOS/Noelle` を、Windows ではインストールフォルダ内の `Noelle.exe` を使用します。

## ツール

| ツール | 機能 |
|---|---|
| `hardware_info` | アクセラレーター、使用可能なメモリ、メモリ帯域幅、インストール済みのエンジン |
| `list_local_models` | Noelle でダウンロードまたはビルドしたモデル |
| `search_models` | このマシンへの適合スコア付きの Hugging Face 検索 |
| `inspect_model` | Analysis タブの全情報：実行オプション、推奨、コンテキスト、速度 |
| `chat` | ローカルモデルによるチャット補完（`"model": "auto"` を指定すると Noelle がモデルを選びます） |
| `embed` | ローカルの埋め込みモデルによる埋め込みベクトル |
| `list_knowledge_bases`、`query_knowledge_base` | ナレッジベースを検索 |

`chat`、`embed`、ナレッジ関連のツールは[ローカル API](docs:api) を経由するため、先に API ページで**サーバーを起動**してください。API キーを設定している場合、MCP サーバーは Noelle の設定からキーを読み取ります。

## プライバシー

MCP サーバーは、このコンピューター上の API サーバーとのみ通信し（それ以外のアドレスはすべて拒否します）、プロンプトや API キーをログに記録することはありません。これらのツールの範囲外で、何かをダウンロード、削除、実行することはできません。
