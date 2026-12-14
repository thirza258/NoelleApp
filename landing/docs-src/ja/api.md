---
title: ローカル API
nav: ローカル API
description: エイリアス、自動ルーティング、画像生成、ナレッジ検索に対応し、OpenAI 互換の任意のクライアントからローカルモデルを利用できます。
section: Developers
order: 20
slug: api
---

Noelle には **OpenAI 互換の API サーバー**が含まれており、スクリプト、アプリ、ツールからローカルモデルを利用できます。**API** ページを開き、**サーバーを起動**をクリックします。デフォルトでは `http://127.0.0.1:8765/v1` で待ち受けます。

## 簡単な例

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

API ページには、curl、Python、Cursor、Continue、LangChain 向けの、コピーしてすぐ使えるスニペットが用意されています。

## エンドポイント

| メソッド | パス | |
|---|---|---|
| GET | `/v1/models` | ダウンロード済みのモデル、エイリアス、`auto` |
| POST | `/v1/chat/completions` | チャット（Server-Sent Events によるストリーミングに対応） |
| POST | `/v1/embeddings` | ローカルの埋め込みモデルによるベクトル |
| POST | `/v1/audio/transcriptions` | アップロードしたファイルの音声認識 |
| POST | `/v1/images/generations` | テキストからの画像生成。base64（`b64_json`）で返されます |
| GET | `/v1/knowledge` | ナレッジベースの一覧 |
| POST | `/v1/knowledge/query` | ナレッジベースを検索：`{"collection", "query", "top_k"}` |
| GET | `/health` | サーバーとランタイムのステータス |

モデル名は API ページに表示される名前（通常は Hugging Face のリポジトリ ID）です。ローカルビルドはビルド名で一覧表示されます。

## エイリアス

エイリアスは、モデルを指す固定の名前です（例：`noelle-chat`、`noelle-code`）。アプリではエイリアスを使い、その背後にあるモデルはコードを変更せずに API ページで切り替えられます。レスポンスには実際に回答したモデルが示され、`x-noelle-model` ヘッダーにも含まれます。

## 自動ルーティング：`"model": "auto"`

`"model": "auto"` を指定すると、Noelle はリクエストごとにダウンロード済みのモデルを選びます。

| リクエスト | 優先順位 |
|---|---|
| コードに関するチャット | `noelle-code` エイリアス |
| その他のチャット | `noelle-chat` エイリアス、すでに読み込まれているモデル、直近に使用したテキストモデル |
| 埋め込み | `noelle-embed` エイリアス、読み込まれている埋め込みモデル、ナレッジベースの埋め込みモデル、直近に使用したもの |
| 画像 | `noelle-image` エイリアス、直近に使用した画像モデル |

`x-noelle-routed-model` ヘッダーと `x-noelle-route-reason` ヘッダーで、どのモデルがなぜ選ばれたかを確認できます。

## 画像

```bash
curl http://127.0.0.1:8765/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "auto", "prompt": "a lighthouse at dusk, watercolor", "size": "512x512", "seed": 7}'
```

`size` は `WIDTHxHEIGHT` の形式で指定し、幅と高さはいずれも 256〜2048 の範囲の 8 の倍数である必要があります。サポートされるのは `"n": 1` と `"response_format": "b64_json"` のみです。`steps` と `seed` は任意で指定できる追加パラメータです。

## セキュリティ

- サーバーはこのコンピューター（`127.0.0.1`）上でのみ待ち受けます。
- `127.0.0.1`、`localhost`、`[::1]` 宛てのリクエストにのみ応答するため、Web サイトが DNS を悪用した手口でサーバーにアクセスすることを防げます。また、JSON エンドポイントでは `Content-Type: application/json` が必須です。
- API ページで **API キー**を設定すると、このコンピューター上の他のプログラムを含むすべてのクライアントに `Authorization: Bearer <key>` を要求できます。
