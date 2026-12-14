---
title: 評価ラボ
nav: 評価ラボ
description: 組み込みまたは独自のデータセットでローカルモデルを比較し、再現可能な履歴を残し、精度と速度の基準で CI をゲートします。
section: Using Noelle
order: 12
slug: evaluation
---

評価ラボは、*自分の作業に最適なモデルはどれか？* という問いに、あなた自身のマシンで計測した数値で答えます。

## 評価を実行する

1. **評価**を開き、比較するモデル（ダウンロード済みのテキストモデルとローカルビルド）にチェックを入れます。
2. データセットを選ぶか、アップロードアイコンをクリックして独自のデータセットをインポートします。
3. 再現性のある回答を得るために **温度 0** のままにして、**評価を実行**をクリックします。

モデルは GPU 上で 1 つずつ順番に実行され、それぞれ 1 回だけ読み込まれます。すべてのモデルが同時にメモリに収まらない場合、Noelle は次のモデルを読み込む前に各モデルをアンロードします。リーダーボードはリアルタイムで更新されます。モデルをクリックすると、各ケースの出力、スコア、所要時間を確認できます。

## 組み込みデータセット

| データセット | チェック内容 |
|---|---|
| `reasoning-math` | 短い算数の文章題（数値で回答） |
| `json-output` | 正しいキー、型、値を持つ有効な JSON |
| `instruction-following` | 書式のルール：1 単語のみ、すべて大文字、リスト、数値の範囲 |
| `sentiment` | ポジティブ / ネガティブ / ニュートラルの分類 |
| `coding-python` | 小さな Python 関数。静的にチェックされ、生成されたコードが実行されることはありません |
| `indonesian-qa` | インドネシア語による一般知識の質問 |
| `translation-en-id` | 英語 → インドネシア語の翻訳 |
| `chat-latency` | 日常的なプロンプト（所要時間のみ計測） |

## 独自のデータセット

データセットは JSONL ファイルです。最初の行に任意でデータセットの説明を書き、その後に 1 行に 1 ケースずつ記述します。

```json
{"_dataset": {"name": "support", "title": "Support tickets", "description": "Routing questions"}}
{"id": "t1", "prompt": "Customer: my card was charged twice. Which team? Answer billing, tech or sales.", "expected": "billing", "scorer": "choice", "choices": ["billing", "tech", "sales"]}
{"id": "t2", "prompt": "What is 12 x 8? Answer with just the number.", "expected": 96, "scorer": "numeric"}
```

| スコアラー | 合格条件 |
|---|---|
| `exact` | 回答が `expected` と一致する（大文字・小文字と句読点は無視） |
| `contains` / `contains_all` | `expected` のフレーズのいずれか / すべてが含まれる |
| `regex` | `expected` のすべてのパターンに一致し、`forbid` のパターンにはどれも一致しない |
| `numeric` | 回答に含まれる最後の数値が `expected` と等しい（`tolerance` は任意） |
| `choice` | `choices` のうち最初に言及されたものが `expected` である |
| `json` | 回答が JSON であり、`required`、`types`、`equals`、`patterns`、`items`、`value` のチェックに合格する |
| `none` | 採点なし（所要時間のみ） |

各ケースでは、`prompt` の代わりに `messages` を使ったり、`system` プロンプト、`tags`、ケースごとの `max_new_tokens` を指定したりすることもできます。

## 履歴とパフォーマンスマトリックス

すべての実行は、データセットのフィンガープリント、生成設定、ハードウェア、各モデルの正確なリビジョンとともに**実験**として保存されます。過去の実行は**履歴**から開き、JSON または Markdown としてエクスポートできます。**パフォーマンスマトリックス**は完了したすべての実行を集計し、モデル、ビルド、デバイスごとに速度の中央値、最初のトークンまでの時間、ピークメモリ、精度を表示します。比較での実行も履歴に表示されます。

## 比較

データセットを使わずに手早く確認したい場合は、**比較**で 1 つのプロンプトを最大 4 つのモデルで並べて実行し、最初のトークンまでの時間、1 秒あたりのトークン数、ピークメモリ、読み込み時間を確認できます。

## コマンドラインと CI での利用

```bash
noelle eval --list-datasets
noelle eval -m HuggingFaceTB/SmolLM2-360M-Instruct -d builtin:sentiment -d ./support.jsonl \
    -t "accuracy>=0.7" -t "tok_s>=20" --json results.json --markdown report.md
noelle eval --recipe nightly.yaml --baseline last-week.json --max-regression 0.1
```

`noelle eval` は、しきい値またはベースラインとの比較のチェックに失敗すると終了コード **1** を返すため、CI パイプラインのゲートとして使えます。レシピには、実行全体の設定をまとめて記述できます。

```yaml
name: nightly
models: [HuggingFaceTB/SmolLM2-360M-Instruct, local/SmolLM2-360M-Instruct-mlx-4bit]
datasets: [builtin:instruction-following, ./support.jsonl]
params: {max_new_tokens: 256, temperature: 0}
thresholds: [accuracy>=0.7, tok_s>=25]
```
