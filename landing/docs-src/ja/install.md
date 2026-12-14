---
title: Noelle のインストール
nav: インストール
description: macOS、Windows、Linux に Noelle をインストールし、セットアップアシスタントを実行して Hugging Face トークンを追加します。
section: Get started
order: 2
slug: install
---

Noelle は、各プラットフォーム向けの通常のインストーラーとして提供されています。最新版は[ダウンロードページ](download:)から入手できます（お使いのシステムに合ったファイルが自動的に選ばれます）。[すべてのインストーラーと過去のバージョン](files:)は、[SourceForge プロジェクトページ](https://sourceforge.net/projects/noelleapp/)でも閲覧できます。

## システム要件

| | 最小 | 推奨 |
|---|---|---|
| **macOS** | Apple Silicon（M1 以降）搭載の macOS 13 | 16 GB のユニファイドメモリ |
| **Windows** | Windows 10 または 11（64-bit） | 8 GB 以上の VRAM を搭載した NVIDIA GPU |
| **Linux** | Ubuntu 22.04 / Debian 12（64-bit） | 8 GB 以上の VRAM を搭載した NVIDIA GPU |
| **メモリ** | 8 GB（小規模モデル） | 16 GB あれば 70 億パラメータのモデルを 4-bit で実行できます |
| **ディスク** | 10 GB の空き容量 | 複数のモデルを保持する場合は 50 GB 以上 |

GPU はオプションです。GPU がない場合、Noelle は小さめのモデルを CPU で実行し、どのモデルが遅くなるかを事前に知らせます。

## macOS

1. `Noelle-1.1.1-macos-arm64.pkg` を開き、手順に従います。管理者パスワードがない場合は**自分専用にインストール**を選択してください。
2. または `.dmg` を開き、**Noelle** を**アプリケーション**フォルダにドラッグします。
3. Noelle を初めて開くと、macOS が開発元を検証できないと表示することがあります。**システム設定 › プライバシーとセキュリティ**を開き、下にスクロールして**このまま開く**をクリックしてください。

## Windows

1. `Noelle-1.1.1-windows-x64-setup.exe` を実行します。
2. SmartScreen に「Windows によって PC が保護されました」と表示された場合は、**詳細情報 › 実行**をクリックします。
3. ウィザードでは Hugging Face トークン（任意）を貼り付けることができ、スタートメニューにショートカットが作成されます。

## Linux

```bash
sudo apt install ./noelle_1.1.1_amd64.deb
```

インストール後、アプリメニューから **Noelle AI Studio** を開きます。`.tar.gz` アーカイブはポータブル版として使えます。展開して `Noelle/Noelle` を実行してください。

## セットアップアシスタント

初回起動時に、セットアップアシスタントが 3 つのステップを案内します。**設定 › バージョン情報**から、または `noelle setup` でいつでも再実行できます。

1. **Hugging Face トークン**（任意）— 一部の Llama リリースなど、ゲート付きモデルにのみ必要です。トークンはシステムのキーチェーン（macOS ではキーチェーン、Windows では資格情報マネージャー、Linux では Secret Service）に保存され、ファイルに保存されることはありません。
2. **ハードウェアチェック** — お使いの GPU とメモリで何を実行できるかを確認します。
3. **オプションのダウンロード** — GGUF モデル用の llama.cpp ツールと、小さなスターター用チャットモデルです。チェックを入れない限り、何もダウンロードされません。

## アンインストール

- **macOS：** アプリケーションフォルダ（または `~/Applications`）から **Noelle** を削除します。
- **Windows：** **設定 › アプリ › インストールされているアプリ › Noelle › アンインストール**を選択します。
- **Linux：** `sudo apt remove noelle` を実行します。

設定、実験、ナレッジベースは `~/.noelle` に、ダウンロードしたモデルは共有の Hugging Face キャッシュ（`~/.cache/huggingface`）に保存されています。すべてを削除したい場合は、これらのフォルダも削除してください。詳しくは[ストレージ](docs:storage)を参照してください。

## ソースから実行する

```bash
git clone https://github.com/thirza258/NoelleApp
cd NoelleApp
python3 -m venv .venv
.venv/bin/pip install -e ".[all]"
.venv/bin/python -m noelle
```

Python 3.11 以降が必要です。NVIDIA 環境では、先に CUDA 版の PyTorch をインストールしてください。
