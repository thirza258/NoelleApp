---
title: Baris perintah
nav: Baris perintah
description: Referensi perintah noelle — analyze, run, eval, mcp, download, env, dan lainnya.
section: Developers
order: 22
slug: cli
---

Program `noelle` yang sama yang membuka aplikasi juga memiliki perintah untuk skrip dan CI. Setelah memasang paket Linux,
program ini sudah ada di path Anda; di macOS gunakan `/Applications/Noelle.app/Contents/MacOS/Noelle`, dan di Windows gunakan
`Noelle.exe` di folder instalasi Anda. Jika menjalankan dari kode sumber, gunakan `python -m noelle`.

| Perintah | Fungsi |
|---|---|
| `noelle` | Membuka aplikasi |
| `noelle setup` | Membuka asisten penyiapan |
| `noelle analyze REPO` | Skor kompatibilitas, opsi jalankan, dan rekomendasi untuk mesin ini |
| `noelle run -m MODEL "prompt"` | Mengirim satu prompt ke model lokal dan menampilkan jawabannya secara streaming |
| `noelle eval …` | Menjalankan Laboratorium Evaluasi dari terminal |
| `noelle mcp` | Server Model Context Protocol melalui stdio |
| `noelle download REPO` | Unduhan terverifikasi yang dapat dilanjutkan ke cache Hugging Face |
| `noelle env …` | Mengelola lingkungan runtime terpisah |
| `noelle server` | Server API secara mandiri (biasanya dijalankan dari aplikasi) |

## noelle analyze

```bash
noelle analyze Qwen/Qwen2.5-7B-Instruct
noelle analyze Qwen/Qwen2.5-7B-Instruct --profile low_memory --json
```

Profil: `balanced`, `quality`, `fast`, `low_memory`, `max_context`.

## noelle run

```bash
noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct "Explain KV caching in two sentences." --metrics
cat notes.txt | noelle run -m HuggingFaceTB/SmolLM2-360M-Instruct --system "Summarise the text."
```

Opsi: `--system`, `--precision`, `--device`, `--max-new-tokens`, `--temperature`, `--metrics` (mencetak waktu ke token
pertama dan kecepatan ke stderr).

## noelle eval

```bash
noelle eval --list-datasets
noelle eval -m MODEL [-m MODEL …] -d builtin:NAME|FILE.jsonl [-d …] \
    [-t "accuracy>=0.8"] [-t "tok_s>=20"] [-t "ttft_ms<=1000"] \
    [--baseline previous.json --max-regression 0.1] \
    [--json results.json] [--markdown report.md] [--recipe recipe.yaml] [--no-save]
```

Kode keluar: **0** semua pemeriksaan lolos, **1** ambang batas atau pemeriksaan baseline gagal, **2** terjadi error. Metrik
untuk ambang batas: `accuracy`, `score`, `tok_s`, `ttft_ms`, `ttft_ms_p95`, `latency_ms`, `errors`. Lihat
[Laboratorium Evaluasi](docs:evaluation) untuk format dataset dan resep.

## noelle mcp

```bash
noelle mcp                  # serve MCP on stdin/stdout
noelle mcp --print-config   # JSON to paste into an MCP client
noelle mcp --api-url http://127.0.0.1:9000
```

Lihat [Server MCP](docs:mcp).

## noelle download

```bash
noelle download HuggingFaceTB/SmolLM2-360M-Instruct
noelle download bartowski/Qwen2.5-7B-Instruct-GGUF --include "*Q4_K_M.gguf"
```

Opsi: `--revision`, `--include` / `--exclude` (pola), `--local-dir`, `--max-workers`, `--retries`,
`--dry-run`. File diverifikasi dengan checksum yang dipublikasikan.

## noelle env

```bash
noelle env create lab --profile base --profile rag
noelle env list
noelle env verify lab
noelle env export lab -o noelle-env.yaml
noelle env import noelle-env.yaml --name lab-copy
noelle env remove lab
```

Profil: `base`, `diffusion`, `rag`, `server`, `peft`, `mlx`, `cuda-quant`, `gguf`.
