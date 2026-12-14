---
title: Laboratorium Evaluasi
nav: Laboratorium Evaluasi
description: Bandingkan model lokal pada dataset bawaan atau buatan sendiri, simpan riwayat yang dapat direproduksi, dan jadikan akurasi serta kecepatan sebagai syarat lolos CI.
section: Using Noelle
order: 12
slug: evaluation
---

Laboratorium Evaluasi menjawab pertanyaan *model mana yang terbaik untuk pekerjaan saya?* dengan angka dari mesin Anda sendiri.

## Menjalankan evaluasi

1. Buka **Evaluasi** dan centang model yang ingin dibandingkan (model teks yang sudah diunduh dan build lokal).
2. Pilih dataset, atau klik ikon unggah untuk mengimpor dataset Anda sendiri.
3. Biarkan **temperatur 0** agar jawaban dapat diulang, lalu klik **Jalankan evaluasi**.

Model dijalankan satu per satu di GPU, masing-masing dimuat sekali. Jika semuanya tidak muat di memori sekaligus, Noelle
melepaskan setiap model sebelum memuat model berikutnya. Papan peringkat terisi secara langsung; klik sebuah model untuk melihat
setiap kasus beserta keluaran, skor, dan waktunya.

## Dataset bawaan

| Dataset | Yang diperiksa |
|---|---|
| `reasoning-math` | Soal cerita aritmetika singkat (jawaban berupa angka) |
| `json-output` | JSON valid dengan key, tipe, dan nilai yang benar |
| `instruction-following` | Aturan format: satu kata, huruf kapital semua, daftar, rentang angka |
| `sentiment` | Klasifikasi positif / negatif / netral |
| `coding-python` | Fungsi Python kecil, diperiksa secara statis — kode yang dihasilkan tidak pernah dijalankan |
| `indonesian-qa` | Pengetahuan umum dalam bahasa Indonesia |
| `translation-en-id` | Terjemahan bahasa Inggris → bahasa Indonesia |
| `chat-latency` | Prompt sehari-hari, hanya mengukur waktu |

## Dataset Anda sendiri

Dataset adalah file JSONL: baris pertama opsional yang mendeskripsikan dataset, lalu satu kasus per baris.

```json
{"_dataset": {"name": "support", "title": "Support tickets", "description": "Routing questions"}}
{"id": "t1", "prompt": "Customer: my card was charged twice. Which team? Answer billing, tech or sales.", "expected": "billing", "scorer": "choice", "choices": ["billing", "tech", "sales"]}
{"id": "t2", "prompt": "What is 12 x 8? Answer with just the number.", "expected": 96, "scorer": "numeric"}
```

| Scorer | Lolos jika |
|---|---|
| `exact` | Jawaban sama dengan `expected` (huruf besar-kecil dan tanda baca diabaikan) |
| `contains` / `contains_all` | Salah satu / semua frasa `expected` muncul |
| `regex` | Setiap pola dalam `expected` cocok dan tidak ada pola dalam `forbid` yang cocok |
| `numeric` | Angka terakhir dalam jawaban sama dengan `expected` (`tolerance` opsional) |
| `choice` | Pilihan pertama dari `choices` yang disebutkan adalah `expected` |
| `json` | Jawaban berupa JSON dan lolos pemeriksaan `required`, `types`, `equals`, `patterns`, `items`, atau `value` |
| `none` | Tidak dinilai — hanya mengukur waktu |

Kasus juga dapat memakai `messages` sebagai pengganti `prompt`, prompt `system`, `tags`, dan `max_new_tokens` miliknya sendiri.

## Riwayat dan matriks performa

Setiap proses disimpan sebagai **eksperimen** beserta sidik jari dataset, pengaturan generasi, perangkat keras, dan revisi persis
setiap model. Buka proses lama dari **Riwayat** dan ekspor sebagai JSON atau Markdown. **Matriks performa**
menggabungkan semua proses yang sudah selesai: median kecepatan, waktu ke token pertama, memori puncak, dan akurasi per
model, build, dan perangkat. Proses dari Bandingkan juga muncul di riwayat.

## Bandingkan

Untuk melihat sekilas tanpa dataset, **Bandingkan** menjalankan satu prompt pada hingga empat model secara berdampingan dan
menampilkan waktu ke token pertama, token per detik, memori puncak, dan waktu muat.

## Dari command line dan di CI

```bash
noelle eval --list-datasets
noelle eval -m HuggingFaceTB/SmolLM2-360M-Instruct -d builtin:sentiment -d ./support.jsonl \
    -t "accuracy>=0.7" -t "tok_s>=20" --json results.json --markdown report.md
noelle eval --recipe nightly.yaml --baseline last-week.json --max-regression 0.1
```

`noelle eval` keluar dengan kode **1** saat ambang batas atau perbandingan dengan baseline gagal, sehingga perintah ini dapat
menjadi gerbang di pipeline CI. Sebuah resep menggabungkan seluruh proses:

```yaml
name: nightly
models: [HuggingFaceTB/SmolLM2-360M-Instruct, local/SmolLM2-360M-Instruct-mlx-4bit]
datasets: [builtin:instruction-following, ./support.jsonl]
params: {max_new_tokens: 256, temperature: 0}
thresholds: [accuracy>=0.7, tok_s>=25]
```
