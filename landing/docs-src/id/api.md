---
title: API Lokal
nav: API Lokal
description: Gunakan model lokal Anda dari klien apa pun yang kompatibel dengan OpenAI, lengkap dengan alias, perutean otomatis, pembuatan gambar, dan pencarian pengetahuan.
section: Developers
order: 20
slug: api
---

Noelle menyertakan **server API yang kompatibel dengan OpenAI** agar skrip, aplikasi, dan alat Anda dapat menggunakan model lokal Anda.
Buka halaman **API** dan klik **Mulai server**. Secara default, server mendengarkan di `http://127.0.0.1:8765/v1`.

## Contoh singkat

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

Halaman API menyediakan cuplikan kode siap salin untuk curl, Python, Cursor, Continue, dan LangChain.

## Endpoint

| Metode | Path | |
|---|---|---|
| GET | `/v1/models` | Model yang sudah diunduh, alias Anda, dan `auto` |
| POST | `/v1/chat/completions` | Chat, dengan streaming (Server-Sent Events) |
| POST | `/v1/embeddings` | Vektor dari model embedding lokal |
| POST | `/v1/audio/transcriptions` | Ucapan ke teks dari file yang diunggah |
| POST | `/v1/images/generations` | Teks ke gambar, dikembalikan sebagai base64 (`b64_json`) |
| GET | `/v1/knowledge` | Basis pengetahuan Anda |
| POST | `/v1/knowledge/query` | Mencari di basis pengetahuan: `{"collection", "query", "top_k"}` |
| GET | `/health` | Status server dan runtime |

Nama model adalah nama yang ditampilkan di halaman API (biasanya id repositori Hugging Face). Build lokal dicantumkan
dengan nama build-nya.

## Alias

Alias adalah nama tetap yang menunjuk ke sebuah model — misalnya `noelle-chat` atau `noelle-code`. Aplikasi Anda memakai alias
tersebut, dan Anda dapat mengganti model di baliknya dari halaman API tanpa mengubah kode apa pun. Respons melaporkan model yang
benar-benar menjawab, juga di header `x-noelle-model`.

## Perutean otomatis: `"model": "auto"`

Dengan `"model": "auto"`, Noelle memilih model yang sudah diunduh untuk setiap permintaan:

| Permintaan | Urutan prioritas |
|---|---|
| Chat yang tampak seperti kode | alias `noelle-code` |
| Chat lainnya | alias `noelle-chat`, model yang sudah dimuat, model teks yang paling baru digunakan |
| Embedding | alias `noelle-embed`, model embedding yang sedang dimuat, model embedding basis pengetahuan Anda, model yang paling baru digunakan |
| Gambar | alias `noelle-image`, model gambar yang paling baru digunakan |

Header `x-noelle-routed-model` dan `x-noelle-route-reason` memberi tahu Anda model apa yang dipilih dan alasannya.

## Gambar

```bash
curl http://127.0.0.1:8765/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "auto", "prompt": "a lighthouse at dusk, watercolor", "size": "512x512", "seed": 7}'
```

`size` harus berformat `WIDTHxHEIGHT` dengan kedua sisi berupa kelipatan 8 antara 256 dan 2048. Hanya `"n": 1` dan
`"response_format": "b64_json"` yang didukung; `steps` dan `seed` adalah parameter tambahan opsional.

## Keamanan

- Server hanya mendengarkan di komputer ini (`127.0.0.1`).
- Server hanya menjawab permintaan yang ditujukan ke `127.0.0.1`, `localhost`, atau `[::1]`, sehingga situs web tidak dapat
  menjangkaunya melalui trik DNS, dan endpoint JSON mewajibkan `Content-Type: application/json`.
- Atur **Kunci API** di halaman API untuk mewajibkan `Authorization: Bearer <key>` dari setiap klien, termasuk program lain
  di komputer ini.
