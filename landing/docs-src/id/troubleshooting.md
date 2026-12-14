---
title: Pemecahan masalah
nav: Pemecahan masalah
description: Solusi untuk masalah umum — kehabisan memori, model ber-gate, kode remote yang diblokir, alat GGUF, generasi lambat, peringatan installer, dan error API.
section: Reference
order: 31
slug: troubleshooting
---

## “Out of memory” saat memuat atau menghasilkan jawaban

Model membutuhkan lebih banyak memori daripada yang tersedia. Pilih profil **Memori rendah** atau build 4-bit di tab **Analisis**,
tutup model lain (pada kebanyakan laptop hanya satu model besar yang muat) dan keluar dari aplikasi yang boros memori. Runtime
pulih dengan sendirinya; jika runtime sempat berhenti, klik **Mulai ulang runtime** di banner.

## “The model runtime stopped unexpectedly”

Klik **Mulai ulang runtime**. **Tampilkan log** menampilkan baris terakhir yang ditulis runtime. Log berada di `~/.noelle/logs/`
(`app.log`, `worker-stderr.log`, `server-access.log`, `mcp.log`).

## Model menyatakan aksesnya dibatasi (401 atau 403)

Buka model tersebut di huggingface.co, setujui lisensinya dengan akun Anda, lalu tambahkan token Hugging Face di
**Pengaturan › Akun** (token baca sudah cukup).

## “Remote code blocked”

Repositori ini menyertakan kode Python yang berjalan saat model dimuat. Tinjau kodenya, lalu pilih **Izinkan sekali**,
**Percayai repositori**, atau **Percayai penerbit** di bilah samping Ruang Kerja. Lihat
[Model & build](docs:models#repositories-that-run-their-own-code).

## Model GGUF memerlukan llama.cpp

Noelle menawarkan untuk mengunduh alat llama.cpp resmi saat pertama kali Anda membutuhkannya. Anda juga dapat memasang,
memperbarui, atau menghapusnya di **Pengaturan › Komponen**.

## Generasi lambat

Periksa lencana model dan tab **Analisis**: lencana merah atau “CPU fallback” berarti model tidak muat di GPU Anda. Di Mac,
build **4-bit MLX** biasanya beberapa kali lebih cepat daripada presisi penuh; di PC tanpa GPU yang kuat, build **GGUF**
adalah pilihan terbaik.

## macOS: “Noelle tidak dapat dibuka”

Buka **Pengaturan Sistem › Privasi & Keamanan**, gulir ke bawah, lalu klik **Tetap Buka** (Open Anyway). Anda hanya perlu
melakukannya sekali.

## Windows: “Windows melindungi PC Anda”

Klik **Info selengkapnya › Tetap jalankan** (More info › Run anyway).

## Error API

| Status | Penyebab | Solusi |
|---|---|---|
| 401 | Kunci API telah diatur | Kirim `Authorization: Bearer <key>` |
| 404 `model_not_found` | Model atau alias tidak dikenal | Gunakan nama dari `GET /v1/models` |
| 415 | Body tidak dikirim sebagai JSON | Tambahkan `Content-Type: application/json` |
| 421 | Permintaan ditujukan ke nama host lain | Gunakan `http://127.0.0.1:8765` atau `http://localhost:8765` |
| 503 `worker_unavailable` | Runtime model tidak berjalan | Buka Noelle, lalu mulai atau mulai ulang runtime |

## MCP: “Noelle's API server is not running”

Mulai server di halaman **API** Noelle; alat MCP `chat`, `embed`, dan alat pengetahuan menggunakannya.
