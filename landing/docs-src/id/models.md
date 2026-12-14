---
title: Model & build
nav: Model & build
description: Pahami skor kompatibilitas, pilih opsi jalankan dan profil runtime, buat versi 4-bit, dan tentukan repositori mana yang boleh menjalankan kodenya sendiri.
section: Using Noelle
order: 11
slug: models
---

## Skor kompatibilitas

Setiap model mendapat skor **0 sampai 100** untuk komputer Anda. Tab **Analisis** di Ruang Kerja menunjukkan dari mana skor itu
berasal:

| Bagian | Poin | Yang diperiksa |
|---|---|---|
| **Kecocokan memori** | 40 | Apakah build yang direkomendasikan muat di memori yang tersedia, dengan ruang cadangan |
| **Runtime** | 20 | Apakah ada engine untuk model dan format file ini yang berjalan di perangkat Anda |
| **Presisi** | 15 | Apakah presisi yang direkomendasikan sudah siap, butuh build sekali jalan, atau butuh komponen opsional |
| **Konteks** | 10 | Seberapa panjang percakapan atau dokumen yang dapat ditangani model |
| **Kepercayaan & akses** | 15 | Apakah model menjalankan kode Python-nya sendiri, ber-gate, atau tidak memiliki lisensi |

Model yang sama sekali tidak dapat berjalan di perangkat Anda dibatasi pada skor rendah, apa pun kelebihannya yang lain.

## Bagaimana sebaiknya menjalankannya?

Tab Analisis mencantumkan setiap cara menjalankan model:

| Build | Engine | Tempat |
|---|---|---|
| FP16 / BF16 | Transformers | NVIDIA, Apple Silicon (FP32 di CPU) |
| 8-bit, 4-bit NF4 | Transformers + bitsandbytes | Hanya NVIDIA |
| 4-bit AWQ, 4-bit GPTQ | Transformers | Hanya NVIDIA (dibuat secara lokal) |
| 4-bit MLX | MLX | Apple Silicon (dibuat secara lokal) |
| GGUF Q4_K_M dan file GGUF lainnya | llama.cpp | Di mana saja |

Untuk masing-masing, Anda melihat memori yang dibutuhkan, apakah muat, perkiraan kualitas (referensi, nyaris tanpa kehilangan,
sedikit menurun, menurun cukup terasa), dan kecepatannya. Kecepatan yang sudah Anda **ukur** di mesin ini — di Bandingkan atau
Laboratorium Evaluasi — menggantikan estimasi. Setiap baris juga menyebutkan apakah build tersebut **siap**, butuh **build sekali
jalan**, butuh **komponen opsional**, atau **tidak dapat berjalan di perangkat ini**, beserta alasannya.

## Profil runtime

Menu **Profil** memilihkan build untuk Anda:

| Profil | Yang dipilih |
|---|---|
| **Seimbang** | Presisi penuh jika muat dengan lega; jika tidak, build 4-bit terbaik untuk perangkat Anda |
| **Kualitas** | Build dengan presisi tertinggi yang masih muat |
| **Cepat** | Bobot terkecil pada engine tercepat untuk perangkat Anda |
| **Memori rendah** | Jejak memori terkecil |
| **Konteks maksimum** | Bobot kecil agar konteks sepanjang mungkin tetap muat |

## Membuat versi 4-bit

Buka tab **Optimalkan** untuk membuat salinan 4-bit lokal: **4-bit MLX** di Apple Silicon, **GGUF Q4_K_M** dengan alat
llama.cpp, serta **AWQ**, **GPTQ**, atau **NF4** di GPU NVIDIA. Build baru muncul di menu **Varian** dan di semua halaman
lainnya.

GGUF memerlukan alat llama.cpp resmi. Noelle menawarkan untuk mengunduhnya saat pertama kali Anda membutuhkannya, menampilkan
versi, ukuran, dan sumbernya, meminta izin terlebih dahulu, dan memverifikasi checksum yang dipublikasikan. Anda juga dapat
mengelolanya di **Pengaturan › Komponen**.

## Adapter LoRA

Untuk model teks, tab Optimalkan dapat memasang adapter LoRA ke model yang sedang dimuat dan beralih di antaranya tanpa
memuat ulang bobot dasar.

## Repositori yang menjalankan kodenya sendiri

Sebagian repositori menyertakan file Python yang berjalan saat model dimuat. Noelle mencantumkan file-file tersebut dan memblokirnya
sampai Anda memutuskan:

- **Izinkan sekali** — hanya untuk sesi ini.
- **Percayai repositori** — ingat repositori ini.
- **Percayai penerbit** — ingat semua repositori dari organisasi ini.

Pilihan Anda berlaku di mana pun model dijalankan: Ruang Kerja, Bandingkan, Laboratorium Evaluasi, Mode Mission, command
line, dan API. **Tinjau file** membuka kodenya di huggingface.co; **Cabut** menarik kembali kepercayaan tersebut.
