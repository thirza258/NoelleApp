---
title: Mulai cepat
nav: Mulai cepat
description: Temukan model yang cocok untuk komputer Anda, unduh, lalu ajak bicara — hanya dalam beberapa menit.
section: Get started
order: 3
slug: quickstart
---

Panduan ini menuntun Anda dari instalasi baru hingga model chat lokal yang siap dipakai.

## 1. Temukan model yang cocok

Buka **Jelajahi** dan pilih **Teks & Bahasa**. Setiap kartu memiliki lencana dengan **skor 0 sampai 100** untuk
komputer Anda:

- **Hijau** — berjalan native dengan presisi penuh.
- **Kuning** — butuh build 4-bit agar muat di memori.
- **Merah** — terlalu besar, atau hanya bisa berjalan lambat lewat fallback CPU.

Urutkan berdasarkan **Paling banyak diunduh** untuk melihat model populer lebih dulu. Pilihan awal yang baik untuk mesin
16 GB adalah model dengan 1–4 miliar parameter, misalnya `Qwen/Qwen2.5-1.5B-Instruct` atau `HuggingFaceTB/SmolLM2-1.7B-Instruct`.

## 2. Periksa analisisnya

Klik sebuah kartu untuk membukanya di **Ruang Kerja**. Bilah samping menampilkan skornya; tab **Analisis** menjelaskan skor
tersebut dan mencantumkan setiap cara menjalankan model (presisi penuh, 8-bit, 4-bit MLX, GGUF, …) beserta memori yang
dibutuhkan masing-masing. Lihat [Model & build](docs:models) untuk detailnya.

## 3. Unduh

Klik **Unduh** di bilah samping. Unduhan dilanjutkan otomatis jika terputus, dan setiap file diverifikasi dengan
checksum-nya. Anda dapat memantau progresnya di bilah atas atau di halaman **Penyimpanan**.

## 4. Muat dan mulai chat

Setelah unduhan selesai, klik **Muat model**, ketik pesan di **Playground teks**, lalu tekan **Enter**.
Setiap jawaban menampilkan waktu ke token pertama dan kecepatan dalam token per detik.

> Tip: menu **Profil** (Seimbang, Kualitas, Cepat, Memori rendah, Konteks maksimum) memilihkan build terbaik untuk Anda. Jika
> build yang direkomendasikan perlu dibuat terlebih dahulu, Noelle memberi tahu Anda dan tab **Optimalkan** membuatnya dengan satu klik.

## 5. Langkah selanjutnya

- Biarkan Noelle memilih model untuk seluruh proyek dengan [Mode Mission](docs:mission).
- Cari tahu model mana yang terbaik untuk tugas Anda di [Laboratorium Evaluasi](docs:evaluation).
- Ajak dokumen Anda sendiri berbicara dengan [Pengetahuan](docs:knowledge).
- Gunakan model dari kode Anda dengan [API lokal](docs:api).
