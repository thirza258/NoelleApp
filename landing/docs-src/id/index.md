---
title: Dokumentasi Noelle
nav: Ringkasan
description: Pelajari cara memasang Noelle, menemukan dan menjalankan model AI terbuka secara lokal, mengevaluasinya pada tugas Anda sendiri, dan menggunakannya dari aplikasi Anda.
section: Get started
order: 1
slug: ""
---

Noelle adalah aplikasi desktop gratis untuk macOS, Windows, dan Linux yang menjalankan model AI terbuka dari Hugging Face Hub
**di komputer Anda sendiri**. Noelle membantu Anda memilih model yang cocok dengan perangkat keras Anda, menjalankannya, mengukur
seberapa baik model itu mengerjakan tugas Anda, dan menggunakannya dari aplikasi lain — tanpa mengirim data Anda ke mana pun.

<div class="doc-cards">
  <a href="docs:install"><b>Pasang Noelle</b><span>Installer untuk macOS, Windows, dan Linux, serta asisten penyiapan.</span></a>
  <a href="docs:quickstart"><b>Mulai cepat</b><span>Dari unduhan hingga chat pertama Anda dalam beberapa menit.</span></a>
  <a href="docs:mission"><b>Mode Mission</b><span>Jelaskan tujuan Anda, lalu biarkan Noelle mengusulkan dan menyiapkan stack-nya.</span></a>
  <a href="docs:models"><b>Model &amp; build</b><span>Skor kompatibilitas, opsi jalankan, profil, dan build 4-bit.</span></a>
  <a href="docs:evaluation"><b>Laboratorium Evaluasi</b><span>Bandingkan model pada dataset dan simpan riwayat setiap proses.</span></a>
  <a href="docs:knowledge"><b>Pengetahuan</b><span>Ajak dokumen Anda berbicara dan ukur kualitas pengambilannya.</span></a>
  <a href="docs:api"><b>API Lokal</b><span>Endpoint yang kompatibel dengan OpenAI, alias, dan perutean otomatis.</span></a>
  <a href="docs:mcp"><b>Server MCP</b><span>Izinkan Claude Code, Cursor, dan agen lain menggunakan model lokal Anda.</span></a>
</div>

## Susunan Noelle

| Halaman | Apa yang Anda lakukan di sana |
|---|---|
| **Jelajahi** | Telusuri katalog Hugging Face. Setiap model menampilkan skor 0–100 untuk mesin Anda. |
| **Mission** | Jelaskan apa yang ingin Anda bangun; Noelle mengusulkan model dan menyiapkannya langkah demi langkah. |
| **Ruang Kerja** | Satu model dalam satu waktu: analisis, unduhan, pengaturan runtime, dan playground sesuai jenisnya. |
| **Pengetahuan** | Basis pengetahuan yang dibuat dari dokumen Anda, pencarian, dan evaluasi pengambilan. |
| **Evaluasi** | Jalankan dataset terhadap beberapa model; riwayat dan matriks performa. |
| **Bandingkan** | Satu prompt, hingga empat model berdampingan. |
| **Penyimpanan** | Penggunaan disk, Penasihat Penyimpanan, dan alat pembersihan. |
| **API** | Server lokal yang kompatibel dengan OpenAI, alias, dan cuplikan kode siap salin. |

## Apa berjalan di mana

Noelle terdiri dari dua bagian. **Aplikasi** yang Anda lihat menangani penjelajahan, unduhan, dan pengaturan. **Runtime model**
adalah proses terpisah yang memuat model dan menghasilkan jawaban. Runtime bekerja offline dan tidak pernah menerima token
Hugging Face Anda. Jika sebuah model kehabisan memori, hanya runtime yang dimulai ulang — aplikasi tetap menyimpan pekerjaan Anda.

> Baru mengenal AI lokal? Mulailah dengan [panduan mulai cepat](docs:quickstart). Panduan ini menuntun Anda menjalankan model
> pertama dalam beberapa menit.
