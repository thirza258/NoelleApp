---
title: Mode Mission
nav: Mode Mission
description: Jelaskan apa yang ingin Anda bangun, biarkan Noelle mengusulkan stack AI lokal yang cocok dengan perangkat keras Anda, lalu siapkan langkah demi langkah.
section: Using Noelle
order: 10
slug: mission
---

Mode Mission mengubah tujuan yang ditulis dalam bahasa sehari-hari menjadi penyiapan lokal yang siap dipakai. Buka **Mission**,
jelaskan apa yang ingin Anda bangun, lalu klik **Rencanakan misi**.

## Apa yang perlu ditulis

Jelaskan tugasnya, bahasanya, dan apa pun yang Anda ketahui tentang perangkat kerasnya. Contohnya:

- *Asisten hukum berbahasa Indonesia untuk kontrak PDF saya, berjalan lokal*
- *Asisten coding Python yang cepat*
- *Transkripsikan rekaman rapat saya*
- *Saya butuh tanya jawab dokumen berbahasa Indonesia. Saya punya RAM 16 GB dan RTX 3060.*

Noelle mengenali:

| Dari tujuan Anda | Contoh |
|---|---|
| **Tugas** | chat, coding, tanya jawab atas dokumen (RAG), terjemahan, pemahaman gambar, ucapan ke teks, teks ke ucapan, pembuatan gambar, pencarian semantik |
| **Bahasa** | Indonesia, Inggris, Mandarin, Jepang, Jawa, Sunda, Melayu, dan lainnya — atau “multibahasa” |
| **Prioritas** | “cepat”, “kualitas terbaik”, “memori rendah”, “dokumen panjang” |
| **Kebutuhan lisensi** | “komersial”, “untuk perusahaan saya” — lisensi yang membatasi diberi peringkat lebih rendah |
| **Perangkat keras** | “RTX 3060”, “VRAM 8 GB”, “M2 dengan 24 GB” — jika tidak disebutkan, Noelle memakai komputer ini |

## Rencananya

Noelle menelusuri Hugging Face Hub, memberi skor pada setiap kandidat untuk perangkat keras target, lalu mengusulkan sebuah stack:

- sebuah **model bahasa** beserta build yang dipakai (misalnya 4-bit NF4 di kartu NVIDIA atau 4-bit MLX di Mac),
- sebuah **model embedding** dan **penyimpanan vektor** lokal saat Anda bekerja dengan dokumen,
- model yang tepat untuk tugas ucapan, gambar, atau visi,
- **perkiraan memori** untuk seluruh stack, serta **alternatif** yang dapat Anda pilih sebagai gantinya.

Setiap pilihan disertai alasannya: ukuran dan skor di perangkat keras Anda, dukungan bahasa, apakah model dilatih untuk kode,
dan apakah model sudah diunduh.

## Menjalankan rencana

Rencana berupa daftar langkah yang dapat Anda jalankan satu per satu atau sekaligus:

1. **Unduh** model-modelnya.
2. **Buat** versi 4-bit jika build yang direkomendasikan harus dibuat secara lokal.
3. **Indeks** dokumen Anda ke dalam basis pengetahuan (hanya untuk tugas dokumen).
4. **Uji** model bahasa pada dataset bawaan yang sesuai; hasilnya disimpan di
   [Laboratorium Evaluasi](docs:evaluation).
5. **Sajikan** model di [API lokal](docs:api) dengan alias seperti `noelle-chat` atau `noelle-code`.

Setiap langkah yang mengunduh sesuatu, mengonversi model, atau memulai server **meminta izin Anda terlebih dahulu**. Jika Anda
menolak sebuah langkah, rencana berhenti di sana. Klik **Ekspor rencana** untuk menyimpan rencana sebagai Markdown.

> Mode Mission adalah perencana berbasis aturan yang transparan — tidak ada AI tersembunyi yang mengambil keputusan untuk Anda.
> Setiap rekomendasi berasal dari skor kompatibilitas yang sama dengan yang Anda lihat di Jelajahi.
