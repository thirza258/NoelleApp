---
title: Penyimpanan
nav: Penyimpanan
description: Lihat ke mana ruang disk terpakai, bersihkan model yang tidak digunakan dan unduhan yang belum selesai, serta pindahkan cache model.
section: Using Noelle
order: 14
slug: storage
---

Model berukuran besar. Halaman **Penyimpanan** menunjukkan ke mana ruang disk terpakai dan membantu Anda mendapatkannya kembali.

## Penasihat Penyimpanan

Di bagian atas halaman, penasihat merangkum isi cache Hugging Face:

- **Model aktif** — digunakan dalam 90 hari terakhir.
- **Tidak dipakai selama 90+ hari** — kandidat untuk dihapus, diurutkan dari yang terbesar, masing-masing dengan tombol **Hapus**.
- **Unduhan parsial** dan **revisi lama** — aman untuk dibersihkan.
- **Varian lokal** — salinan 4-bit yang dibuat di tab Optimalkan.

**Dapat dibersihkan** adalah ruang yang akan Anda dapatkan kembali dengan menghapus semua item tersebut.

## Alat pembersihan

- **Bersihkan unduhan parsial** menghapus file unduhan yang belum selesai.
- **Bersihkan revisi lama** menghapus versi model yang tidak lagi ditunjuk oleh branch atau tag mana pun.
- Klik kanan sebuah repositori untuk menghapusnya atau menghapus salah satu revisinya.
- **Pindahkan cache…** memindahkan seluruh cache ke drive lain.
- **Tambah model dari cache** mendaftarkan model lengkap yang sudah ada di cache Hugging Face (misalnya
  yang diunduh oleh alat lain).

## Tempat Noelle menyimpan data

| Lokasi | Isi |
|---|---|
| `~/.noelle/` (atau `NOELLE_HOME`) | Pengaturan, registri model dan eksperimen, build lokal (`models/`), lingkungan runtime, basis pengetahuan (`vector_store/`), hasil ekspor, dan log |
| `~/.cache/huggingface/hub` (atau `HF_HOME`) | Model yang diunduh, dipakai bersama alat Hugging Face lainnya |
| Keychain sistem | Token Hugging Face Anda |

## Lingkungan runtime

Pengguna tingkat lanjut dapat menjalankan runtime model di lingkungan Python terpisah (**Pengaturan › Lingkungan**), misalnya
untuk mencoba PyTorch versi yang lebih baru. `noelle env export NAME -o noelle-env.yaml` menulis lockfile dengan versi setiap
paket dikunci, dan `noelle env import noelle-env.yaml` membangun ulang lingkungan yang sama di mesin lain.
