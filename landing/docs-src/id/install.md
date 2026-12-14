---
title: Pasang Noelle
nav: Pasang
description: Pasang Noelle di macOS, Windows, atau Linux, jalankan asisten penyiapan, dan tambahkan token Hugging Face.
section: Get started
order: 2
slug: install
---

Noelle tersedia sebagai installer biasa untuk setiap platform. Dapatkan versi terbaru dari
[halaman unduhan](download:) — halaman ini memilih file yang tepat untuk sistem Anda — atau telusuri
[semua installer dan versi lama](files:) di [halaman proyek SourceForge](https://sourceforge.net/projects/noelleapp/).

## Persyaratan sistem

| | Minimum | Direkomendasikan |
|---|---|---|
| **macOS** | macOS 13 di Apple Silicon (M1 atau lebih baru) | Memori terpadu 16 GB |
| **Windows** | Windows 10 atau 11, 64-bit | GPU NVIDIA dengan VRAM 8 GB+ |
| **Linux** | Ubuntu 22.04 / Debian 12, 64-bit | GPU NVIDIA dengan VRAM 8 GB+ |
| **Memori** | 8 GB (model kecil) | 16 GB menjalankan model 7 miliar parameter dalam 4-bit |
| **Disk** | Ruang kosong 10 GB | 50 GB+ jika Anda menyimpan beberapa model |

GPU bersifat opsional. Tanpa GPU, Noelle menjalankan model yang lebih kecil di CPU dan memberi tahu Anda di awal model mana
yang akan lambat.

## macOS

1. Buka `Noelle-1.1.1-macos-arm64.pkg` dan ikuti langkah-langkahnya. Pilih **Instal hanya untuk saya** (Install for me only)
   jika Anda tidak memiliki kata sandi administrator.
2. Atau buka file `.dmg` dan seret **Noelle** ke **Aplikasi**.
3. Saat pertama kali membuka Noelle, macOS mungkin menyatakan bahwa pengembangnya tidak dapat diverifikasi. Buka **Pengaturan Sistem ›
   Privasi & Keamanan**, gulir ke bawah, lalu klik **Tetap Buka** (Open Anyway).

## Windows

1. Jalankan `Noelle-1.1.1-windows-x64-setup.exe`.
2. Jika SmartScreen menampilkan "Windows melindungi PC Anda" (Windows protected your PC), klik **Info selengkapnya › Tetap jalankan**
   (More info › Run anyway).
3. Wizard instalasi memungkinkan Anda menempelkan token Hugging Face (opsional) dan membuat pintasan di menu Start.

## Linux

```bash
sudo apt install ./noelle_1.1.1_amd64.deb
```

Lalu buka **Noelle AI Studio** dari menu aplikasi Anda. Arsip `.tar.gz` adalah alternatif portabel: ekstrak arsipnya lalu
jalankan `Noelle/Noelle`.

## Asisten penyiapan

Saat pertama kali dijalankan, asisten penyiapan menuntun Anda melalui tiga langkah. Anda dapat menjalankannya lagi kapan saja dari
**Pengaturan › Tentang** atau dengan `noelle setup`.

1. **Token Hugging Face** (opsional) — hanya diperlukan untuk model ber-gate (berakses terbatas), seperti beberapa rilis Llama.
   Token disimpan di keychain sistem Anda (Keychain di macOS, Credential Manager di Windows, Secret Service di Linux), tidak pernah
   di dalam file.
2. **Pemeriksaan perangkat keras** — apa saja yang dapat dijalankan oleh GPU dan memori Anda.
3. **Unduhan opsional** — alat llama.cpp untuk model GGUF dan model chat pemula berukuran kecil. Tidak ada yang
   diunduh kecuali Anda mencentangnya.

## Copot pemasangan

- **macOS:** hapus **Noelle** dari Aplikasi (atau `~/Applications`).
- **Windows:** **Pengaturan › Aplikasi › Aplikasi yang diinstal › Noelle › Hapus instalan**.
- **Linux:** `sudo apt remove noelle`.

Pengaturan, eksperimen, dan basis pengetahuan Anda ada di `~/.noelle`, sedangkan model yang diunduh ada di cache Hugging Face
bersama (`~/.cache/huggingface`). Hapus juga folder-folder tersebut jika Anda ingin menghapus semuanya — lihat
[Penyimpanan](docs:storage).

## Menjalankan dari kode sumber

```bash
git clone https://github.com/thirza258/NoelleApp
cd NoelleApp
python3 -m venv .venv
.venv/bin/pip install -e ".[all]"
.venv/bin/python -m noelle
```

Diperlukan Python 3.11 atau yang lebih baru. Pada sistem NVIDIA, pasang terlebih dahulu build PyTorch untuk CUDA.
