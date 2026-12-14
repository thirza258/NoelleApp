---
title: Privasi & keamanan
nav: Privasi & keamanan
description: Bagaimana Noelle menjamin pemrosesan 100% lokal, tanpa telemetri, penyimpanan kredensial yang aman, dan transparansi jaringan.
section: Reference
order: 30
slug: privacy
---

**Tanggal Berlaku:** 1 November 2026 &bull; **Versi:** 1.1  
**Proyek:** Noelle ([noelle.nevatal.id](https://noelle.nevatal.id)) &bull; **Ekosistem:** [nevatal.id](https://nevatal.id)

Noelle dibangun di atas prinsip **kedaulatan data lokal**: prompt, dokumen, embedding, dan jawaban yang dihasilkan **tidak pernah meninggalkan komputer Anda**.

---

## 1. Batas Data Lokal & Jaminan Kedaulatan

Noelle adalah laboratorium model desktop dan gerbang inferensi yang 100% lokal. Tidak seperti platform AI cloud dan penyedia software-as-a-service yang mengirimkan data sensitif Anda melalui internet:

- **Inferensi Lokal:** Semua proses generasi model, peringkasan, dan chat completion dijalankan langsung di perangkat keras lokal Anda (CPU/GPU) menggunakan runtime native yang terisolasi (seperti llama.cpp dan backend lokal).
- **Pengetahuan & Dokumen Lokal:** File, PDF, catatan, atau basis kode apa pun yang Anda indeks untuk RAG (Retrieval-Augmented Generation) dipecah menjadi chunk dan diubah menjadi embedding di dalam indeks vektor lokal yang tersimpan di disk Anda sendiri.
- **Tanpa Kebocoran Prompt:** Tidak ada prompt, potongan dokumen, transkrip chat, atau metrik evaluasi yang pernah dikirim ke penyedia AI cloud eksternal (seperti OpenAI, Anthropic, atau OpenRouter), kecuali Anda dengan sengaja mengonfigurasi penyedia remote eksternal.
- **Tanpa Telemetri & Pelacakan:** Noelle **tidak berisi telemetri**, tidak memiliki pelacak analitik, tidak memiliki piksel iklan, dan tidak memerlukan akun. Selain itu, Noelle secara eksplisit menonaktifkan telemetri latar belakang di pustaka Python pihak ketiga (seperti telemetri Hugging Face Hub).

---

## 2. Apa yang Dikirim Melalui Jaringan

Noelle berkomunikasi dengan jaringan eksternal hanya untuk operasi yang Anda mulai secara eksplisit:

| Operasi | Tujuan | Data yang Dikirim | Keamanan & Verifikasi |
|---|---|---|---|
| **Menjelajah di halaman Jelajahi** | `huggingface.co` | Kata kunci pencarian model dan permintaan metadata | HTTPS terenkripsi; permintaan anonim |
| **Mengunduh Model** | `huggingface.co` | Permintaan GET standar untuk file bobot model | HTTPS; diverifikasi terhadap checksum SHA256 yang dipublikasikan |
| **Model Ber-gate / Terbatas** | `huggingface.co` | Token akses pengguna Hugging Face pribadi Anda | Dikirim secara aman melalui HTTPS hanya jika diotorisasi |
| **Komponen Opsional** | `github.com` | Permintaan GET untuk rilis resmi llama.cpp | Konfirmasi eksplisit dari pengguna; checksum divalidasi sebelum dijalankan |
| **Pencarian Web di Chat (Opsional)** | SearXNG yang dikonfigurasi pengguna | String kueri pencarian | Hanya diarahkan ke endpoint SearXNG pribadi yang Anda host sendiri |

**Tidak ada sama sekali unduhan latar belakang yang otomatis atau tanpa permintaan**. Alat opsional dan pembaruan runtime selalu menampilkan ukuran file, repositori asal, path tujuan, dan checksum SHA256-nya, serta memerlukan konfirmasi manual dari Anda.

---

## 3. Isolasi Runtime & Proses

Model berjalan di subproses khusus yang terisolasi dan terpisah dari antarmuka pengguna utama:

- **Penegakan Mode Offline:** Proses runtime dimulai dengan mode offline Hugging Face diaktifkan (`HF_HUB_OFFLINE=1`), sehingga proses ini tidak dapat membuat koneksi keluar tanpa izin selama inferensi.
- **Isolasi Token:** Proses runtime **tidak pernah menerima token API Hugging Face Anda** maupun kredensial sistem.
- **Komunikasi Antarproses Lokal:** Komunikasi antara aplikasi desktop dan layanan worker dibatasi pada localhost menggunakan token per sesi yang bersifat sementara dan acak secara kriptografis.

---

## 4. Pengelolaan Kredensial & Rahasia

- **Brankas Kredensial Sistem Operasi:** Token akses pengguna Hugging Face dan kunci API opsional Anda disimpan secara eksklusif di penyimpanan kredensial aman bawaan sistem operasi Anda:
  - **macOS:** Keychain Services
  - **Windows:** Windows Credential Manager
  - **Linux:** Secret Service API (Freedesktop Secret Service / Keyring)
- **Tanpa Kebocoran Teks Biasa:** Kredensial tidak pernah ditulis ke file konfigurasi teks biasa, log debug, atau crash dump.

---

## 5. Keamanan API Lokal & Perlindungan DNS Rebinding

Noelle menyertakan server HTTP lokal yang kompatibel dengan OpenAI untuk integrasi pengembang (CLI, MCP, dan agen coding eksternal):

- **Pengikatan ke Localhost:** Hanya terikat secara ketat ke antarmuka loopback (`127.0.0.1` dan `::1`).
- **Validasi Header Host:** Menolak setiap permintaan HTTP yang header `Host`-nya tidak cocok dengan `127.0.0.1`, `localhost`, atau `[::1]`, sehingga menetralkan serangan DNS rebinding dari situs web berbahaya.
- **Penegakan Content-Type:** Endpoint mewajibkan header `Content-Type: application/json` secara ketat untuk mencegah pengiriman formulir lintas origin.
- **Autentikasi Kunci API Opsional:** Bearer token lokal opsional dapat dikonfigurasi untuk membatasi akses API dari program lain tanpa hak istimewa di sistem lokal.

---

## 6. Pengamanan Eksekusi Kode Model

Repositori model tertentu di Hugging Face mendistribusikan skrip eksekusi Python khusus (`trust_remote_code=True`). Secara default, Noelle memblokir eksekusi otomatis kode repositori yang sembarang:

- Eksekusi kode remote dikarantina sampai Anda secara eksplisit meninjau dan memberikan izin.
- Izin dapat diberikan satu kali, diingat per repositori, atau diizinkan per penerbit. Lihat [Model & build](docs:models#repositories-that-run-their-own-code).

---

## 7. Situs Web, Cookie & Log Server (Halaman Landing & Dokumentasi)

Saat mengunjungi situs web Noelle ([noelle.nevatal.id](https://noelle.nevatal.id)):

- **Tanpa Cookie atau Pelacak:** Kami tidak menggunakan cookie iklan, analitik pihak ketiga (seperti Google Analytics), atau beacon pelacakan lintas situs.
- **Penyimpanan Lokal:** Situs web menggunakan `localStorage` browser semata-mata untuk menyimpan preferensi tema Anda (`light` atau `dark`).
- **Log Akses Server:** Server web Nginx yang kami host sendiri mencatat log koneksi sementara standar (alamat IP, user agent, stempel waktu permintaan) semata-mata untuk mitigasi DDoS, caching, dan diagnostik performa. Log ini tidak pernah digabungkan dengan pengenal pribadi atau dibagikan kepada pihak ketiga.

---

## 8. Retensi Data, Portabilitas & Hak Pengguna

Karena semua data berada secara lokal di perangkat keras Anda, Anda memegang 100% kendali atas aset Anda:

- **Bobot Model & Cache:** Anda dapat menghapus model yang diunduh atau kuantisasi tertentu langsung melalui tab Penyimpanan di aplikasi atau dengan menghapus `~/.cache/noelle/`.
- **Riwayat Chat & Evaluasi:** Proses benchmark dan sesi percakapan dapat dihapus atau diekspor dalam format standar kapan saja.
- **Penghapusan Kredensial:** Anda dapat mencabut atau menghapus token Hugging Face yang tersimpan seketika melalui Asisten Penyiapan atau pengelola kredensial OS Anda.

---

## 9. Kontak & Pertanyaan

Noelle adalah proyek sumber terbuka yang dipublikasikan di bawah Lisensi MIT dalam ekosistem **[nevatal.id](https://nevatal.id)**. Lihat juga [Ketentuan Layanan](docs:terms) kami.

Untuk pertanyaan terkait privasi, pengungkapan keamanan, atau pertanyaan mengenai penerapan ini, silakan hubungi kami langsung di:  
📧 **[nevatalapp@gmail.com](mailto:nevatalapp@gmail.com)**
