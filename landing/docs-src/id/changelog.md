---
title: Catatan perubahan
nav: Catatan perubahan
description: Riwayat rilis lengkap, kemampuan baru, dan peningkatan di setiap versi Noelle.
section: Reference
order: 32
slug: changelog
---

Semua perubahan penting pada Noelle Desktop AI Studio, CLI, API lokal, dan ekosistemnya didokumentasikan di sini.
Penomoran versi mengikuti [Semantic Versioning](https://semver.org/).

---

## Versi 1.2.0 — November 26, 2026

Versi 1.2.0 menghadirkan pemeriksaan awal runnability (apakah model dapat berjalan), alur akses model ber-gate, penanganan error UI yang tangguh, fondasi untuk alur kerja agen otonom, dan lebih banyak backend layanan lokal.

### Pemeriksaan awal runnability & kompatibilitas model
* **Aturan runnability pure-Python bersama**: Heuristik yang hanya berbasis tag diganti dengan satu engine evaluasi terpadu (`noelle/runtime/runnability.py`) yang dijalankan baik di UI desktop maupun di daemon worker yang berjalan di proses terpisah.
* **Pengumuman kemampuan worker**: Handshake `HELLO` dari worker kini memublikasikan `RUNTIME_CAPS` secara dinamis, sehingga UI secara akurat mencerminkan akselerator dan pustaka yang terpasang.
* **Filter "Berjalan di Noelle" di Jelajahi**: Menambahkan sakelar instan di halaman Jelajahi untuk menyembunyikan model yang tidak dapat dijalankan di mesin saat ini.
* **Lencana verdict runnability**: Setiap kartu model dan header detail menampilkan verdict yang sangat jelas (`Runs natively`, `Needs 4-bit build`, `CPU fallback`, `Requires newer runtime`, atau `Unsupported architecture`).
* **Kode kegagalan muat bertipe**: Kegagalan kini melaporkan kode yang bersih (`UNSUPPORTED`, `NEEDS_NEWER_RUNTIME`, `GATED`), bukan stack trace mentah dari pustaka, dengan semua path cache di sistem file lokal disanitasi dan dihapus.

### Akses model ber-gate & alur unduhan
* **Pemeriksaan autentikasi awal**: Permintaan unduhan memverifikasi akses melalui `HfApi.auth_check` sebelum memulai transfer file berukuran multi-gigabyte.
* **Status akhir GATED**: Loop percobaan ulang generik diganti dengan status `GATED` khusus dan aksi **Buka halaman model** langsung untuk menyetujui perjanjian lisensi atau meminta izin repositori di Hugging Face.

### Diagnostik UI & ketahanan terhadap error
* **Komponen `ErrorLine` bersama**: Error model ditampilkan dalam wadah yang dapat dipilih, disalin, dan dibungkus barisnya, dengan tombol **Buka log** terintegrasi.
* **Pengaman siklus hidup notifikasi toast**: Slot unduhan dan timer status diikat untuk mencegah race condition dan crash saat berpindah tab UI dengan cepat.
* **Pengekspor bundel diagnostik**: Layanan diagnostik bawaan (`noelle/app/services/diagnostics.py`) untuk mengumpulkan status runtime yang dianonimkan, telemetri perangkat, dan cuplikan log untuk pemecahan masalah.

### Fondasi runtime agen otonom
* **Penganalisis repositori**: Menambahkan `noelle/runtime/agent/repository_analyzer.py` untuk inspeksi kode otomatis, penemuan dependensi, dan perencanaan tugas agen.
* **Perencana lingkungan**: Membangun `noelle/runtime/agent/environment_planner.py` dengan loop verifikasi dan resolusi lingkungan otomatis.
* **Factory adapter runtime**: Memperkenalkan antarmuka adapter modular (`noelle/runtime/adapters/`) untuk eksekusi agen yang dapat diperluas.

### Layanan inti v1.2 & perutean multi-model
* **Penyimpanan percakapan**: Penyimpanan percakapan multi-giliran berbasis SQLite (`noelle/app/services/conversation_store.py`).
* **Pemeriksa pembaruan di latar belakang**: Notifikasi pembaruan yang menjaga privasi untuk aplikasi desktop dan model Hub yang sudah diunduh (`noelle/app/services/update_checker.py`), dibatasi ketat dengan interval 24 jam dan dinonaktifkan saat mode hanya lokal aktif.
* **Penemuan model eksternal**: Memindai dan mendaftarkan model lokal dari Ollama dan LM Studio (`noelle/app/services/external_models.py`).
* **Manajemen penyedia & buku besar biaya**: Melacak biaya kueri dan kuota token di backend lokal dan remote (`noelle/app/services/provider_manager.py`, `noelle/app/services/cost_ledger.py`).
* **Router model cerdas**: Merutekan tugas yang masuk secara otomatis ke model terbaik yang tersedia berdasarkan kemampuan dan biaya (`noelle/app/services/model_router.py`).

### Verifikasi & pengujian
* Matriks fixture pengujian yang komprehensif mencakup semua keluarga checkpoint yang didukung: ASR (CTranslate2, NeMo), difusi (single-file, SD), embedding (Model2Vec, Sentence-Transformers), teks (GGUF, ONNX, Transformers), TTS (Kokoro, OmniVoice, Stable Audio 3), dan visi/VLM.
* Rangkaian uji regresi end-to-end dan unit untuk stabilitas siklus hidup UI desktop.

---

## Versi 1.1.1 — November 25, 2026

Versi 1.1.1 menghadirkan dukungan PyTorch CUDA 13.2 untuk Windows dan telemetri presisi tinggi untuk node berlatensi rendah.

### Performa & build perangkat keras
* **CUDA 13.2 untuk Windows**: Paket installer mandiri Windows diperbarui dengan wheel PyTorch CUDA 13.2 (`cu132`) untuk CPython 3.11–3.14.
* **Ukuran Linux yang dioptimalkan**: Distribusi Linux tetap ringan dan dioptimalkan untuk CPU agar ukuran unduhan di bawah 2 GB.
* **Telemetri Windows presisi tinggi**: Pengukuran latensi node di Windows dialihkan dari `time.monotonic()` (resolusi ~15.6 ms) ke `time.perf_counter()` untuk akurasi profiling tingkat mikrodetik.

---

## Versi 1.1.0 — November 25, 2026

Versi 1.1.0 menambahkan Studio Alur Kerja AI Hibrida (Cloud + Lokal), pemodelan biaya finansial yang komprehensif, dan lab evaluasi model adversarial.

### Studio Alur Kerja AI Hibrida (Cloud + Lokal)
* **Kanvas alur kerja visual**: Ruang kerja grafis berbasis node (`noelle/workflow/`) yang memungkinkan pengguna menyusun pipeline multi-tahap yang menggabungkan node LLM, embedding, ucapan ke teks, sintesis ucapan, visi, dan RAG.
* **Deteksi siklus & validasi graf**: Graf eksekusi topologis yang ketat dengan deteksi siklus instan.
* **Penegakan mode Hanya Lokal (Tanpa Data Keluar)**: Gerbang privasi bawaan yang menjamin pipeline lokal yang sensitif tidak pernah mengirim data atau token melewati batas jaringan eksternal.
* **Engine penyedia terpadu**: Beralih atau merangkai node dengan mulus antara model lokal, OpenAI, dan backend OpenRouter (`noelle/providers/`).
* **Telemetri real-time**: Pelacakan latensi per node dan end-to-end, profiling alokasi VRAM, dan harga token yang dihitung berdasarkan tarif penyedia terkini.

### Penasihat Keputusan Finansial & akuntansi biaya
* **Penasihat Biaya**: Engine analisis finansial bawaan (`noelle/services/cost_advisor.py`) yang menghitung ambang titik impas jumlah kueri, Total Cost of Ownership (TCO), dan periode pengembalian belanja modal dengan membandingkan investasi perangkat keras lokal terhadap tarif API cloud.

### Lab Evaluasi Adversarial
* **Generator uji adversarial**: Membangun generator untuk domain evaluasi yang menantang (`noelle/evaluation/generators/`), termasuk sintesis TTS untuk mata uang Indonesia dan jargon teknis, penilaian Word/Character Error Rate (WER/CER) berbasis Levenshtein untuk STT, dan benchmark retrieval embedding padat.
* **Lab domain**: Menambahkan Lab Audio A/B (`audio_ab_lab.py`) dan Lab Embedding (`embedding_lab.py`) yang khusus.

### Alat alur kerja CLI
* Menambahkan antarmuka command line untuk otomatisasi headless:
  * `noelle workflow run`: Menjalankan pipeline alur kerja secara headless di CI atau skrip.
  * `noelle workflow test-gen`: Menyintesis dataset uji adversarial yang dapat direproduksi.
  * `noelle workflow advisor`: Menjalankan analisis titik impas finansial dari command line.

### Penguatan sistem
* **Penyimpanan pengaturan atomik**: Penulisan konfigurasi atomik dengan fsync untuk mencegah kerusakan data saat aplikasi mati tiba-tiba.
* **Payload IPC yang dibatasi**: Komunikasi IPC ZeroMQ diamankan dari buffer overrun akibat pesan berukuran terlalu besar.
* **Penghentian child process yang mulus**: Subproses unduhan dan ekstraksi dihentikan dengan bersih.
* **Pencatatan exception Qt yang tidak tertangani**: Pencatatan error terpusat untuk exception PySide6 yang tidak tertangkap.

---

## Versi 1.0.1 — November 23–24, 2026

Versi 1.0.1 meluncurkan portal dokumentasi, kanal distribusi resmi, penguatan keamanan, dan metadata penemuan untuk agen.

### Dokumentasi & portal web
* **Dokumentasi resmi**: Menerbitkan 14 panduan lengkap di `noelle.nevatal.id` yang mencakup penyiapan, kuantisasi, evaluasi, RAG, API, MCP, dan pemecahan masalah.
* **Generator situs otomatis**: Generator situs statis khusus (`landing/build.py`) dengan pembuatan sitemap otomatis, sinkronisasi tema, dan kompilasi navigasi.
* **Distribusi SourceForge**: Mengonfigurasi mirror distribusi resmi di SourceForge untuk installer Windows `.exe`, macOS `.pkg`/`.dmg`, dan Linux `.deb`.

### Penemuan & standar agen AI
* **Agent Card & katalog**: Menambahkan metadata penemuan yang sesuai RFC, termasuk `.well-known/agent-card.json`, `ai-catalog.json`, `api-catalog`, dan manifes server otorisasi OAuth.
* **Ringkasan konteks LLM**: Menambahkan spesifikasi arsitektur dan penggunaan yang dapat dibaca mesin melalui `llms.txt`.
* **Integrasi WebMCP**: Definisi alat MCP yang dapat diakses lewat web untuk agen berbasis browser.

### Keamanan & paket platform
* **Penguatan keamanan API lokal**: Menambahkan `HostGuardMiddleware` yang memblokir serangan DNS rebinding dengan membatasi header `Host` hanya ke alamat loopback (`127.0.0.1`, `localhost`, `[::1]`). Content-type `application/json` kini diwajibkan secara ketat untuk memblokir permintaan POST sederhana lintas situs.
* **Perbaikan Unicode di Windows**: Mengatasi masalah encoding command line UTF-8 di launcher PyInstaller untuk Windows.
* **Branding ekosistem**: Menerapkan palet tema kuning Nevatal di seluruh aplikasi desktop dan dokumentasi.

---

## Versi 1.0.0 — November 23, 2026

Rilis mayor pertama Noelle Desktop AI Studio, yang mengubah proyek ini menjadi meja kerja local-first untuk model AI terbuka.

### Arsitektur Desktop AI Studio
* **Shell desktop native PySide6**: Antarmuka desktop modern dengan tema terang, gelap, dan menyesuaikan sistem. Proses UI tidak pernah mengimpor framework machine learning yang berat, sehingga tetap responsif.
* **Worker ZeroMQ terisolasi**: Daemon worker khusus yang berkomunikasi melalui IPC loopback dengan autentikasi token sesi. Dilengkapi antrean satu jalur GPU, pemeriksaan VRAM sebelum memuat, pengosongan cache LRU, dan penanganan kehabisan memori yang terisolasi.
* **Eksekusi multi-engine**: Akselerasi native di Hugging Face Transformers (CUDA, MPS, CPU), llama.cpp (GGUF), MLX (Apple Silicon Metal), Diffusers, dan Sentence-Transformers.

### Studio & fitur inti
* **Jelajahi Hub**: Penjelajah model dengan skor kompatibilitas perangkat keras instan (skala 0–100), filter modalitas, dan pencarian.
* **Ruang Kerja & Analisis Model**: Rincian mendetail tentang kecocokan memori, kompromi presisi (FP16, INT8, NF4, AWQ, GPTQ, GGUF), batas jendela konteks, dan kontrol kepercayaan untuk repositori yang menyertakan kode Python khusus.
* **Playground interaktif**: Ruang uji bawaan untuk chat, tanya jawab visual, deteksi objek, ucapan ke teks (ASR), sintesis ucapan (TTS), difusi teks ke gambar, dan embedding.
* **RAG Studio (Knowledge Canvas)**: Pemrosesan dokumen lokal (PDF, DOCX, Markdown, kode), embedding vektor, dan pencarian semantik `sqlite-vec` dengan evaluasi akurasi pengambilan (hit rate, MRR, nDCG@k).
* **Mode Mission**: Perencana tingkat tinggi yang mengubah kebutuhan proyek dalam bahasa alami menjadi rekomendasi perangkat keras dan model AI lokal yang disesuaikan.
* **Laboratorium Evaluasi**: 8 dataset benchmark bawaan, penilaian lokal yang deterministik, pelacakan riwayat eksperimen, dan gerbang regresi melalui `noelle eval`.
* **Integrasi llama.cpp**: Kuantisasi dan inferensi GGUF terintegrasi dengan verifikasi biner otomatis dan pemeriksaan integritas SHA-256.
* **Server API OpenAI lokal**: Endpoint `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/images/generations`, dan `/v1/models` yang kompatibel langsung, mendengarkan di `http://127.0.0.1:8765/v1`.
* **Model Context Protocol (MCP)**: Server MCP stdio native (`noelle mcp`) untuk Claude Code, Cursor, dan integrasi alat pengembang.
