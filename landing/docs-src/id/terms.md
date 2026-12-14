---
title: Ketentuan Layanan
nav: Ketentuan Layanan
description: Ketentuan layanan, pedoman penggunaan yang dapat diterima, ketentuan lisensi sumber terbuka, dan penafian untuk Noelle.
section: Reference
order: 31
slug: terms
---

**Tanggal Berlaku:** 1 November 2026 &bull; **Versi:** 1.1  
**Proyek:** Noelle ([noelle.nevatal.id](https://noelle.nevatal.id)) &bull; **Ekosistem:** [nevatal.id](https://nevatal.id)

Ketentuan Layanan ini ("Ketentuan") mengatur penggunaan Anda atas aplikasi desktop Noelle, layanan runtime lokal, API pengembang, dan situs web dokumentasi.

---

## 1. Persetujuan atas Ketentuan & Lisensi Sumber Terbuka

Noelle adalah perangkat lunak gratis dan sumber terbuka yang didistribusikan di bawah **[Lisensi MIT](https://opensource.org/licenses/MIT)**. Dengan mengunduh, mengompilasi, memasang, atau menggunakan Noelle, Anda menyetujui Ketentuan ini. Jika Anda tidak setuju, jangan gunakan aplikasi atau situs web ini.

Kode sumbernya dapat diakses dan diperiksa secara publik di [GitHub](source:). Hak Anda untuk memeriksa, melakukan fork, memodifikasi, dan mendistribusikan ulang aplikasi ini dijamin berdasarkan Lisensi MIT.

---

## 2. Arsitektur Lokal & Ruang Lingkup Operasional

Noelle disediakan sebagai laboratorium model di perangkat dan gerbang inferensi lokal:

- **Eksekusi Lokal:** Eksekusi model, kuantisasi, benchmark evaluasi, dan embedding vektor berjalan di perangkat keras komputasi milik Anda sendiri.
- **Utilitas Publik Non-Komersial:** Proyek ini dipublikasikan secara gratis dan nirlaba untuk pengembang, peneliti, dan pelajar.
- **Tanpa Kewajiban Akun:** Anda tidak diwajibkan membuat akun, mendaftarkan data pribadi, atau memberikan telemetri untuk mengoperasikan Noelle.

---

## 3. Pedoman Penggunaan yang Dapat Diterima

Anda setuju untuk menggunakan Noelle sesuai dengan semua hukum lokal, nasional, dan internasional yang berlaku. Secara khusus, Anda setuju untuk **TIDAK** menggunakan Noelle atau API pengembang lokalnya untuk:

1. **Payload Berbahaya & Eksploitasi Siber:** Membuat, mengoptimalkan, atau mendistribusikan malware, ransomware, payload eksploit, atau skrip berbahaya.
2. **Konten Menipu & Pelecehan:** Melakukan skema phishing, deepfake tanpa persetujuan, kampanye pencemaran nama baik otomatis, atau pelecehan.
3. **Gangguan Infrastruktur:** Melancarkan serangan denial-of-service (DoS), pemindaian jaringan tanpa izin, atau scraping otomatis yang bersifat menyalahgunakan terhadap situs web dokumentasi Noelle atau mirror paket pihak ketiga.
4. **Pelanggaran Lisensi:** Mengabaikan pembatasan khusus yang ditetapkan oleh penerbit model (misalnya Llama Community License, DeepSeek Terms, atau lisensi Mistral AI).

---

## 4. Model, Kode & Repositori Pihak Ketiga

Noelle terhubung dengan registri ekosistem terbuka untuk memudahkan penemuan dan pengunduhan model:

- **Hugging Face Hub:** Saat menjelajah atau mengunduh bobot model dari `huggingface.co`, Anda bertanggung jawab untuk mematuhi [Ketentuan Layanan Hugging Face](https://huggingface.co/terms-of-service) dan lisensi masing-masing yang ditetapkan oleh repositori model.
- **Eksekusi Kode Model Khusus:** Repositori yang mendistribusikan skrip Python yang dapat dieksekusi (`trust_remote_code=True`) mengandung risiko keamanan yang melekat. Noelle mengarantina kode khusus sampai Anda secara eksplisit mengizinkan eksekusinya. Anda menanggung tanggung jawab penuh atas dijalankannya skrip yang ditulis oleh komunitas. Lihat [Model & build](docs:models#repositories-that-run-their-own-code).
- **Biner llama.cpp:** Biner runner native opsional diunduh dari rilis resmi GitHub hanya setelah Anda mengonfirmasinya secara langsung.

---

## 5. Kekayaan Intelektual & Kepemilikan Keluaran Pengguna

- **Prompt & Dataset:** Anda tetap memegang kepemilikan penuh dan hak kekayaan intelektual atas semua prompt, dokumen, dataset, dan benchmark evaluasi khusus yang Anda buat atau impor ke dalam Noelle.
- **Hasil Generasi Model:** Dengan tunduk pada lisensi yang mendasari model AI yang Anda jalankan, semua teks, kode, embedding, dan bobot LoRA hasil fine-tuning yang dihasilkan secara lokal di perangkat keras Anda adalah milik Anda.
- **Tanpa Klaim oleh Noelle:** Noelle sama sekali tidak mengklaim kepemilikan, royalti, atau hak lisensi atas konten yang dihasilkan melalui penerapan lokal Anda.

---

## 6. Penafian Jaminan

NOELLE DAN DOKUMENTASI YANG MENYERTAINYA DISEDIAKAN **"SEBAGAIMANA ADANYA"** DAN **"SEBAGAIMANA TERSEDIA"**, TANPA JAMINAN APA PUN, BAIK TERSURAT MAUPUN TERSIRAT, TERMASUK NAMUN TIDAK TERBATAS PADA JAMINAN KELAYAKAN UNTUK DIPERDAGANGKAN, KESESUAIAN UNTUK TUJUAN TERTENTU, HAK KEPEMILIKAN, DAN TIDAK ADANYA PELANGGARAN.

Model AI adalah sistem perangkat lunak probabilistik. Operator dan pengelola Noelle tidak menjamin bahwa hasil keluaran model, skor benchmark, atau keluaran diagnostik akan bebas dari kesalahan, tidak terputus, atau sesuai untuk pengambilan keputusan medis, hukum, atau keuangan yang kritis.

---

## 7. Batasan Tanggung Jawab

DALAM KEADAAN APA PUN, PARA PENULIS, PEMEGANG HAK CIPTA, ATAU OPERATOR HOST TIDAK BERTANGGUNG JAWAB ATAS KLAIM, KERUGIAN, ATAU KEWAJIBAN LAIN APA PUN, BAIK DALAM TINDAKAN KONTRAK, PERBUATAN MELAWAN HUKUM, MAUPUN LAINNYA, YANG TIMBUL DARI, AKIBAT DARI, ATAU SEHUBUNGAN DENGAN PERANGKAT LUNAK, PENGGUNAAN MODEL LOKAL ATAU REMOTE, ATAU KETIDAKMAMPUAN UNTUK MENGGUNAKAN LAYANAN.

---

## 8. Perubahan atas Ketentuan

Kami berhak merevisi atau memperbarui Ketentuan ini untuk mencerminkan peningkatan arsitektur atau standar hukum. Versi terbaru akan dipublikasikan di [noelle.nevatal.id/docs/terms/](https://noelle.nevatal.id/docs/terms/) dengan tanggal berlaku yang telah direvisi.

---

## 9. Kebijakan Privasi

Prinsip perlindungan data, batas isolasi proses, dan langkah-langkah keamanan kredensial kami dijelaskan secara rinci dalam [Kebijakan Privasi](docs:privacy) kami.

---

## 10. Kontak & Pemberitahuan Hukum

Untuk pertanyaan hukum, klarifikasi ketentuan, atau laporan kepatuhan, silakan hubungi:  
📧 **[nevatalapp@gmail.com](mailto:nevatalapp@gmail.com)**
