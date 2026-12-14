---
title: Pengetahuan
nav: Pengetahuan
description: Buat basis pengetahuan lokal dari dokumen Anda, ajak bicara dengan sitasi, dan ukur kualitas pengambilannya.
section: Using Noelle
order: 13
slug: knowledge
---

**Pengetahuan** mengubah dokumen Anda menjadi basis pengetahuan yang dapat dicari, yang bisa dipakai model chat untuk menjawab
dengan sitasi. Semuanya — membaca file, embedding, dan pencarian — berlangsung di komputer Anda.

## Membuat basis pengetahuan

1. Buka **Pengetahuan** dan klik **Basis pengetahuan baru**.
2. Beri nama dan pilih **model embedding**. Untuk bahasa Inggris, `sentence-transformers/all-MiniLM-L6-v2` kecil dan
   cepat; untuk bahasa Indonesia dan bahasa lain, `BAAI/bge-m3` bekerja dengan baik. Jika model belum diunduh, Noelle
   menawarkan untuk mengunduhnya.
3. Di tab **Dokumen**, tambahkan file atau seluruh folder.

File yang didukung antara lain PDF, Word (`.docx`), Markdown, teks biasa, HTML, CSV, JSON, dan kode sumber. Folder tersembunyi
seperti `.git` dilewati. PDF hasil pindaian tanpa lapisan teks dilaporkan sebagai dilewati.

## Pencarian

Tab **Cari** menjalankan kueri terhadap basis pengetahuan dan menampilkan petikan terbaik beserta skor, file, dan halamannya, serta
tombol untuk menyalin kutipan.

## Ajak dokumen Anda berbicara

Di playground teks Ruang Kerja, centang **Dokumen** dan pilih basis pengetahuan. Jawaban menyertakan sumbernya, dan panel
**Sumber** menampilkan petikan yang dipakai. Centang juga **Pencarian web** untuk menambahkan hasil dari instance
[SearXNG](https://docs.searxng.org/) milik Anda sendiri (atur alamatnya di **Pengaturan › Grounding**).

## Mengukur kualitas pengambilan

Tab **Evaluasi** memeriksa apakah dokumen yang tepat ditemukan untuk pertanyaan Anda. Tambahkan kasus — sebuah pertanyaan dan
nama file (atau bagian dari path) yang seharusnya ditemukan — atau impor dalam format JSONL:

```json
{"query": "How do I reset the router?", "relevant": ["router-manual.pdf"]}
{"query": "What is the refund period?", "relevant": ["policies/refunds.md"]}
```

Pilih **k** (berapa banyak hasil yang dihitung) lalu jalankan. Noelle melaporkan:

| Metrik | Arti |
|---|---|
| **Hit rate@k** | Proporsi pertanyaan yang memiliki setidaknya satu dokumen relevan di k teratas |
| **Recall@k** | Proporsi dokumen yang diharapkan yang berhasil ditemukan |
| **Precision@k** | Proporsi hasil k teratas yang relevan |
| **MRR** | Rata-rata seberapa tinggi peringkat hasil relevan pertama |
| **nDCG@k** | Kualitas peringkat, memberi nilai lebih pada hasil relevan yang berada di dekat posisi teratas |

Pilih basis pengetahuan kedua untuk membandingkan **A vs B** — misalnya dokumen yang sama dengan dua ukuran chunk atau dua
model embedding.

## Pengaturan

Setiap basis pengetahuan memiliki **ukuran chunk** dan **overlap** sendiri (default 512 dan 64 token), yang dipakai untuk dokumen
yang Anda tambahkan setelahnya. Model embedding tidak dapat diubah setelah basis pengetahuan berisi dokumen.
