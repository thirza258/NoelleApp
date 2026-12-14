---
title: Server MCP
nav: Server MCP
description: Izinkan Claude Code, Cursor, dan agen lain menggunakan model lokal, basis pengetahuan, dan pencarian Hugging Face Anda melalui Model Context Protocol.
section: Developers
order: 21
slug: mcp
---

`noelle mcp` menjalankan server [Model Context Protocol](https://modelcontextprotocol.io), sehingga agen coding seperti
Claude Code dan Cursor dapat menggunakan Noelle sebagai sekumpulan alat.

## Penyiapan

**Claude Code:**

```bash
claude mcp add noelle -- noelle mcp
```

**Klien lain (Cursor, Claude Desktop, …):** jalankan `noelle mcp --print-config` dan tempelkan JSON yang dicetaknya ke
konfigurasi MCP klien tersebut. JSON itu berisi perintah yang tepat untuk instalasi Anda, misalnya:

```json
{
  "mcpServers": {
    "noelle": { "command": "/Applications/Noelle.app/Contents/MacOS/Noelle", "args": ["mcp"] }
  }
}
```

Perintah `noelle` sudah ada di path Anda setelah memasang paket Linux. Di macOS, gunakan
`/Applications/Noelle.app/Contents/MacOS/Noelle`, dan di Windows, gunakan `Noelle.exe` di folder instalasi Anda.

## Alat

| Alat | Fungsinya |
|---|---|
| `hardware_info` | Akselerator, memori yang dapat dipakai, bandwidth memori, dan engine yang terpasang di komputer Anda |
| `list_local_models` | Model yang diunduh atau dibuat di Noelle |
| `search_models` | Pencarian Hugging Face dengan skor kecocokan untuk mesin ini |
| `inspect_model` | Semua isi tab Analisis: opsi jalankan, rekomendasi, konteks, kecepatan |
| `chat` | Chat completion dengan model lokal (`"model": "auto"` membiarkan Noelle memilih) |
| `embed` | Vektor embedding dari model embedding lokal |
| `list_knowledge_bases`, `query_knowledge_base` | Mencari di basis pengetahuan Anda |

`chat`, `embed`, dan alat pengetahuan berjalan melalui [API lokal](docs:api), jadi **mulai server** di halaman API
terlebih dahulu. Jika Anda mengatur kunci API, server MCP membacanya dari pengaturan Noelle.

## Privasi

Server MCP hanya berkomunikasi dengan server API di komputer ini — server ini menolak alamat lain — dan tidak pernah mencatat
prompt atau kunci API Anda di log. Server ini tidak dapat mengunduh, menghapus, atau menjalankan apa pun di luar alat-alat ini.
