---
title: Instalar Noelle
nav: Instalar
description: Instala Noelle en macOS, Windows o Linux, ejecuta el asistente de configuración y añade un token de Hugging Face.
section: Get started
order: 2
slug: install
---

Noelle se distribuye como un instalador normal para cada plataforma. Consigue la última versión en la
[página de descarga](download:), que elige el archivo adecuado para tu sistema, o explora
[todos los instaladores y versiones anteriores](files:) en la [página del proyecto en SourceForge](https://sourceforge.net/projects/noelleapp/).

## Requisitos del sistema

| | Mínimo | Recomendado |
|---|---|---|
| **macOS** | macOS 13 en Apple Silicon (M1 o posterior) | 16 GB de memoria unificada |
| **Windows** | Windows 10 u 11, 64-bit | GPU NVIDIA con 8 GB+ de VRAM |
| **Linux** | Ubuntu 22.04 / Debian 12, 64-bit | GPU NVIDIA con 8 GB+ de VRAM |
| **Memoria** | 8 GB (modelos pequeños) | Con 16 GB se ejecutan modelos de 7 mil millones de parámetros en 4-bit |
| **Disco** | 10 GB libres | 50 GB+ si guardas varios modelos |

La GPU es opcional. Sin ella, Noelle ejecuta modelos más pequeños en la CPU y te avisa de antemano qué modelos irían
lentos.

## macOS

1. Abre `Noelle-1.1.1-macos-arm64.pkg` y sigue los pasos. Elige **Instalar solo para mí** si no tienes
   contraseña de administrador.
2. O abre el `.dmg` y arrastra **Noelle** a **Aplicaciones**.
3. La primera vez que abras Noelle, puede que macOS diga que no puede verificar al desarrollador. Abre **Ajustes del Sistema ›
   Privacidad y seguridad**, desplázate hacia abajo y haz clic en **Abrir igualmente**.

## Windows

1. Ejecuta `Noelle-1.1.1-windows-x64-setup.exe`.
2. Si SmartScreen muestra «Windows protegió su PC», haz clic en **Más información › Ejecutar de todas formas**.
3. El asistente te permite pegar un token de Hugging Face (opcional) y crea un acceso directo en el menú Inicio.

## Linux

```bash
sudo apt install ./noelle_1.1.1_amd64.deb
```

Después abre **Noelle AI Studio** desde el menú de aplicaciones. El archivo `.tar.gz` es una alternativa portátil: descomprímelo y
ejecuta `Noelle/Noelle`.

## El asistente de configuración

La primera vez que inicias Noelle, el asistente de configuración te guía en tres pasos. Puedes volver a ejecutarlo cuando quieras desde
**Ajustes › Acerca de** o con `noelle setup`.

1. **Token de Hugging Face** (opcional): solo hace falta para modelos con acceso restringido, como algunas versiones de Llama. Se guarda en
   el llavero del sistema (Llavero en macOS, Administrador de credenciales en Windows, Secret Service en Linux), nunca en un archivo.
2. **Comprobación de hardware**: qué pueden ejecutar tu GPU y tu memoria.
3. **Descargas opcionales**: las herramientas de llama.cpp para modelos GGUF y un pequeño modelo de chat para empezar. No se
   descarga nada a menos que lo marques.

## Desinstalar

- **macOS:** elimina **Noelle** de Aplicaciones (o de `~/Applications`).
- **Windows:** **Configuración › Aplicaciones › Aplicaciones instaladas › Noelle › Desinstalar**.
- **Linux:** `sudo apt remove noelle`.

Tus ajustes, experimentos y bases de conocimiento están en `~/.noelle`, y los modelos descargados, en la caché compartida de Hugging
Face (`~/.cache/huggingface`). Borra también esas carpetas si quieres eliminarlo todo; consulta
[Almacenamiento](docs:storage).

## Ejecutar desde el código fuente

```bash
git clone https://github.com/thirza258/NoelleApp
cd NoelleApp
python3 -m venv .venv
.venv/bin/pip install -e ".[all]"
.venv/bin/python -m noelle
```

Se necesita Python 3.11 o posterior. En sistemas con NVIDIA, instala primero la versión de PyTorch con CUDA.
