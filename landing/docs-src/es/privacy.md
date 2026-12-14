---
title: Privacidad y seguridad
nav: Privacidad y seguridad
description: Cómo garantiza Noelle un procesamiento 100 % local, cero telemetría, un almacenamiento seguro de credenciales y transparencia en la red.
section: Reference
order: 30
slug: privacy
---

**Fecha de entrada en vigor:** 1 de noviembre de 2026 &bull; **Versión:** 1.1  
**Proyecto:** Noelle ([noelle.nevatal.id](https://noelle.nevatal.id)) &bull; **Ecosistema:** [nevatal.id](https://nevatal.id)

Noelle se basa en el principio de **soberanía local de los datos**: tus prompts, documentos, embeddings y respuestas generadas **nunca salen de tu ordenador**.

---

## 1. Límite local de los datos y garantía de soberanía

Noelle es un laboratorio de modelos de escritorio y una puerta de enlace de inferencia 100 % locales. A diferencia de las plataformas de IA en la nube y de los proveedores de software como servicio, que transmiten tus datos sensibles por internet:

- **Inferencia local:** toda la generación, los resúmenes y las respuestas de chat de los modelos se ejecutan directamente en tu hardware local (CPU/GPU) mediante runtimes nativos aislados (como llama.cpp y backends locales).
- **Conocimiento y documentos locales:** los archivos, PDF, notas o bases de código que indexes para RAG (Retrieval-Augmented Generation, generación aumentada por recuperación) se dividen en fragmentos y se convierten en embeddings dentro de índices vectoriales locales almacenados en tu propio disco.
- **Cero fugas de prompts:** ningún prompt, fragmento de documento, transcripción de chat ni métrica de evaluación se envía nunca a proveedores externos de IA en la nube (como OpenAI, Anthropic u OpenRouter), salvo que configures deliberadamente proveedores remotos externos.
- **Cero telemetría y seguimiento:** Noelle **no contiene telemetría**, ni rastreadores de analítica, ni píxeles publicitarios, y no requiere ninguna cuenta. Además, Noelle desactiva expresamente la telemetría en segundo plano de las bibliotecas de Python de terceros (como la telemetría del Hugging Face Hub).

---

## 2. Qué se transmite por la red

Noelle se comunica con redes externas exclusivamente para operaciones que tú inicias de forma explícita:

| Operación | Destino | Datos enviados | Seguridad y verificación |
|---|---|---|---|
| **Explorar Discover** | `huggingface.co` | Palabras clave de búsqueda de modelos y solicitudes de metadatos | HTTPS cifrado; solicitudes anónimas |
| **Descargar modelos** | `huggingface.co` | Solicitudes GET estándar de los archivos de pesos de los modelos | HTTPS; verificación con los checksums SHA256 publicados |
| **Modelos con acceso restringido o limitado** | `huggingface.co` | Tu token personal de acceso de usuario de Hugging Face | Se transmite de forma segura por HTTPS solo cuando se autoriza |
| **Componentes opcionales** | `github.com` | Solicitudes GET de las versiones oficiales de llama.cpp | Confirmación explícita del usuario; checksums validados antes de la ejecución |
| **Búsqueda web en el chat (opcional)** | SearXNG configurado por el usuario | Cadenas de consulta de búsqueda | Se dirige únicamente a tu endpoint privado y autoalojado de SearXNG |

**No hay ninguna descarga en segundo plano automática ni no solicitada**. Las herramientas opcionales y las actualizaciones del runtime siempre muestran el tamaño del archivo, el repositorio de origen, la ruta de destino y el checksum SHA256, y requieren tu confirmación manual.

---

## 3. Aislamiento del runtime y de los procesos

Los modelos se ejecutan en un subproceso dedicado y aislado, separado de la interfaz de usuario principal:

- **Modo sin conexión obligatorio:** el proceso del runtime se inicia con el modo sin conexión de Hugging Face activado (`HF_HUB_OFFLINE=1`), lo que garantiza que no pueda establecer conexiones salientes no autorizadas durante la inferencia.
- **Aislamiento del token:** el proceso del runtime **nunca recibe tu token de API de Hugging Face** ni las credenciales del sistema.
- **Comunicación local entre procesos:** la comunicación entre la aplicación de escritorio y el servicio worker se limita a localhost y usa un token efímero por sesión, generado de forma criptográficamente aleatoria.

---

## 4. Gestión de credenciales y secretos

- **Almacenes de credenciales del sistema operativo:** tus tokens de acceso de usuario de Hugging Face y las claves de API opcionales se guardan exclusivamente en el almacenamiento seguro de credenciales nativo de tu sistema operativo:
  - **macOS:** Keychain Services
  - **Windows:** Administrador de credenciales de Windows
  - **Linux:** Secret Service API (Freedesktop Secret Service / Keyring)
- **Sin fugas en texto plano:** las credenciales nunca se escriben en archivos de configuración en texto plano, registros de depuración ni volcados de memoria tras un fallo.

---

## 5. Seguridad de la API local y protección contra DNS rebinding

Noelle incluye un servidor HTTP local compatible con OpenAI para integraciones de desarrolladores (CLI, MCP y agentes de programación externos):

- **Enlace a localhost:** se enlaza exclusivamente a las interfaces de loopback (`127.0.0.1` y `::1`).
- **Validación de la cabecera Host:** rechaza cualquier petición HTTP cuya cabecera `Host` no coincida con `127.0.0.1`, `localhost` o `[::1]`, lo que neutraliza los ataques de DNS rebinding procedentes de sitios web maliciosos.
- **Content-Type obligatorio:** los endpoints exigen estrictamente cabeceras `Content-Type: application/json` para impedir envíos de formularios entre orígenes.
- **Autenticación opcional con clave de API:** se puede configurar un token bearer local opcional para restringir el acceso a la API desde otros programas sin privilegios del sistema local.

---

## 6. Salvaguardas para la ejecución de código de los modelos

Algunos repositorios de modelos de Hugging Face distribuyen scripts de Python personalizados que se ejecutan (`trust_remote_code=True`). Noelle bloquea por defecto la ejecución automatizada de código arbitrario de los repositorios:

- La ejecución de código remoto queda en cuarentena hasta que lo revises y concedas permiso de forma explícita.
- Los permisos pueden concederse una sola vez, recordarse por repositorio o concederse por editor. Consulta [Modelos y builds](docs:models#repositories-that-run-their-own-code).

---

## 7. Sitio web, cookies y registros del servidor (página principal y documentación)

Cuando visitas el sitio web de Noelle ([noelle.nevatal.id](https://noelle.nevatal.id)):

- **Sin cookies ni rastreadores:** no usamos cookies publicitarias, analítica de terceros (como Google Analytics) ni balizas de seguimiento entre sitios.
- **Almacenamiento local:** el sitio web usa el `localStorage` del navegador únicamente para conservar tu preferencia de tema (`light` o `dark`).
- **Registros de acceso del servidor:** nuestro servidor web Nginx autoalojado guarda registros de conexión transitorios estándar (dirección IP, agente de usuario, fecha y hora de la petición) exclusivamente para la mitigación de ataques DDoS, el almacenamiento en caché y el diagnóstico del rendimiento. Estos registros nunca se combinan con identificadores personales ni se comparten con terceros.

---

## 8. Conservación de datos, portabilidad y derechos del usuario

Como todos los datos residen localmente en tu hardware, conservas el 100 % del control sobre tus recursos:

- **Pesos de los modelos y caché:** puedes eliminar los modelos descargados o cuantizaciones concretas directamente desde la pestaña Almacenamiento de la aplicación o borrando `~/.cache/noelle/`.
- **Historiales de chat y evaluaciones:** las ejecuciones de benchmarks y las sesiones de conversación pueden borrarse o exportarse en formatos estándar en cualquier momento.
- **Eliminación de credenciales:** puedes revocar o borrar al instante los tokens de Hugging Face guardados mediante el asistente de configuración o el gestor de credenciales de tu sistema operativo.

---

## 9. Contacto y consultas

Noelle es un proyecto de código abierto publicado bajo la Licencia MIT dentro del ecosistema **[nevatal.id](https://nevatal.id)**. Consulta también nuestros [Términos del servicio](docs:terms).

Para consultas sobre privacidad, notificaciones de vulnerabilidades de seguridad o preguntas sobre esta implementación, ponte en contacto con nosotros directamente en:  
📧 **[nevatalapp@gmail.com](mailto:nevatalapp@gmail.com)**
