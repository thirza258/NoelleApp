---
title: Registro de cambios
nav: Registro de cambios
description: Historial completo de versiones, nuevas capacidades y mejoras en cada versión de Noelle.
section: Reference
order: 32
slug: changelog
---

Aquí se documentan todos los cambios relevantes de Noelle Desktop AI Studio, la CLI, la API local y el ecosistema.
Las versiones siguen el [versionado semántico](https://semver.org/).

---

## Versión 1.2.0 — November 26, 2026

La versión 1.2.0 introduce comprobaciones previas de ejecutabilidad en el runtime, flujos de acceso a modelos restringidos, un manejo de errores más robusto en la interfaz, la base para flujos de trabajo de agentes autónomos y nuevos backends de servicios locales.

### Comprobación previa de ejecutabilidad y compatibilidad de modelos
* **Reglas de ejecutabilidad compartidas en Python puro**: se sustituyeron las heurísticas basadas solo en etiquetas por un motor de evaluación unificado (`noelle/runtime/runnability.py`) que se ejecuta tanto en la interfaz de escritorio como en el daemon del worker, fuera del proceso principal.
* **Anuncio de capacidades del worker**: el handshake `HELLO` del worker ahora publica `RUNTIME_CAPS` dinámicas, para que la interfaz refleje con precisión los aceleradores y las bibliotecas instalados.
* **Filtro «Se ejecuta en Noelle» en Discover**: se añadió un interruptor instantáneo en la página Discover para ocultar los modelos que no pueden ejecutarse en la máquina actual.
* **Insignias con el veredicto de ejecutabilidad**: cada tarjeta de modelo y cada cabecera de detalle muestran un veredicto muy claro (`Runs natively`, `Needs 4-bit build`, `CPU fallback`, `Requires newer runtime` o `Unsupported architecture`).
* **Códigos de fallo de carga tipados**: los fallos ahora se notifican con códigos claros (`UNSUPPORTED`, `NEEDS_NEWER_RUNTIME`, `GATED`) en lugar de trazas de pila sin procesar de las bibliotecas, y todas las rutas de caché del sistema de archivos local se sanean y se eliminan.

### Acceso a modelos restringidos y flujo de descarga
* **Comprobación previa de autenticación**: las solicitudes de descarga verifican el acceso con `HfApi.auth_check` antes de iniciar transferencias de varios gigabytes.
* **Estado terminal GATED**: se sustituyeron los bucles de reintento genéricos por un estado `GATED` dedicado y una acción inmediata **Abrir página del modelo** para aceptar los acuerdos de licencia o solicitar permisos del repositorio en Hugging Face.

### Diagnóstico de la interfaz y resistencia a errores
* **Componente compartido `ErrorLine`**: los errores de los modelos se presentan en un contenedor seleccionable, copiable y con ajuste de línea, con un botón **Abrir registros** integrado.
* **Protección del ciclo de vida de las notificaciones toast**: se vincularon los slots de descarga y los temporizadores de estado para evitar condiciones de carrera y cierres inesperados al cambiar rápidamente de pestaña en la interfaz.
* **Exportador de paquetes de diagnóstico**: servicio de diagnóstico integrado (`noelle/app/services/diagnostics.py`) que recopila el estado anonimizado del runtime, telemetría del dispositivo y extractos de los registros para la solución de problemas.

### Base del runtime de agentes autónomos
* **Analizador de repositorios**: se añadió `noelle/runtime/agent/repository_analyzer.py` para la inspección automatizada de código, el descubrimiento de dependencias y la planificación de tareas de agentes.
* **Planificador de entornos**: se creó `noelle/runtime/agent/environment_planner.py`, con verificación automatizada del entorno y bucles de resolución.
* **Fábrica de adaptadores de runtime**: se introdujeron interfaces de adaptador modulares (`noelle/runtime/adapters/`) para una ejecución de agentes extensible.

### Servicios centrales de la v1.2 y enrutamiento entre varios modelos
* **Almacén de conversaciones**: persistencia de conversaciones de varios turnos basada en SQLite (`noelle/app/services/conversation_store.py`).
* **Comprobador de actualizaciones en segundo plano**: avisos de actualización que respetan la privacidad, para la aplicación de escritorio y los modelos descargados del Hub (`noelle/app/services/update_checker.py`), limitados estrictamente a intervalos de 24 horas y desactivados cuando el modo solo local está activo.
* **Descubrimiento de modelos externos**: busca y registra modelos locales de Ollama y LM Studio (`noelle/app/services/external_models.py`).
* **Gestión de proveedores y registro de costes**: controla el coste de las consultas y las cuotas de tokens en backends locales y remotos (`noelle/app/services/provider_manager.py`, `noelle/app/services/cost_ledger.py`).
* **Enrutador inteligente de modelos**: dirige automáticamente las tareas entrantes al mejor modelo disponible según su capacidad y su coste (`noelle/app/services/model_router.py`).

### Verificación y pruebas
* Matriz completa de fixtures de prueba que cubre todas las familias de checkpoints compatibles: ASR (CTranslate2, NeMo), difusión (archivo único, SD), embeddings (Model2Vec, Sentence-Transformers), texto (GGUF, ONNX, Transformers), TTS (Kokoro, OmniVoice, Stable Audio 3) y visión/VLM.
* Suites de regresión de extremo a extremo y unitarias para la estabilidad del ciclo de vida de la interfaz de escritorio.

---

## Versión 1.1.1 — November 25, 2026

La versión 1.1.1 incorpora compatibilidad con PyTorch CUDA 13.2 en Windows y telemetría de alta precisión para nodos de baja latencia.

### Rendimiento y builds de hardware
* **CUDA 13.2 para Windows**: se actualizaron los paquetes del instalador independiente de Windows con wheels de PyTorch CUDA 13.2 (`cu132`) para CPython 3.11–3.14.
* **Huella optimizada en Linux**: se mantiene una distribución ligera y optimizada para CPU en las versiones de Linux, para que las descargas sigan por debajo de 2 GB.
* **Telemetría de alta precisión en Windows**: la medición de la latencia de los nodos en Windows pasó de `time.monotonic()` (resolución de ~15.6 ms) a `time.perf_counter()`, para obtener una precisión de perfilado de microsegundos.

---

## Versión 1.1.0 — November 25, 2026

La versión 1.1.0 añade el estudio de flujos de trabajo de IA híbrida (nube + local), un modelado completo de los costes económicos y laboratorios de evaluación adversarial de modelos.

### Estudio de flujos de trabajo de IA híbrida (nube + local)
* **Lienzo visual de flujos de trabajo**: espacio de trabajo gráfico basado en nodos (`noelle/workflow/`) que permite montar pipelines de varias etapas combinando nodos de LLM, embeddings, voz a texto, síntesis de voz, visión y RAG.
* **Detección de ciclos y validación del grafo**: grafo de ejecución topológico estricto con detección instantánea de ciclos.
* **Modo solo local con cero salida de datos**: barrera de privacidad integrada que garantiza que los pipelines locales sensibles nunca transmitan datos ni tokens más allá de los límites hacia redes externas.
* **Motor de proveedores unificado**: cambia o encadena nodos sin fricciones entre modelos locales, OpenAI y backends de OpenRouter (`noelle/providers/`).
* **Telemetría en tiempo real**: seguimiento de la latencia por nodo y de extremo a extremo, perfilado de la asignación de VRAM y precios de los tokens calculados con las tarifas actuales de los proveedores.

### Asesor de decisiones financieras y contabilidad de costes
* **Asesor de costes**: motor de análisis financiero integrado (`noelle/services/cost_advisor.py`) que calcula el número de consultas del punto de equilibrio, el coste total de propiedad (TCO) y los plazos de amortización de la inversión de capital, comparando la inversión en hardware local con las tarifas de las API en la nube.

### Laboratorios de evaluación adversarial
* **Generadores de pruebas adversariales**: se crearon generadores para dominios de evaluación exigentes (`noelle/evaluation/generators/`), entre ellos síntesis TTS de importes en moneda indonesia y jerga técnica, puntuación de la tasa de error por palabra/carácter (WER/CER) de STT basada en la distancia de Levenshtein y benchmarks de recuperación con embeddings densos.
* **Laboratorios por dominio**: se añadieron el Laboratorio A/B de audio (`audio_ab_lab.py`) y el Laboratorio de embeddings (`embedding_lab.py`).

### Herramientas de flujos de trabajo en la CLI
* Se añadieron interfaces de línea de comandos para la automatización sin interfaz gráfica:
  * `noelle workflow run`: ejecuta pipelines de flujos de trabajo sin interfaz gráfica en CI o en scripts.
  * `noelle workflow test-gen`: sintetiza datasets de prueba adversariales reproducibles.
  * `noelle workflow advisor`: ejecuta el análisis financiero del punto de equilibrio desde la línea de comandos.

### Refuerzo del sistema
* **Persistencia atómica de los ajustes**: se implementaron escrituras atómicas de la configuración con fsync para evitar daños en los datos durante apagados inesperados.
* **Cargas útiles IPC acotadas**: se protegieron las comunicaciones IPC de ZeroMQ frente a desbordamientos del búfer causados por mensajes demasiado grandes.
* **Terminación ordenada de los procesos hijo**: cierre limpio de los subprocesos de descarga y extracción.
* **Registro de excepciones no controladas de Qt**: registro centralizado de errores para las excepciones de PySide6 no capturadas.

---

## Versión 1.0.1 — November 23–24, 2026

La versión 1.0.1 estrenó el portal de documentación, los canales de distribución oficiales, el refuerzo de la seguridad y los metadatos de descubrimiento para agentes.

### Documentación y portal web
* **Documentación oficial**: se publicaron 14 guías completas en `noelle.nevatal.id` sobre configuración, cuantización, evaluación, RAG, API, MCP y solución de problemas.
* **Generador de sitio automatizado**: generador de sitios estáticos propio (`landing/build.py`) con generación automática del sitemap, sincronización del tema y compilación de la navegación.
* **Distribución en SourceForge**: se configuraron mirrors de distribución oficiales en SourceForge para los instaladores `.exe` de Windows, `.pkg`/`.dmg` de macOS y `.deb` de Linux.

### Descubrimiento y estándares para agentes de IA
* **Agent Cards y catálogos**: se añadieron metadatos de descubrimiento conformes a los RFC, como `.well-known/agent-card.json`, `ai-catalog.json`, `api-catalog` y manifiestos del servidor de autorización OAuth.
* **Resumen de contexto para LLM**: se añadió una especificación de la arquitectura y del uso legible por máquinas mediante `llms.txt`.
* **Integración de WebMCP**: definiciones de herramientas MCP accesibles desde la web para agentes que funcionan en el navegador.

### Seguridad y empaquetado de la plataforma
* **Refuerzo de la seguridad de la API local**: se añadió `HostGuardMiddleware`, que bloquea los ataques de DNS rebinding restringiendo las cabeceras `Host` a direcciones de loopback (`127.0.0.1`, `localhost`, `[::1]`). Se exige un content-type `application/json` estricto para bloquear las peticiones POST simples entre sitios.
* **Corrección de Unicode en Windows**: se resolvieron problemas de codificación UTF-8 en la línea de comandos del lanzador PyInstaller de Windows.
* **Identidad visual del ecosistema**: se aplicó la paleta del tema amarillo de Nevatal en la aplicación de escritorio y en la documentación.

---

## Versión 1.0.0 — November 23, 2026

Primera versión principal de Noelle Desktop AI Studio, que convierte el proyecto en un banco de trabajo local para modelos de IA abiertos.

### Arquitectura de Desktop AI Studio
* **Interfaz de escritorio nativa con PySide6**: interfaz de escritorio moderna con temas claro, oscuro y adaptado al sistema. El proceso de la interfaz nunca importa frameworks pesados de aprendizaje automático, lo que garantiza que responda con fluidez.
* **Worker ZeroMQ aislado**: daemon worker dedicado que se comunica por IPC de loopback con autenticación mediante token de sesión. Incluye una cola de un solo carril de GPU, comprobaciones previas de VRAM, expulsión de caché LRU y contención de los errores por falta de memoria.
* **Ejecución con varios motores**: aceleración nativa con Hugging Face Transformers (CUDA, MPS, CPU), llama.cpp (GGUF), MLX (Metal en Apple Silicon), Diffusers y Sentence-Transformers.

### Estudios y funciones principales
* **Hub Discover**: explorador de modelos con puntuación instantánea de compatibilidad con el hardware (escala de 0 a 100), filtros por modalidad y búsqueda.
* **Espacio de trabajo y análisis del modelo**: desglose detallado del ajuste de memoria, las ventajas y desventajas de cada precisión (FP16, INT8, NF4, AWQ, GPTQ, GGUF), los límites de la ventana de contexto y controles de confianza para los repositorios que incluyen código Python propio.
* **Playgrounds interactivos**: bancos de pruebas integrados para chat, preguntas y respuestas sobre imágenes, detección de objetos, voz a texto (ASR), síntesis de voz (TTS), difusión de texto a imagen y embeddings.
* **Estudio RAG (lienzo de Conocimiento)**: ingesta local de documentos (PDF, DOCX, Markdown, código), embeddings vectoriales y búsqueda semántica con `sqlite-vec`, con evaluación de la precisión de la recuperación (tasa de aciertos, MRR, nDCG@k).
* **Modo Mission**: planificador de alto nivel que convierte los requisitos de un proyecto expresados en lenguaje natural en recomendaciones de hardware y de modelos de IA local a medida.
* **Laboratorio de Evaluación**: 8 datasets de benchmark integrados, puntuación local determinista, seguimiento histórico de experimentos y control de regresiones mediante `noelle eval`.
* **Integración de llama.cpp**: cuantización e inferencia GGUF integradas, con verificación automatizada de los binarios y comprobaciones de integridad SHA-256.
* **Servidor de API local compatible con OpenAI**: endpoints `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/images/generations` y `/v1/models`, listos para sustituir a los originales sin cambios, que escuchan en `http://127.0.0.1:8765/v1`.
* **Model Context Protocol (MCP)**: servidor MCP nativo por stdio (`noelle mcp`) para Claude Code, Cursor y la integración con herramientas de desarrollo.
