---
title: Términos del servicio
nav: Términos del servicio
description: Términos del servicio, normas de uso aceptable, condiciones de la licencia de código abierto y exenciones de responsabilidad de Noelle.
section: Reference
order: 31
slug: terms
---

**Fecha de entrada en vigor:** 1 de noviembre de 2026 &bull; **Versión:** 1.1  
**Proyecto:** Noelle ([noelle.nevatal.id](https://noelle.nevatal.id)) &bull; **Ecosistema:** [nevatal.id](https://nevatal.id)

Estos Términos del servicio (los «Términos») rigen tu uso de la aplicación de escritorio Noelle, de los servicios locales de runtime, de las API para desarrolladores y del sitio web de documentación.

---

## 1. Aceptación de los Términos y licencia de código abierto

Noelle es software libre y de código abierto distribuido bajo la **[Licencia MIT](https://opensource.org/licenses/MIT)**. Al descargar, compilar, instalar o utilizar Noelle, aceptas estos Términos. Si no estás de acuerdo con ellos, no utilices la aplicación ni el sitio web.

El código fuente es de acceso público y puede inspeccionarse en [GitHub](source:). Tu derecho a inspeccionar, bifurcar, modificar y redistribuir la aplicación está garantizado por la Licencia MIT.

---

## 2. Arquitectura local y alcance operativo

Noelle se proporciona como un laboratorio de modelos en el propio dispositivo y una puerta de enlace de inferencia local:

- **Ejecución local:** la ejecución de modelos, la cuantización, las evaluaciones comparativas y los embeddings vectoriales funcionan en tu propio hardware informático.
- **Utilidad pública no comercial:** el proyecto se publica de forma gratuita y sin ánimo de lucro para desarrolladores, investigadores y estudiantes.
- **Sin obligación de cuenta:** no tienes que crear una cuenta, registrar datos personales ni proporcionar telemetría para usar Noelle.

---

## 3. Normas de uso aceptable

Te comprometes a utilizar Noelle de conformidad con todas las leyes locales, nacionales e internacionales aplicables. En concreto, te comprometes a **NO** utilizar Noelle ni sus API locales para desarrolladores para:

1. **Cargas maliciosas y ciberataques:** generar, optimizar o distribuir malware, ransomware, cargas útiles de exploits o scripts maliciosos.
2. **Contenido engañoso y acoso:** llevar a cabo campañas de phishing, deepfakes no consentidos, campañas difamatorias automatizadas o acoso.
3. **Interrupción de infraestructuras:** iniciar ataques de denegación de servicio (DoS), sondeos de red no autorizados o scraping automatizado abusivo contra el sitio web de documentación de Noelle o contra mirrors de paquetes de terceros.
4. **Infracción de licencias:** ignorar las restricciones específicas establecidas por los editores de los modelos (p. ej., Llama Community License, los términos de DeepSeek o las licencias de Mistral AI).

---

## 4. Modelos, código y repositorios de terceros

Noelle se conecta con registros de ecosistemas abiertos para facilitar el descubrimiento y la descarga de modelos:

- **Hugging Face Hub:** al explorar o descargar pesos de modelos de `huggingface.co`, eres responsable de cumplir los [Términos del servicio de Hugging Face](https://huggingface.co/terms-of-service) y las licencias individuales que especifique cada repositorio de modelos.
- **Ejecución de código de modelos personalizado:** los repositorios que distribuyen scripts de Python ejecutables (`trust_remote_code=True`) entrañan riesgos de seguridad inherentes. Noelle pone en cuarentena el código personalizado hasta que autorices explícitamente su ejecución. Asumes toda la responsabilidad por ejecutar scripts escritos por la comunidad. Consulta [Modelos y builds](docs:models#repositories-that-run-their-own-code).
- **Binarios de llama.cpp:** los binarios nativos opcionales para ejecutar modelos se descargan de las versiones oficiales publicadas en GitHub solo tras tu confirmación directa.

---

## 5. Propiedad intelectual y titularidad de los resultados del usuario

- **Prompts y datasets:** conservas la plena titularidad y los derechos de propiedad intelectual sobre todos los prompts, documentos, datasets y benchmarks de evaluación personalizados que crees o importes en Noelle.
- **Generaciones de los modelos:** con sujeción a las licencias subyacentes de los modelos de IA que ejecutes, todo el texto, el código, los embeddings y los pesos LoRA ajustados que se produzcan localmente en tu hardware te pertenecen.
- **Ninguna reclamación por parte de Noelle:** Noelle no reclama ninguna titularidad, regalía ni derecho de licencia sobre el contenido generado mediante tus despliegues locales.

---

## 6. Exención de garantías

NOELLE Y SU DOCUMENTACIÓN ADJUNTA SE PROPORCIONAN **«TAL CUAL»** Y **«SEGÚN DISPONIBILIDAD»**, SIN GARANTÍA DE NINGÚN TIPO, EXPRESA O IMPLÍCITA, INCLUIDAS, ENTRE OTRAS, LAS GARANTÍAS DE COMERCIABILIDAD, IDONEIDAD PARA UN FIN DETERMINADO, TITULARIDAD Y NO INFRACCIÓN.

Los modelos de IA son sistemas de software probabilísticos. Los operadores y mantenedores de Noelle no garantizan que las respuestas de los modelos, las puntuaciones de los benchmarks o los resultados de diagnóstico estén libres de errores, se proporcionen sin interrupciones o sean adecuados para la toma de decisiones críticas de carácter médico, jurídico o financiero.

---

## 7. Limitación de responsabilidad

EN NINGÚN CASO LOS AUTORES, LOS TITULARES DE LOS DERECHOS DE AUTOR NI LOS OPERADORES DEL ALOJAMIENTO SERÁN RESPONSABLES DE NINGUNA RECLAMACIÓN, DAÑO U OTRA RESPONSABILIDAD, YA SEA EN UNA ACCIÓN CONTRACTUAL, EXTRACONTRACTUAL O DE OTRO TIPO, QUE SURJA DEL SOFTWARE, DEL USO DE MODELOS LOCALES O REMOTOS O DE LA IMPOSIBILIDAD DE USAR EL SERVICIO, O QUE GUARDE RELACIÓN CON ELLOS.

---

## 8. Modificaciones de los Términos

Nos reservamos el derecho a revisar o actualizar estos Términos para reflejar mejoras en la arquitectura o cambios en las normas legales. Las versiones actualizadas se publicarán en [noelle.nevatal.id/docs/terms/](https://noelle.nevatal.id/docs/terms/) con una nueva fecha de entrada en vigor.

---

## 9. Política de privacidad

Nuestros principios de protección de datos, los límites del aislamiento de procesos y las medidas de seguridad de las credenciales se detallan en nuestra [Política de privacidad](docs:privacy).

---

## 10. Contacto y avisos legales

Para consultas legales, aclaraciones sobre los términos o informes de cumplimiento normativo, ponte en contacto con:  
📧 **[nevatalapp@gmail.com](mailto:nevatalapp@gmail.com)**
