---
title: Modelos y builds
nav: Modelos y builds
description: Entiende la puntuación de compatibilidad, elige una opción de ejecución y un perfil de runtime, crea versiones de 4-bit y decide qué repositorios pueden ejecutar su propio código.
section: Using Noelle
order: 11
slug: models
---

## La puntuación de compatibilidad

Cada modelo recibe una puntuación de **0 a 100** para tu ordenador. La pestaña **Analysis** del Espacio de trabajo muestra cómo se
compone:

| Parte | Puntos | Qué comprueba |
|---|---|---|
| **Ajuste de memoria** | 40 | Si el build recomendado cabe en la memoria utilizable, con margen de sobra |
| **Runtime** | 20 | Si hay un motor para este modelo y este formato de archivo que funcione en tu dispositivo |
| **Precisión** | 15 | Si la precisión recomendada está lista o necesita un build único o un componente opcional |
| **Contexto** | 10 | Qué longitud de conversación o de documento puede manejar el modelo |
| **Confianza y acceso** | 15 | Si ejecuta su propio código Python, si tiene acceso restringido o si no tiene licencia |

Un modelo que no puede ejecutarse en absoluto en tu dispositivo queda limitado a una puntuación baja, sean cuales sean sus demás cualidades.

## ¿Cómo debería ejecutarlo?

La pestaña Analysis enumera todas las formas de ejecutar el modelo:

| Build | Motor | Dónde |
|---|---|---|
| FP16 / BF16 | Transformers | NVIDIA, Apple Silicon (FP32 en CPU) |
| 8-bit, 4-bit NF4 | Transformers + bitsandbytes | Solo NVIDIA |
| 4-bit AWQ, 4-bit GPTQ | Transformers | Solo NVIDIA (creado localmente) |
| 4-bit MLX | MLX | Apple Silicon (creado localmente) |
| GGUF Q4_K_M y otros archivos GGUF | llama.cpp | En todas partes |

Para cada uno ves la memoria que necesita, si cabe, la calidad esperada (referencia, casi sin pérdida, pérdida leve,
pérdida notable) y la velocidad. Las velocidades que hayas **medido** en esta máquina (en Comparar o en el Laboratorio de
Evaluación) sustituyen a las estimaciones. Cada fila indica también si el build está **listo**, si necesita un **build único**, si necesita un
**componente opcional** o si **no puede ejecutarse en este dispositivo**, junto con el motivo.

## Perfiles de runtime

El menú **Perfil** elige el build por ti:

| Perfil | Elige |
|---|---|
| **Equilibrado** | Precisión completa si cabe con holgura; si no, el mejor build de 4-bit para tu dispositivo |
| **Calidad** | El build de mayor precisión que cabe |
| **Rápido** | Los pesos más pequeños en el motor más rápido para tu dispositivo |
| **Poca memoria** | El menor consumo de memoria |
| **Contexto máximo** | Pesos pequeños para que quepa el contexto más largo posible |

## Crear versiones de 4-bit

Abre la pestaña **Optimizar** para crear una copia local de 4-bit: **4-bit MLX** en Apple Silicon, **GGUF Q4_K_M** con las
herramientas de llama.cpp, y **AWQ**, **GPTQ** o **NF4** en GPU NVIDIA. El nuevo build aparece en el menú **Build** y
en todas las demás páginas.

GGUF necesita las herramientas oficiales de llama.cpp. Noelle se ofrece a descargarlas la primera vez que las necesitas: muestra la
versión, el tamaño y el origen, te pregunta antes y verifica el checksum publicado. También puedes gestionarlas en
**Ajustes › Componentes**.

## Adaptadores LoRA

En los modelos de texto, la pestaña Optimizar puede acoplar adaptadores LoRA a un modelo cargado y cambiar entre ellos sin
volver a cargar los pesos base.

## Repositorios que ejecutan su propio código

Algunos repositorios incluyen archivos Python que se ejecutan al cargar el modelo. Noelle enumera esos archivos y los bloquea hasta
que tú decidas:

- **Permitir una vez**: solo durante esta sesión.
- **Confiar en el repositorio**: recordar este repositorio.
- **Confiar en el editor**: recordar todos los repositorios de esta organización.

Tu elección se aplica en todos los lugares donde se ejecuta el modelo: el Espacio de trabajo, Comparar, el Laboratorio de Evaluación, el modo Mission,
la línea de comandos y la API. **Revisar archivos** abre el código en huggingface.co; **Revocar** retira la confianza.
