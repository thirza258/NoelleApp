"""Hub pipeline tags -> Noelle modality families. Pure Python (shared with the UI)."""

from __future__ import annotations

from dataclasses import dataclass

# family -> playground used by the workspace page
TEXT = "text"
VISION = "vision"
DETECTION = "detection"
CLASSIFICATION = "classification"
ASR = "asr"
TTS = "tts"
DIFFUSION = "diffusion"
EMBEDDING = "embedding"

TASK_FAMILIES: dict[str, str] = {
    "text-generation": TEXT,
    "text2text-generation": TEXT,
    "conversational": TEXT,
    "summarization": TEXT,
    "translation": TEXT,
    "image-text-to-text": VISION,
    "image-to-text": VISION,
    "visual-question-answering": VISION,
    "document-question-answering": VISION,
    "video-text-to-text": VISION,
    "object-detection": DETECTION,
    "image-classification": CLASSIFICATION,
    "automatic-speech-recognition": ASR,
    "text-to-speech": TTS,
    "text-to-audio": TTS,
    "text-to-image": DIFFUSION,
    "image-to-image": DIFFUSION,
    "unconditional-image-generation": DIFFUSION,
    "sentence-similarity": EMBEDDING,
    "feature-extraction": EMBEDDING,
}

# Human-readable task names for model cards and detail pages.
TASK_LABELS: dict[str, str] = {
    "text-generation": "Text generation",
    "text2text-generation": "Text generation",
    "conversational": "Chat",
    "summarization": "Summarization",
    "translation": "Translation",
    "image-text-to-text": "Vision chat",
    "image-to-text": "Image to text",
    "visual-question-answering": "Visual Q&A",
    "document-question-answering": "Document Q&A",
    "video-text-to-text": "Video chat",
    "object-detection": "Object detection",
    "image-classification": "Image classification",
    "automatic-speech-recognition": "Speech recognition",
    "text-to-speech": "Text to speech",
    "text-to-audio": "Text to audio",
    "text-to-image": "Image generation",
    "image-to-image": "Image to image",
    "unconditional-image-generation": "Image generation",
    "sentence-similarity": "Embeddings",
    "feature-extraction": "Embeddings",
}


@dataclass(frozen=True)
class Modality:
    key: str
    label: str
    pipeline_tags: tuple[str, ...]
    description: str


# Discovery sidebar categories (PRD section 3).
MODALITIES: tuple[Modality, ...] = (
    Modality("text", "Text & Language", ("text-generation",),
             "Causal language models, instruction-following and chat."),
    Modality("vision", "Vision & Multimodal",
             ("image-text-to-text", "object-detection", "image-classification", "image-to-text"),
             "Vision-language models, OCR, detection and classification."),
    Modality("audio", "Audio & Speech", ("automatic-speech-recognition", "text-to-speech", "text-to-audio"),
             "Speech recognition and speech synthesis."),
    Modality("diffusion", "Diffusion & Synthesis", ("text-to-image", "image-to-image"),
             "Text-to-image and image-to-image pipelines."),
    Modality("embeddings", "Embeddings", ("sentence-similarity", "feature-extraction"),
             "Sentence embeddings for search and retrieval."),
)

MODALITY_BY_KEY = {m.key: m for m in MODALITIES}


def task_family(pipeline_tag: str | None) -> str | None:
    if not pipeline_tag:
        return None
    return TASK_FAMILIES.get(pipeline_tag)


def _translated_task_labels() -> dict[str, str]:
    """TASK_LABELS in the interface language (English outside the desktop app)."""
    from noelle.app.i18n import tr

    text_generation = tr("tasks.text_generation", "Text generation")
    image_generation = tr("tasks.image_generation", "Image generation")
    embeddings = tr("tasks.embeddings", "Embeddings")
    return {
        "text-generation": text_generation,
        "text2text-generation": text_generation,
        "conversational": tr("tasks.chat", "Chat"),
        "summarization": tr("tasks.summarization", "Summarization"),
        "translation": tr("tasks.translation", "Translation"),
        "image-text-to-text": tr("tasks.vision_chat", "Vision chat"),
        "image-to-text": tr("tasks.image_to_text", "Image to text"),
        "visual-question-answering": tr("tasks.visual_qa", "Visual Q&A"),
        "document-question-answering": tr("tasks.document_qa", "Document Q&A"),
        "video-text-to-text": tr("tasks.video_chat", "Video chat"),
        "object-detection": tr("tasks.object_detection", "Object detection"),
        "image-classification": tr("tasks.image_classification", "Image classification"),
        "automatic-speech-recognition": tr("tasks.speech_recognition", "Speech recognition"),
        "text-to-speech": tr("tasks.text_to_speech", "Text to speech"),
        "text-to-audio": tr("tasks.text_to_audio", "Text to audio"),
        "text-to-image": image_generation,
        "image-to-image": tr("tasks.image_to_image", "Image to image"),
        "unconditional-image-generation": image_generation,
        "sentence-similarity": embeddings,
        "feature-extraction": embeddings,
    }


def task_label(pipeline_tag: str | None) -> str | None:
    """Human-readable name for a Hub pipeline tag (``text-to-speech`` → ``Text to speech``)."""
    if not pipeline_tag:
        return None
    if pipeline_tag in TASK_LABELS:
        return _translated_task_labels().get(pipeline_tag, TASK_LABELS[pipeline_tag])
    return pipeline_tag.replace("-", " ").replace("_", " ").capitalize()


def modality_description(key: str) -> str:
    """The Discover subtitle for a modality, in the interface language."""
    from noelle.app.i18n import tr

    descriptions = {
        "text": tr("tasks.modality_text", "Causal language models, instruction-following and chat."),
        "vision": tr("tasks.modality_vision", "Vision-language models, OCR, detection and classification."),
        "audio": tr("tasks.modality_audio", "Speech recognition and speech synthesis."),
        "diffusion": tr("tasks.modality_diffusion", "Text-to-image and image-to-image pipelines."),
        "embeddings": tr("tasks.modality_embeddings", "Sentence embeddings for search and retrieval."),
    }
    modality = MODALITY_BY_KEY.get(key)
    return descriptions.get(key) or (modality.description if modality else "")


def modality_for_tag(pipeline_tag: str | None) -> str | None:
    for modality in MODALITIES:
        if pipeline_tag in modality.pipeline_tags:
            return modality.key
    family = task_family(pipeline_tag)
    return {TEXT: "text", VISION: "vision", DETECTION: "vision", CLASSIFICATION: "vision", ASR: "audio",
            TTS: "audio", DIFFUSION: "diffusion", EMBEDDING: "embeddings"}.get(family or "")


def is_supported(pipeline_tag: str | None) -> bool:
    return task_family(pipeline_tag) is not None
