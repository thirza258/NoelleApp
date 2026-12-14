"""Evaluation Labs (PRD §5): embedding retrieval, STT robustness, TTS A/B and vision extraction benchmarks.

The lab engines live in ``noelle.evaluation.labs``; this page only collects inputs, runs them on a
background thread with progress and Cancel, and shows/exports their reports. Cloud backends are
used only after the user allows them (never while ``privacy.local_only`` is on).
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import QTabWidget, QVBoxLayout, QWidget

from noelle.app.context import AppContext
from noelle.app.ui.widgets.common import label
from noelle.app.ui.widgets.labs_common import ProviderLookup
from noelle.app.i18n import tr


class LabsPage(QWidget):
    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.providers = ProviderLookup(ctx)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 14)
        root.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(tr("labs.engineering_labs", "ENGINEERING LABS"), "eyebrow"))
        titles.addWidget(label(tr("labs.evaluation_labs", "Evaluation Labs"), "h2"))
        titles.addWidget(label(tr("labs.benchmark_on_device_models_against", "Benchmark on-device models against cloud APIs on identical inputs: retrieval quality, "
                               "speech recognition under noise, blind listening tests and document extraction. "
                               "Cloud backends are only used after you allow them."), "muted", wrap=True))
        root.addLayout(titles)

        from noelle.app.ui.widgets.labs_embedding import EmbeddingLabTab
        from noelle.app.ui.widgets.labs_stt import STTLabTab
        from noelle.app.ui.widgets.labs_tts import TTSLabTab
        from noelle.app.ui.widgets.labs_vision import VisionLabTab

        self.embedding = EmbeddingLabTab(ctx, self.providers)
        self.stt = STTLabTab(ctx, self.providers)
        self.tts = TTSLabTab(ctx, self.providers)
        self.vision = VisionLabTab(ctx, self.providers)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.embedding, tr("labs.embedding_retrieval", "Embedding Retrieval"))
        self.tabs.addTab(self.stt, tr("labs.stt_robustness", "STT Robustness"))
        self.tabs.addTab(self.tts, tr("labs.tts_a_b", "TTS A/B"))
        self.tabs.addTab(self.vision, tr("labs.vision_extraction", "Vision Extraction"))
        self.tabs.currentChanged.connect(self._on_tab)
        root.addWidget(self.tabs, 1)
        self._active = False

    def lab_tabs(self) -> list[Any]:
        return [self.embedding, self.stt, self.tts, self.vision]

    # ------------------------------------------------------------- lifecycle
    def on_activated(self) -> None:
        """Refresh the visible lab's backends (downloads, API keys and local-only mode may have changed)."""
        self._active = True
        self._refresh(self.tabs.currentWidget())

    def on_library_changed(self) -> None:
        if self._active:
            self._refresh(self.tabs.currentWidget())

    def shutdown(self) -> None:
        for tab in self.lab_tabs():
            tab.shutdown()

    def _on_tab(self, _index: int) -> None:
        if self._active:
            self._refresh(self.tabs.currentWidget())

    @staticmethod
    def _refresh(tab: Any) -> None:
        activated = getattr(tab, "on_activated", None)
        if callable(activated):
            activated()
