"""Screenshot regression baselines for the enterprise shell.

Enabled explicitly because glyph rasterisation can differ between operating
systems:

    NOELLE_VISUAL=1 pytest tests/visual            # compare against baselines
    NOELLE_VISUAL=1 NOELLE_UPDATE_VISUALS=1 pytest tests/visual   # regenerate

The fixture deliberately does not start hardware polling, the update checker or
the cached-model import, so the captures contain no live telemetry, no toasts
and no dependence on the host's Hugging Face cache.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("NOELLE_VISUAL") != "1",
                       reason="set NOELLE_VISUAL=1 to run visual regression baselines"),
]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

BASELINES = Path(__file__).with_name("baselines")
PAGES = ("discover", "mission", "evaluate", "compare")
THEMES = ("light", "dark")
MAX_DIFFERING_FRACTION = 0.005  # anti-aliasing slack


def _models(count: int) -> list:
    from noelle.app.services.hf_client import ModelSummary

    # No timestamps: the cards must render identically regardless of today's date.
    return [ModelSummary(id=f"org/model-{i}-{(i % 7) + 1}B", author="org", pipeline_tag="text-generation",
                         downloads=1000 * i, likes=i, trending_score=100 - i, license="apache-2.0",
                         library_name="transformers", param_count=((i % 7) + 1) * 10**9)
            for i in range(count)]


class _Pager:
    def __init__(self) -> None:
        self._pages = [_models(12)]
        self.exhausted = False

    def fetch_next(self) -> list:
        if not self._pages:
            self.exhausted = True
            return []
        page = self._pages.pop(0)
        self.exhausted = not self._pages
        return page


@pytest.fixture()
def visual_window(qtbot, monkeypatch, request):
    from PySide6.QtWidgets import QApplication

    from noelle.app import main as appmain
    from noelle.app import theme
    from noelle.app.services.hf_client import HFClient
    from noelle.app.ui.main_window import MainWindow

    monkeypatch.setattr(HFClient, "pager", lambda self, **kw: _Pager())
    monkeypatch.setattr(HFClient, "trending", lambda self, count=5, tag=None: _models(count))
    monkeypatch.setattr(HFClient, "fetch_readme",
                        lambda self, repo: "A deterministic model card paragraph for the visual baseline.")
    monkeypatch.setattr(HFClient, "whoami", lambda self, token=None: {"name": "tester"})
    theme.apply(QApplication.instance(), request.getfixturevalue("visual_theme"))
    ctx = appmain.build_context()
    win = MainWindow(ctx)
    win.resize(1440, 900)
    qtbot.addWidget(win)
    win.show()
    yield win, ctx
    win.close()


@pytest.fixture()
def visual_theme(request):
    return request.param


@pytest.fixture()
def fake_plan(qtbot, visual_window):
    from noelle.app.services import mission
    from noelle.app.services.hf_client import ModelSummary

    win, ctx = visual_window
    summary = ModelSummary(id="Qwen/Qwen2.5-1.5B-Instruct", author="Qwen", pipeline_tag="text-generation",
                           tags=["conversational"], license="apache-2.0", param_count=1_540_000_000,
                           downloads=1_000_000, library_name="transformers")
    planner = mission.Planner(search=lambda **_q: [summary], info=None, hardware=ctx.hardware_profile())
    return planner.plan("A fast coding assistant for Python")


@pytest.mark.parametrize("visual_theme", THEMES, indirect=True)
@pytest.mark.parametrize("page", PAGES)
def test_shell_baseline(qtbot, visual_window, fake_plan, page: str, visual_theme: str) -> None:
    from PySide6.QtGui import QImage

    win, _ctx = visual_window
    win.navigate(page)
    if page == "discover":
        win.pages["discover"].start()
        qtbot.waitUntil(lambda: len(win.pages["discover"].grid.cards) >= 12, timeout=8000)
        qtbot.waitUntil(lambda: win.pages["discover"].hero.current() is not None, timeout=8000)
    elif page == "mission":
        win.pages["mission"].set_plan(fake_plan)
    qtbot.wait(150)
    image: QImage = win.grab().toImage()

    baseline = BASELINES / visual_theme / f"{page}.png"
    update = os.environ.get("NOELLE_UPDATE_VISUALS") == "1"
    if update or not baseline.exists():
        baseline.parent.mkdir(parents=True, exist_ok=True)
        assert image.save(str(baseline), "PNG")
        if not update:
            pytest.skip(f"created baseline {baseline.relative_to(BASELINES)}")
        return

    expected = QImage(str(baseline)).convertToFormat(QImage.Format.Format_RGB32)
    actual = image.convertToFormat(QImage.Format.Format_RGB32)
    assert actual.size() == expected.size(), f"{baseline.name}: window size changed"
    fraction = _differing_fraction(expected, actual)
    assert fraction <= MAX_DIFFERING_FRACTION, (
        f"{page} ({visual_theme}) differs from its baseline on {fraction:.2%} of pixels — "
        f"review the change, then regenerate with NOELLE_UPDATE_VISUALS=1")


def _differing_fraction(expected, actual, threshold: int = 12) -> float:
    numpy = pytest.importorskip("numpy")
    width, height = expected.width(), expected.height()
    left = numpy.frombuffer(expected.constBits(), dtype=numpy.uint8).reshape(height, expected.bytesPerLine())
    right = numpy.frombuffer(actual.constBits(), dtype=numpy.uint8).reshape(height, actual.bytesPerLine())
    left = left[:, : width * 4].reshape(height, width, 4)[:, :, :3].astype(numpy.int16)
    right = right[:, : width * 4].reshape(height, width, 4)[:, :, :3].astype(numpy.int16)
    changed = (numpy.abs(left - right).max(axis=2) > threshold)
    return float(changed.mean())